"""CPU-only event/lease ordering checks; no real JAX, PETSc, CuPy or CUDA.

Run directly with Python, or pytest on the Linux test machine.
"""

import ctypes as ct
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


root = Path(__file__).parents[1] / "src" / "jetsci" / "petsc_snes"
package_name = "_jetsci_event_test_subject"
package = ModuleType(package_name)
package.__path__ = [str(root)]
sys.modules[package_name] = package
modules = {}
for name in ("cuda_vec_rebinding", "cuda_event_handoff"):
    spec = importlib.util.spec_from_file_location(f"{package_name}.{name}", root / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    modules[name] = module
base, subject = modules["cuda_vec_rebinding"], modules["cuda_event_handoff"]


class Buffer:
    def __init__(self, pointer, *, readonly=False, device=0, size=4):
        self.device = device
        self.__cuda_array_interface__ = {
            "version": 2, "data": (pointer, readonly), "shape": (size,),
            "typestr": np.dtype(np.float64).str, "strides": None,
        }

    def __dlpack_device__(self): return (2, self.device)
    def __dlpack__(self, **kwargs): raise AssertionError("DLPack export must not be called")
    def __array__(self, **kwargs): raise AssertionError("Host conversion must not be called")


class EventLeaseTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.fail_completion = False
        self.stream_pair = (100, 200)
        test = self

        class Driver:
            count = 0
            def getDevice(self): return 0
            def context(self): return 99
            def create_event(self):
                self.count += 1
                return self.count
            def record(self, event, stream): test.calls.append(("record", event, stream))
            def wait(self, stream, event): test.calls.append(("wait", stream, event))
            def synchronize(self, event):
                test.calls.append(("complete", event))
                if test.fail_completion:
                    raise RuntimeError("injected event completion failure")
            def destroy(self, event): test.calls.append(("destroy_event", event))
            def reject_capture(self, stream): test.calls.append(("capture_check", stream))

        class Vec:
            count = 0
            def __init__(self):
                Vec.count += 1
                self.handle = Vec.count
            def create(self, comm): return self
            def setSizes(self, size): pass
            def setType(self, name): pass
            def setUp(self): pass
            def getCUDAHandle(self, mode): return 123
            def restoreCUDAHandle(self, handle, mode): pass
            def stateIncrease(self): test.calls.append(("state", self.handle))
            def destroy(self): test.calls.append(("destroy_vec", self.handle))

        self.driver = Driver()
        self.streams = SimpleNamespace(get=lambda: self.stream_pair)
        petsc = SimpleNamespace(ScalarType=np.float64, Vec=Vec,
                                COMM_WORLD=SimpleNamespace(getSize=lambda: 1), COMM_SELF=object())
        self.native = SimpleNamespace(
            place_array=lambda v, p: self.calls.append(("place", v.handle, p)),
            reset_array=lambda v: self.calls.append(("reset", v.handle)),
        )
        self.patches = [
            patch.dict(sys.modules, {"cupy": None, "petsc4py": SimpleNamespace(PETSc=petsc)}),
            patch.object(base, "_cuda_api", return_value=self.native),
            patch.object(subject, "_native_apis", return_value=(self.driver, self.streams)),
        ]
        for item in self.patches: item.start()
        self.lease = subject.CUDAEventVecRebinder(4)
        self.ctx = SimpleNamespace(stream=300)

    def tearDown(self):
        base._QUARANTINED.clear()
        for item in reversed(self.patches): item.stop()

    def test_order_and_changing_buffers_without_cupy_or_dlpack(self):
        for offset in (0, 10000):
            with self.lease.bind_callback(self.ctx, Buffer(1000 + offset, readonly=True), Buffer(2000 + offset)):
                self.calls.append(("solve",))
            self.assertIsNone(self.lease._owners)
        first = self.calls[:12]
        self.assertEqual(first, [
            ("capture_check", 300), ("capture_check", 200),
            ("record", 1, 300), ("wait", 200, 1),
            ("place", 1, 1000), ("place", 2, 2000),
            ("state", 1), ("state", 2), ("solve",),
            ("record", 2, 200), ("wait", 300, 2), ("complete", 2),
        ])
        self.assertEqual(self.calls[12:14], [("reset", 2), ("reset", 1)])
        self.lease.close()
        self.assertEqual(self.calls[-2:], [("destroy_event", 2), ("destroy_event", 1)])

    def test_solve_exception_completes_before_reset_and_can_reuse(self):
        with self.assertRaisesRegex(ValueError, "solve error"):
            with self.lease.bind_callback(self.ctx, Buffer(1000), Buffer(2000)):
                raise ValueError("solve error")
        self.assertLess(self.calls.index(("complete", 2)), self.calls.index(("reset", 2)))
        with self.lease.bind_callback(self.ctx, Buffer(3000), Buffer(4000)):
            pass
        self.lease.close()

    def test_failed_completion_retains_buffers_and_does_not_reset(self):
        self.fail_completion = True
        with self.assertRaisesRegex(RuntimeError, "retained"):
            with self.lease.bind_callback(self.ctx, Buffer(1000), Buffer(2000)):
                pass
        self.assertFalse(any(call[0] == "reset" for call in self.calls))
        self.assertIsNotNone(self.lease._owners)
        self.assertIn(self.lease, base._QUARANTINED)

    def test_changed_petsc_stream_is_quarantined(self):
        with self.assertRaisesRegex(RuntimeError, "retained"):
            with self.lease.bind_callback(self.ctx, Buffer(1000), Buffer(2000)):
                self.stream_pair = (100, 201)
        self.assertIsNotNone(self.lease._owners)
        self.assertFalse(any(call[0] == "reset" for call in self.calls))

    def test_invalid_metadata_rejected_before_native_work(self):
        for rhs, out in [(Buffer(1000), Buffer(1008)),
                         (Buffer(1000), Buffer(2000, readonly=True)),
                         (Buffer(1000, device=1), Buffer(2000)),
                         (Buffer(1000, size=3), Buffer(2000))]:
            with self.assertRaises(ValueError):
                with self.lease.bind_callback(self.ctx, rhs, out):
                    self.fail("invalid metadata was accepted")
        self.assertEqual(self.calls, [])
        self.lease.close()

    def test_capture_rejected_before_pointer_placement(self):
        self.driver.reject_capture = Mock(side_effect=RuntimeError("capture unsupported"))
        with self.assertRaisesRegex(RuntimeError, "capture"):
            with self.lease.bind_callback(self.ctx, Buffer(1000), Buffer(2000)):
                pass
        self.assertIsNone(self.lease._owners)
        self.assertFalse(any(call[0] == "place" for call in self.calls))
        self.lease.close()

    def test_stream_handle_is_dereferenced_once(self):
        stream_storage = ct.c_void_p(4567)

        def current(out):
            ct.cast(out, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(1234)
            return 0

        def handle(context, out):
            self.assertEqual(context.value, 1234)
            ct.cast(out, ct.POINTER(ct.c_void_p))[0] = ct.cast(ct.pointer(stream_storage), ct.c_void_p)
            return 0

        library = SimpleNamespace(PetscDeviceContextGetCurrentContext=Mock(side_effect=current),
                                  PetscDeviceContextGetStreamHandle=Mock(side_effect=handle))
        with patch.object(subject.ct, "CDLL", return_value=library), patch.dict(
                sys.modules, {"petsc4py": SimpleNamespace(PETSc=SimpleNamespace(__file__="mock.so"))}):
            self.assertEqual(subject._PETScStream().get(), (1234, 4567))
        self.lease.close()


if __name__ == "__main__":
    unittest.main()
