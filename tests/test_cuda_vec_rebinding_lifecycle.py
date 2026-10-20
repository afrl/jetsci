"""Mock-only lease lifecycle checks; no JAX/CuPy/PETSc imports or GPU execution.

Run directly with Python/unittest, or under pytest on the Linux test machine.
The helper is loaded by file path to avoid importing JetSCI's GPU package init.
"""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

path = Path(__file__).parents[1] / "src" / "jetsci" / "petsc_snes" / "cuda_vec_rebinding.py"
spec = importlib.util.spec_from_file_location("_cuda_rebinding_lifecycle_subject", path)
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


class Array:
    def __init__(self, pointer, size=4, dtype=np.float64):
        self.shape = (size,)
        self.dtype = np.dtype(dtype)
        self.nbytes = size * self.dtype.itemsize
        self.flags = SimpleNamespace(c_contiguous=True)
        self.device = SimpleNamespace(id=0)
        self.data = SimpleNamespace(ptr=pointer)


class LeaseLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.sync_count = 0
        self.fail_sync = None
        self.fail_place = None
        self.fail_reset = None
        self.place_count = 0
        test = self

        class Vec:
            sequence = 0

            def __init__(self):
                Vec.sequence += 1
                self.handle = Vec.sequence
                self.state = 0
                self.destroyed = False

            def create(self, comm): return self
            def setSizes(self, size): self.size = size
            def setType(self, name): self.type = name
            def setUp(self): pass
            def getCUDAHandle(self, mode): return self.handle * 100
            def restoreCUDAHandle(self, handle, mode): pass
            def stateIncrease(self): self.state += 1
            def destroy(self):
                self.destroyed = True
                test.events.append(("destroy", self.handle))

        def sync():
            self.sync_count += 1
            self.events.append(("sync", self.sync_count))
            if self.sync_count == self.fail_sync:
                raise RuntimeError("injected synchronization failure")

        def place(vec, pointer):
            self.place_count += 1
            self.events.append(("place", vec.handle, pointer))
            if self.place_count == self.fail_place:
                raise RuntimeError("injected placement failure")

        def reset(vec):
            self.events.append(("reset", vec.handle))
            if vec.handle == self.fail_reset:
                raise RuntimeError("injected reset failure")

        petsc = SimpleNamespace(ScalarType=np.float64, __file__="/mock/PETSc.so", Vec=Vec,
                                COMM_WORLD=SimpleNamespace(getSize=lambda: 1), COMM_SELF=object())
        cupy = SimpleNamespace(ndarray=Array, cuda=SimpleNamespace(runtime=SimpleNamespace(
            getDevice=lambda: 0, deviceSynchronize=sync)))
        self.modules = patch.dict(sys.modules, {"cupy": cupy, "petsc4py": SimpleNamespace(PETSc=petsc)})
        self.modules.start()
        self.original_api = subject._cuda_api
        self.api_patch = patch.object(subject, "_cuda_api", return_value=SimpleNamespace(place_array=place, reset_array=reset))
        self.api_patch.start()
        self.lease = subject.CUDAVecRebinder(4)

    def tearDown(self):
        # Quarantined entries here only contain fake Python arrays/vectors.
        subject._QUARANTINED.clear()
        self.original_api.cache_clear()
        self.api_patch.stop()
        self.modules.stop()

    def test_reuses_vectors_and_changes_pointers(self):
        ids = (self.lease.rhs_vec.handle, self.lease.out_vec.handle)
        for offset in (0, 10000):
            with self.lease.bind(Array(1000 + offset), Array(2000 + offset)) as vectors:
                self.assertEqual(tuple(v.handle for v in vectors), ids)
                self.assertIsNotNone(self.lease._owners)
            self.assertIsNone(self.lease._owners)
        self.assertEqual(self.sync_count, 4)
        self.assertEqual(self.lease.rhs_vec.state, 2)
        self.assertEqual([e[1] for e in self.events if e[0] == "reset"], [ids[1], ids[0]] * 2)
        self.lease.close()
        self.lease.close()  # Idempotent destruction.
        self.assertEqual(sum(e[0] == "destroy" for e in self.events), 2)

    def test_body_error_restores_and_can_reuse(self):
        with self.assertRaisesRegex(ValueError, "solve failure"):
            with self.lease.bind(Array(1000), Array(2000)):
                raise ValueError("solve failure")
        self.assertIsNone(self.lease._owners)
        with self.lease.bind(Array(3000), Array(4000)):
            pass
        self.lease.close()

    def test_second_place_failure_retains_uncertain_owners(self):
        self.fail_place = 2
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            with self.lease.bind(Array(1000), Array(2000)):
                self.fail("body must not execute")
        self.assertIn(("reset", self.lease.rhs_vec.handle), self.events)
        self.assertTrue(self.lease._poisoned)
        self.assertIsNotNone(self.lease._owners)
        self.assertIn(self.lease, subject._QUARANTINED)

    def test_reset_failure_still_attempts_other_reset(self):
        self.fail_reset = self.lease.out_vec.handle
        with self.assertRaisesRegex(RuntimeError, "injected reset failure"):
            with self.lease.bind(Array(1000), Array(2000)):
                pass
        self.assertIn(("reset", self.lease.rhs_vec.handle), self.events)
        self.assertIsNotNone(self.lease._owners)
        with self.assertRaisesRegex(RuntimeError, "Cannot destroy"):
            self.lease.close()

    def test_completion_failure_keeps_bindings_and_owners(self):
        self.fail_sync = 2
        with self.assertRaisesRegex(RuntimeError, "synchronization failure"):
            with self.lease.bind(Array(1000), Array(2000)):
                pass
        self.assertFalse(any(e[0] == "reset" for e in self.events))
        self.assertTrue(self.lease._rhs_placed and self.lease._out_placed)
        self.assertIsNotNone(self.lease._owners)

    def test_rejects_overlap_shape_dtype_and_host_inputs(self):
        for rhs, out, expected in ((Array(1000), Array(1008), ValueError),
                                   (Array(1000, 3), Array(2000), ValueError),
                                   (Array(1000, dtype=np.float32), Array(2000), ValueError),
                                   (np.ones(4), Array(2000), TypeError)):
            with self.assertRaises(expected):
                with self.lease.bind(rhs, out):
                    self.fail("invalid buffers were accepted")
        self.assertEqual(self.sync_count, 0)
        self.lease.close()

    def test_rejects_nested_lease(self):
        with self.lease.bind(Array(1000), Array(2000)):
            with self.assertRaisesRegex(RuntimeError, "Nested"):
                with self.lease.bind(Array(3000), Array(4000)):
                    pass
        self.lease.close()

    def test_c_library_binding_is_cached(self):
        self.original_api.cache_clear()
        factory = Mock(return_value=object())
        with patch.object(subject, "_CUDAAPI", factory):
            self.assertIs(self.original_api(), self.original_api())
        factory.assert_called_once_with("/mock/PETSc.so")
        self.lease.close()


if __name__ == "__main__":
    unittest.main()
