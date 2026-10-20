"""Experimental single-device CUDA Vec leases, using PETSc's loaded C ABI.

No constructor workaround, host arrays, data copies, or cached JAX pointers.
Persistent PETSc-owned CUDA vectors temporarily borrow callback-owned storage.
The first implementation intentionally synchronizes the device at BOTH lease
boundaries. This conservative safety cost is part of the benchmark, not hidden:
it handles PETSc's internal streams without assuming the CuPy/JAX stream is the
PETSc stream. Do not remove these barriers without an explicit event handoff.
This path is not CUDA-graph-capture compatible. Default JetSCI path is unchanged.
"""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from threading import RLock

import numpy as np


# A failed reset/synchronization must not free memory that PETSc might still
# reference. Retain poisoned leases until process exit and require a restart.
_QUARANTINED = []


class _CUDAAPI:
    def __init__(self, extension_path):
        # Match the existing MatSetValuesCOO bridge: resolve symbols through the
        # petsc4py extension already linked to PETSc, never load a guessed libpetsc.
        try:
            self.library = ct.CDLL(extension_path)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot resolve PETSc C symbols through its loaded petsc4py extension {extension_path!r}; "
                "verify the shared-library build, or explicitly disable DIAG_REBIND. No alternative library was loaded."
            ) from exc
        try:
            self.place = self.library.VecCUDAPlaceArray
            self.reset = self.library.VecCUDAResetArray
        except AttributeError as exc:
            raise RuntimeError(
                "Loaded PETSc does not export VecCUDAPlaceArray/VecCUDAResetArray. "
                "Use a CUDA-enabled shared PETSc build or explicitly disable DIAG_REBIND; no fallback applied."
            ) from exc
        self.place.argtypes = [ct.c_void_p, ct.c_void_p]
        self.place.restype = ct.c_int
        self.reset.argtypes = [ct.c_void_p]
        self.reset.restype = ct.c_int

    def place_array(self, vec, pointer):
        error = self.place(ct.c_void_p(int(vec.handle)), ct.c_void_p(int(pointer)))
        if error:
            raise RuntimeError(f"VecCUDAPlaceArray failed with PETSc error {error}; cannot bind this callback buffer.")

    def reset_array(self, vec):
        error = self.reset(ct.c_void_p(int(vec.handle)))
        if error:
            raise RuntimeError(f"VecCUDAResetArray failed with PETSc error {error}; borrowed storage may remain attached.")


@lru_cache(maxsize=1)
def _cuda_api():
    from petsc4py import PETSc
    return _CUDAAPI(PETSc.__file__)


class CUDAVecRebinder:
    """Own two CUDA vectors and borrow foreign buffers for one guarded solve."""

    def __init__(self, size):
        import cupy as cp
        from petsc4py import PETSc

        if PETSc.COMM_WORLD.getSize() != 1:
            raise ValueError("CUDA rebinding currently supports one MPI rank/device only; use the existing DLPack path for other layouts.")
        if not isinstance(size, (int, np.integer)) or size <= 0:
            raise ValueError(f"Expected a positive local vector size, received {size!r}.")
        self.size = int(size)
        self.dtype = np.dtype(PETSc.ScalarType)
        self.device = int(cp.cuda.runtime.getDevice())
        self.api = _cuda_api()
        self.lock = RLock()
        self._owners = None
        self._rhs_placed = False
        self._out_placed = False
        self._poisoned = False
        self._closed = False
        self.rhs_vec = None
        self.out_vec = None
        try:
            for name in ("rhs_vec", "out_vec"):
                vec = PETSc.Vec().create(comm=PETSc.COMM_SELF)
                setattr(self, name, vec)
                vec.setSizes((self.size, self.size))
                vec.setType("seqcuda")
                vec.setUp()
                # Write-only access allocates device storage without importing
                # host values. No host array is passed to any constructor.
                handle = vec.getCUDAHandle("w")
                vec.restoreCUDAHandle(handle, "w")
        except BaseException:
            self.close()
            raise

    def _validate(self, rhs, out):
        import cupy as cp

        if self._closed or self._poisoned:
            raise RuntimeError("CUDA vector lease is closed/poisoned; restart the worker after a cleanup failure, or prepare a new solver.")
        if self._owners is not None:
            raise RuntimeError("Nested CUDA vector leases are unsupported; serialize use of this solver.")
        for name, array in (("rhs", rhs), ("out", out)):
            if not isinstance(array, cp.ndarray):
                raise TypeError(f"Expected a CuPy GPU view for {name}; convert callback buffers with the existing device-only view path.")
            if array.shape != (self.size,) or array.dtype != self.dtype or not array.flags.c_contiguous:
                raise ValueError(f"Expected contiguous {self.dtype} {name} of shape {(self.size,)}, received {array.dtype}/{array.shape}; no conversion or resize inside a lease.")
            if int(array.device.id) != self.device or int(cp.cuda.runtime.getDevice()) != self.device:
                raise ValueError("CUDA lease/device mismatch; prepare vectors on the callback's active device.")
        a, b = int(rhs.data.ptr), int(out.data.ptr)
        if max(a, b) < min(a + rhs.nbytes, b + out.nbytes):
            raise ValueError("RHS/output GPU storage overlaps; KSP requires distinct input/output buffers.")

    def _quarantine(self):
        self._poisoned = True
        if not any(item is self for item in _QUARANTINED):
            _QUARANTINED.append(self)

    @contextmanager
    def bind(self, rhs, out):
        import cupy as cp

        with self.lock:
            self._validate(rhs, out)
            # CuPy import establishes producer interoperability; this explicit
            # barrier also covers PETSc streams and any initial-guess copy.
            cp.cuda.runtime.deviceSynchronize()
            self._owners = (rhs, out)
            primary_error = None
            uncertain_placement = False
            try:
                try:
                    self.api.place_array(self.rhs_vec, rhs.data.ptr)
                    self._rhs_placed = True
                    self.api.place_array(self.out_vec, out.data.ptr)
                    self._out_placed = True
                except Exception:
                    # A nonzero C error is not a promise that the failed call
                    # left the Vec untouched. Reset known successes, but retain
                    # owners and quarantine any uncertain native state.
                    uncertain_placement = True
                    raise
                # External data has changed even when numerical storage is
                # reused. Invalidate any cached scalar/vector metadata.
                self.rhs_vec.stateIncrease()
                self.out_vec.stateIncrease()
                yield self.rhs_vec, self.out_vec
            except BaseException as exc:
                primary_error = exc
                raise
            finally:
                errors = []
                completed = True
                if self._rhs_placed or self._out_placed:
                    try:
                        # Never detach/release owners while GPU work may still
                        # use their pointers, including when KSP raises.
                        cp.cuda.runtime.deviceSynchronize()
                    except Exception as exc:
                        completed = False
                        errors.append(exc)
                if completed:
                    for flag, vec in (("_out_placed", self.out_vec), ("_rhs_placed", self.rhs_vec)):
                        if getattr(self, flag):
                            try:
                                self.api.reset_array(vec)
                                setattr(self, flag, False)
                            except Exception as exc:
                                errors.append(exc)
                if uncertain_placement:
                    errors.append(RuntimeError("A failed VecCUDAPlaceArray call left native pointer state uncertain"))
                if errors:
                    self._quarantine()
                    details = "; ".join(str(exc) for exc in errors)
                    raise RuntimeError(
                        f"CUDA lease cleanup failed: {details}. Original solve error: {primary_error!r}. "
                        "GPU owners/vectors retained to avoid dangling pointers; restart this worker. No fallback attempted."
                    ) from (primary_error if primary_error is not None else errors[0])
                self._owners = None

    def close(self):
        with self.lock:
            if self._closed:
                return
            if self._poisoned or self._owners is not None:
                raise RuntimeError("Cannot destroy a bound/poisoned CUDA lease; retained GPU owners require finishing the lease or restarting the worker.")
            errors = []
            for name in ("out_vec", "rhs_vec"):
                vec = getattr(self, name)
                if vec is not None:
                    try:
                        vec.destroy()
                        setattr(self, name, None)
                    except Exception as exc:
                        errors.append(exc)
            if errors:
                raise RuntimeError(f"CUDA vector destruction failed: {[str(e) for e in errors]}; restart worker.") from errors[0]
            self._closed = True
