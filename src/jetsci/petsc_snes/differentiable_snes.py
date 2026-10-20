"""Autodiff boundary for PETSc SNES-style nonlinear solves.

This module is the place where we keep the mathematical differentiation rule
for a nonlinear solve, separate from the PETSc object lifecycle and callback
plumbing.

For a residual

    R(phi, x_star(phi)) = 0

the implicit-function theorem gives

    R_x x_dot = -R_phi phi_dot.

That is the rule implemented here. The primal nonlinear solve is supplied as a
hook so the same differentiation boundary can be backed by PETSc SNES, a pure
JAX test solve, or another solve engine while we sort out the plumbing.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.interpreters import ad, batching, mlir
from threading import RLock

import cupy as cp

import sys
from time import perf_counter

from jax.experimental.buffer_callback import buffer_callback

from petsc4py import PETSc

from .solver_lifecycle import *

try:
    from jax.extend import core as jax_core
except ImportError:  # pragma: no cover - older JAX fallback
    from jax import core as jax_core


ResidualFunction = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
NonlinearSolve = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
LinearSolve = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]
TransposeLinearSolve = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]

#Figure out  a more elegant way to do this, because having another dictionary is kinda boof
_PRIMITIVE_CONTEXTS: dict[int, "DifferentiableSNESPrimitive"] = {}
_JVP_DIAGNOSTICS = False
_LAST_JVP_DIAGNOSTICS: dict[str, float | int] = {}
_AD_DIAGNOSTIC_TOTALS: dict[str, float | int] = {}
# A registry entry owns mutable PETSc storage. Runtime callbacks must finish
# using that storage before another invocation refreshes the same operator.
_SOLVE_LOCK = RLock()
# Bound Python/JIT wrapper retention when applications repeatedly replace
# callbacks. Active JAX linearizations may independently retain their context.
_MAX_DERIVATIVE_CONTEXTS = 128


def set_jvp_diagnostics(enabled: bool = True) -> None:
    """Enable timing output from the primitive JVP rule."""
    global _JVP_DIAGNOSTICS
    _JVP_DIAGNOSTICS = enabled
    _LAST_JVP_DIAGNOSTICS.clear()
    _AD_DIAGNOSTIC_TOTALS.clear()


def reset_ad_diagnostics():
    """Clear scalar aggregates without retaining arrays or derivative tapes."""
    _AD_DIAGNOSTIC_TOTALS.clear()


def get_ad_diagnostics():
    """Return sums across diagnostic tangent/adjoint linear callbacks.

    Fields prefixed forward/reverse describe the ordinary/transposed linear
    system, not the overall differentiation transform. Stage timers are
    exclusive within each callback; residual VJP/tracing work is outside them.
    device_buffer_* fields subdivide ksp_solve_and_vec_wrappers_s. Their
    host-call and synchronization-wait fields overlap those subdivisions.
    """
    return dict(_AD_DIAGNOSTIC_TOTALS)


def get_jvp_diagnostics():
    """Return scalar timings from the most recent diagnostic JVP.

    GPU-wide synchronization is used only while diagnostics are enabled.
    Measure normal wall times separately with diagnostics disabled.
    """
    return dict(_LAST_JVP_DIAGNOSTICS)


def _diagnostic_stamp():
    cp.cuda.runtime.deviceSynchronize()
    return perf_counter()


def _block_if_ready(value):
    block_until_ready = getattr(value, "block_until_ready", None)
    if block_until_ready is not None:
        block_until_ready()

try:
    _SHAPED_ARRAY = jax_core.ShapedArray
except AttributeError:  # pragma: no cover - older JAX fallback
    from jax import core as legacy_core

    _SHAPED_ARRAY = legacy_core.ShapedArray


_differentiable_snes_solve_p = jax_core.Primitive("jetsci_differentiable_snes_solve")


def _is_zero(value):
    return type(value) is ad.Zero


def _zero_from_value(value):
    if hasattr(ad.Zero, "from_primal_value"):
        return ad.Zero.from_primal_value(value)
    return ad.Zero(_SHAPED_ARRAY(value.shape, value.dtype))


def _primitive_context(solver_key: int) -> "DifferentiableSNESPrimitive":
    try:
        return _PRIMITIVE_CONTEXTS[solver_key]
    except KeyError as exc:
        raise KeyError(
            f"No differentiable SNES primitive context registered for solver_key={solver_key}"
        ) from exc


@dataclass(frozen=True)
class DifferentiableSNESPrimitive:
    """Callables used by the differentiable nonlinear-solve boundary.

    Parameters
    ----------
    residual:
        Function of `(phi, x)` returning the nonlinear residual.
    nonlinear_solve:
        Primal solve function of `(phi, x0)` returning the converged state.
        This may be omitted when `solver_key` is provided and the live PETSc
        solver hooks should be fetched from the solver dictionary instead.
    linear_solve:
        Optional linear solve hook used for the forward-mode IFT solve.
    transpose_linear_solve:
        Optional linear solve hook for the transpose system needed by reverse
        mode. This is carried here now so the file is ready when we wire VJP in.
    """

    residual: ResidualFunction
    nonlinear_solve: NonlinearSolve | None = None
    linear_solve: LinearSolve | None = None
    transpose_linear_solve: TransposeLinearSolve | None = None
    solver_key: int | None = None
    # Optional phi-aware Jacobian, retained at the end for positional API
    # compatibility with the earlier primitive constructor.
    jacobian: Callable | None = None




def _hooks_from_solver_key(
    solver_key: int,
    primitive: "DifferentiableSNESPrimitive",
    linear_solve: LinearSolve | None = None,
    transpose_linear_solve: TransposeLinearSolve | None = None,
):
    """Build solve hooks from a live solver dictionary entry."""
    snes_solver, ksp_solver = get_petsc_solver_objects_from_key(solver_key)

    #DEBUG PRINT
    #print(f"differentiable_snes _hooks_from_solver_key started solver_key={solver_key}")
    #DEBUG PRINT
    if getattr(snes_solver, "jacobian_mat", None) is not None:
        print(f"differentiable_snes _hooks_from_solver_key: SNES jacobian_mat handle = {int(snes_solver.jacobian_mat.handle)}")

    def nonlinear_solve(phi, x0):
        # The PETSc callbacks are closures over the active problem data.  A
        # solver-key primitive may be called with a different phi on every
        # invocation, so refresh those closures while retaining the SNES/KSP
        # objects and their allocated storage.

        #DEBUG PRINT
        #print(
        #    "differentiable_snes nonlinear_solve: refreshing callbacks "
        #    f"phi_shape={getattr(phi, 'shape', None)} x0_shape={getattr(x0, 'shape', None)}"
        #)

        residual_for_phi = jax.tree_util.Partial(primitive.residual, phi)
        if primitive.jacobian is not None:
            jacobian_for_phi = jax.tree_util.Partial(primitive.jacobian, phi)
        else:
            jacobian_for_phi = jax.tree_util.Partial(
                lambda active_x: jax.jacfwd(
                    lambda x: primitive.residual(phi, x) #fix these so their not lambdass
                )(active_x)
            )
        refresh_start = perf_counter()
        update_petsc_snes_callbacks(
            snes_solver,
            residual_for_phi,
            jacobian_for_phi,
        )
        refresh_time = perf_counter() - refresh_start
        if _JVP_DIAGNOSTICS:
            print("JVP SNES callback refresh:", refresh_time)
        #DEBUG PRINT
        #print("differentiable_snes nonlinear_solve: calling SNES solve_to_jax")
        return snes_solver.solve_to_jax(x0)

    
    #okay for now this version works for sequential vector calls (one per column of the Jacobian)
    def _linear_solve_callback(ctx, out, rhs):

        #DEBUG PRINT
        #print("differentiable_snes _linear_solve_callback called")

        GPUPointerArray = cp.from_dlpack(rhs,copy=False)
        #DEBUG PRINT
        #print(
        #    "differentiable_snes _linear_solve_callback: rhs CuPy ptr = "
        #    f"{GPUPointerArray.data.ptr}, shape={GPUPointerArray.shape}, dtype={GPUPointerArray.dtype}"
        #)
        #DEBUG PRINT
        out_cupy = cp.asarray(out)
        #print(
        #    "differentiable_snes _linear_solve_callback: out CuPy ptr = "
        #    f"{out_cupy.data.ptr}, shape={out_cupy.shape}, dtype={out_cupy.dtype}"
        #)
        #print("cupy array",GPUPointerArray)

        #print("working shape",GPUPointerArray.ndim)

        #print("GPUPointerArray",GPUPointerArray)

        """
        rhs_block = PETSc.Mat().createDenseCUDA(GPUPointerArray.shape[0])

        rhs_block.setPreallocationDense(jnp.zeros((3,3)))
        
        


        rhs_block.view()

        """

        

        if(GPUPointerArray.ndim == 1):
            #rhs_petsc = PETSc.Vec().createWithDLPack(GPUPointerArray, size=rhs.shape[0]) #we ought to make this swap otherwise we gain nothing

            x_gpu = ksp_solver.solve_to_jax(rhs) #this is lazy and inefficient
        else:
            rhs_block = PETSc.Mat().createDenseCUDA(GPUPointerArray.shape)
            rhs_block.setPreallocationDense(jnp.asarray(rhs))
                    
            print("built block RHS")

            x_petsc = ksp_solver.block_linear_solve(rhs_block) #this is lazy and inefficient

            """cudahandle = x_petsc.getCUDAHandle()
            ptr = cudahandle         # raw CUDA pointer from PETSc
            length = x_petsc.getSize()
            
            x_gpu = cp.ndarray((length,), dtype=cp.float64 , memptr=cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr, length*8, x_petsc), 0))
            """

            x_gpu = jnp.array(x_petsc.getDenseArray())


        out_cupy[...] = x_gpu

    def _linear_solve_callback_block(ctx, out, rhs_block: jnp.ndarray):

        #DEBUG PRINT
        #print("differentiable_snes _linear_solve_callback_block called")

        GPUPointerArray = cp.from_dlpack(rhs_block,copy=False)
        #DEBUG PRINT
        #print(
        #    "differentiable_snes _linear_solve_callback_block: rhs_block CuPy ptr = "
        #    f"{GPUPointerArray.data.ptr}, shape={GPUPointerArray.shape}, dtype={GPUPointerArray.dtype}"
        #)

        rhs_petsc = PETSc.Vec().createWithDLPack(GPUPointerArray, size=rhs_block.shape[0])
        #DEBUG PRINT
        #if hasattr(rhs_petsc, "getCUDAHandle"):
        #    print(f"differentiable_snes _linear_solve_callback_block: rhs_petsc CUDA handle = {rhs_petsc.getCUDAHandle()}")
        
        #rhs_petsc.view()

        x_gpu = ksp_solver.solve_to_jax(rhs_block)

        cp.asarray(out)[...] = x_gpu


    def _transpose_linear_solve_callback(ctx, out, rhs):
        #DEBUG PRINT
        #print(
        #    "differentiable_snes _transpose_linear_solve_callback called "
        #    f"rhs_shape={getattr(rhs, 'shape', None)}"
        #)
        cp.asarray(out)[...] = cp.from_dlpack(
            ksp_solver.solve_transpose_to_jax(rhs), copy=False
        )

    
    def _ksp_linear_solve_buffer_callback(rhs):
        rhs = jnp.asarray(rhs)
        #DEBUG PRINT
        #print(f"differentiable_snes _ksp_linear_solve_buffer_callback: rhs shape = {rhs.shape}")
        result_shape = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
        
        return buffer_callback(
            _linear_solve_callback,
            result_shape,
            vmap_method="expand_dims")(rhs)
    

    def _ksp_transpose_linear_solve_single_rhs(rhs):
        rhs = jnp.asarray(rhs)
        #DEBUG PRINT
        #print(f"differentiable_snes _ksp_transpose_linear_solve_single_rhs: rhs shape = {rhs.shape}")
        result_shape = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
        return buffer_callback(
            _transpose_linear_solve_callback,
            result_shape,
            vmap_method="sequential",
        )(rhs)

    
    def ksp_linear_solve(x_star, phi, rhs):
        del x_star, phi
        #DEBUG PRINT
        #print(f"differentiable_snes ksp_linear_solve called rhs_shape={getattr(rhs, 'shape', None)}")
        if snes_solver.jacobian_mat is not None:
            #DEBUG PRINT
            #print(f"differentiable_snes ksp_linear_solve: updating KSP operator handle = {int(snes_solver.jacobian_mat.handle)}")
            ksp_solver.update_operator(snes_solver.jacobian_mat)
        rhs = jnp.asarray(rhs)
        return _ksp_linear_solve_buffer_callback(rhs)
        #return jax.vmap(_ksp_linear_solve_single_rhs, in_axes=0, out_axes=0)(rhs)
    
        
    def ksp_transpose_linear_solve(x_star, phi, rhs):
        del x_star, phi
        #DEBUG PRINT
        #print(f"differentiable_snes ksp_transpose_linear_solve called rhs_shape={getattr(rhs, 'shape', None)}")
        if snes_solver.jacobian_mat is not None:
            #DEBUG PRINT
            #print(f"differentiable_snes ksp_transpose_linear_solve: updating KSP operator handle = {int(snes_solver.jacobian_mat.handle)}")
            ksp_solver.update_operator(snes_solver.jacobian_mat)
        rhs = jnp.asarray(rhs)
        if rhs.ndim == 1:
            return _ksp_transpose_linear_solve_single_rhs(rhs)
        raise NotImplementedError(
            "The direct SNES transpose hook expects one RHS vector. "
            "Use vmap over single-RHS calls for multiple adjoints."
        )
        #return jax.vmap(_ksp_transpose_linear_solve_single_rhs, in_axes=0, out_axes=0)(rhs)


    #we're going to convert this to a block call in a minute

    def ksp_linear_solve_block(x_star, phi, rhs):
        jax.debug.print("called ksp_linear_solve")

        rhs = jnp.asarray(rhs)
        jax.debug.print("rhs ndim {rhsdim}",rhsdim=rhs.ndim)
        jax.debug.print("rhs shape {rhsshape}",rhsshape=rhs.shape)
        jax.debug.print("rhs type {rhstype}",rhstype=type(rhs))
        exit(1)


    return (
        nonlinear_solve,
        linear_solve or ksp_linear_solve,
        transpose_linear_solve or ksp_transpose_linear_solve,
    )


def _register_primitive_context(primitive: "DifferentiableSNESPrimitive") -> None:
    if primitive.solver_key is None:
        raise ValueError("solver_key is required to register a differentiable SNES primitive context")
    _PRIMITIVE_CONTEXTS[primitive.solver_key] = primitive


def unregister_primitive_context(solver_key: int) -> None:
    """Remove a registered primitive context when its PETSc solver is destroyed."""
    _PRIMITIVE_CONTEXTS.pop(solver_key, None)


class _DerivativeContext:
    """Stable compiled kernels; all changing numerical data are arguments.

    No solutions, parameter arrays, tangent arrays, or history tapes are saved
    here. JAX specializes these functions on input shapes/dtypes as usual.
    """

    def __init__(self, primitive):
        residual = jax.checkpoint(primitive.residual)
        forward_solve = _make_runtime_linear_solve(primitive, transpose=False)
        transpose_solve = _make_runtime_linear_solve(primitive, transpose=True)

        @jax.jit
        def parameter_jvp(phi, x, direction):
            return jax.jvp(lambda p: residual(p, x), (phi,), (direction,))[1]

        @jax.jit
        def state_jvp(phi, x, direction):
            return jax.jvp(lambda y: residual(phi, y), (x,), (direction,))[1]

        @jax.jit
        def tangent(phi, x, direction):
            rhs = -parameter_jvp(phi, x, direction)
            # These closures are now constructed while tracing this cached
            # executable, rather than for every eager timestep/JVP invocation.
            return jax.lax.custom_linear_solve(
                lambda v: state_jvp(phi, x, v), rhs,
                solve=lambda _, b: forward_solve(x, phi, b),
                transpose_solve=lambda _, b: transpose_solve(x, phi, b),
                symmetric=False,
            )

        self.parameter_jvp = parameter_jvp
        self.state_jvp = state_jvp
        self.tangent = tangent

    def clear(self):
        for kernel in (self.parameter_jvp, self.state_jvp, self.tangent):
            kernel.clear_cache()


def _get_derivative_context(primitive):
    """LRU per live solver, keyed by immutable residual/Jacobian identity.

    Distinct timestep callbacks sharing a solver key must never overwrite an
    earlier context. Eviction drops our reference only: saved pullbacks still
    own their functions and explicit primals until they are released.
    """
    with _SOLVE_LOCK:
        solver, _ = get_petsc_solver_objects_from_key(primitive.solver_key)
        cache = getattr(solver, "_derivative_contexts", None)
        if cache is None:
            cache = OrderedDict()
            solver._derivative_contexts = cache
        if primitive in cache:
            cache.move_to_end(primitive)
            return cache[primitive]
        kernels = _DerivativeContext(primitive)
        cache[primitive] = kernels
        if len(cache) > _MAX_DERIVATIVE_CONTEXTS:
            cache.popitem(last=False)
        return kernels


def clear_derivative_contexts(solver):
    """Release solver-owned derivative wrappers/executables on destruction."""
    cache = getattr(solver, "_derivative_contexts", None)
    if cache is not None:
        for kernels in cache.values():
            kernels.clear()
        cache.clear()


def _differentiable_snes_solve_impl(phi, x0, *, solver_key: int, context=None):
    #DEBUG PRINT
    #print(f"differentiable_snes _differentiable_snes_solve_impl called solver_key={solver_key}")

    primitive = context if context is not None else _primitive_context(solver_key)
    if primitive.solver_key is not None and primitive.solver_key != solver_key:
        raise KeyError(
            f"Primitive registry mismatch for solver_key={solver_key}: "
            f"registered context has solver_key={primitive.solver_key}"
        )
    nonlinear_solve, _, _ = _hooks_from_solver_key(
        solver_key,
        primitive,
        primitive.linear_solve,
        primitive.transpose_linear_solve,
    )
    with _SOLVE_LOCK:
        return nonlinear_solve(phi, jax.lax.stop_gradient(x0))


def _differentiable_snes_solve_abstract_eval(phi_aval, x0_aval, *, solver_key: int, context=None):
    del phi_aval, solver_key, context
    return _SHAPED_ARRAY(x0_aval.shape, x0_aval.dtype)




def _make_runtime_linear_solve(context, *, transpose=False):
    """Rebuild the numerical operator at explicit primals, never at 'last solve'.

    Reverse mode can visit older steps after the shared SNES has advanced. Its
    live Jacobian is therefore not a valid saved residual for an adjoint.
    """
    def callback(ctx, out, rhs_buffer, x_buffer, phi_buffer):
        with _SOLVE_LOCK:
            profile = _JVP_DIAGNOSTICS
            start = _diagnostic_stamp() if profile else 0.0
            solver, _ = get_petsc_solver_objects_from_key(context.solver_key)
            x = jax.dlpack.from_dlpack(cp.from_dlpack(x_buffer, copy=False))
            parameters = jax.dlpack.from_dlpack(cp.from_dlpack(phi_buffer, copy=False))
            if profile:
                evaluated = _diagnostic_stamp()
                _LAST_JVP_DIAGNOSTICS["callback_input_views_s"] = evaluated - start
            if context.jacobian is None:
                jacobian = jax.jacfwd(lambda y: context.residual(parameters, y))(x)
            else:
                jacobian = context.jacobian(parameters, x)
            from .solver_lifecycle import _coo_jacobian_function
            from ..conversions.mat_func_conversions import assign_petsc_mat_pair_from_coo_pattern_aware

            # Normalize the same sparse/dense representations as SNES does.
            data = _coo_jacobian_function(lambda y: context.residual(parameters, y), lambda y: jacobian)(x)
            if profile:
                assembled = _diagnostic_stamp()
                _LAST_JVP_DIAGNOSTICS["jacobian_evaluation_s"] = assembled - evaluated
            assign_petsc_mat_pair_from_coo_pattern_aware(
                solver.jacobian_mat, solver.jacobian_mat, data,
                state=solver.jacobian_callback_state,
            )
            if profile:
                configured = _diagnostic_stamp()
                _LAST_JVP_DIAGNOSTICS["coo_pattern_check_and_assignment_s"] = configured - assembled
            solver.snes.getKSP().setOperators(solver.jacobian_mat, solver.jacobian_mat)
            if profile:
                # Make normally lazy KSP/PC setup visible in this pass.
                solver.snes.getKSP().setUp()
                solving = _diagnostic_stamp()
                _LAST_JVP_DIAGNOSTICS["ksp_set_operators_and_setup_s"] = solving - configured
            if profile:
                buffer_timings = {}
                solver.solve_from_device_buffers(
                    out=out, rhs=rhs_buffer, transpose=transpose,
                    timing_stats=buffer_timings,
                )
            else:
                solver.solve_from_device_buffers(
                    out=out, rhs=rhs_buffer, transpose=transpose,
                )
            if profile:
                finished = _diagnostic_stamp()
                _LAST_JVP_DIAGNOSTICS["ksp_solve_and_vec_wrappers_s"] = finished - solving
                _LAST_JVP_DIAGNOSTICS["ksp_iterations"] = solver.snes.getKSP().getIterationNumber()
                _LAST_JVP_DIAGNOSTICS["ksp_reason"] = int(solver.snes.getKSP().getConvergedReason())
                prefix = "reverse_" if transpose else "forward_"
                stages = {
                    "callback_input_views_s": evaluated - start,
                    "jacobian_evaluation_s": assembled - evaluated,
                    "coo_pattern_check_and_assignment_s": configured - assembled,
                    "ksp_set_operators_and_setup_s": solving - configured,
                    "ksp_solve_and_vec_wrappers_s": finished - solving,
                    "linear_callback_total_s": finished - start,
                    "linear_solve_count": 1,
                    "ksp_iterations": solver.snes.getKSP().getIterationNumber(),
                    "ksp_failed_count": int(solver.snes.getKSP().getConvergedReason() <= 0),
                }
                stages.update({"device_buffer_" + name: value
                               for name, value in buffer_timings.items()})
                _LAST_JVP_DIAGNOSTICS.update({"device_buffer_" + name: value
                                              for name, value in buffer_timings.items()})
                for name, value in stages.items():
                    key = prefix + name
                    _AD_DIAGNOSTIC_TOTALS[key] = _AD_DIAGNOSTIC_TOTALS.get(key, 0) + value

    def solve(x_star, phi, rhs):
        shape = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
        return buffer_callback(callback, shape, vmap_method="sequential")(
            rhs, jax.lax.stop_gradient(x_star), jax.lax.stop_gradient(phi)
        )

    return solve


def _implicit_snes_jvp(primals, tangents, *, solver_key, context):
    phi, x0 = primals
    phi_dot, _ = tangents
    profile = _JVP_DIAGNOSTICS and not isinstance(phi, jax.core.Tracer)
    if profile:
        _LAST_JVP_DIAGNOSTICS.clear()
        primal_start = _diagnostic_stamp()
    x_star = _differentiable_snes_solve_p.bind(
        phi, jax.lax.stop_gradient(x0), solver_key=solver_key, context=context
    )
    if profile:
        _block_if_ready(x_star)
        residual_start = _diagnostic_stamp()
        _LAST_JVP_DIAGNOSTICS["primal_solve_s"] = residual_start - primal_start
    if _is_zero(phi_dot):
        return x_star, _zero_from_value(x_star)
    kernels = _get_derivative_context(context)
    if profile and not isinstance(phi_dot, jax.core.Tracer):
        # A separate diagnostic probe; do not duplicate this work in the
        # normal path, where tangent() owns the whole compiled operation.
        rhs = kernels.parameter_jvp(phi, x_star, phi_dot)
        _block_if_ready(rhs)
        _LAST_JVP_DIAGNOSTICS["residual_parameter_jvp_s"] = _diagnostic_stamp() - residual_start
    x_dot = kernels.tangent(phi, x_star, phi_dot)
    return x_star, x_dot


def _snes_lowering(ctx, phi, x0, *, solver_key, context):
    def lowered(parameters, guess):
        def callback(callback_ctx, out, parameter_buffer, guess_buffer):
            parameters_jax = jax.dlpack.from_dlpack(cp.from_dlpack(parameter_buffer, copy=False))
            guess_jax = jax.dlpack.from_dlpack(cp.from_dlpack(guess_buffer, copy=False))
            result = _differentiable_snes_solve_impl(
                parameters_jax, guess_jax, solver_key=solver_key, context=context
            )
            cp.asarray(out)[...] = cp.from_dlpack(result, copy=False)
        return buffer_callback(
            callback, jax.ShapeDtypeStruct(guess.shape, guess.dtype),
            vmap_method="sequential",
        )(parameters, guess)
    return mlir.lower_fun(lowered, multiple_results=False)(ctx, phi, x0)


def _snes_batch(args, dims, *, solver_key, context):
    size = next(arg.shape[dim] for arg, dim in zip(args, dims) if dim is not None)
    batched = tuple(
        jnp.broadcast_to(arg, (size,) + arg.shape) if dim is None
        else jnp.moveaxis(arg, dim, 0)
        for arg, dim in zip(args, dims)
    )
    # A registry entry is mutable: independent nonlinear solves sharing it
    # must run sequentially. RHS batching inside a linear solve is separate.
    return jax.lax.map(
        lambda pair: _differentiable_snes_solve_p.bind(
            *pair, solver_key=solver_key, context=context
        ), batched,
    ), 0


_differentiable_snes_solve_p.def_impl(_differentiable_snes_solve_impl)
_differentiable_snes_solve_p.def_abstract_eval(_differentiable_snes_solve_abstract_eval)
ad.primitive_jvps[_differentiable_snes_solve_p] = _implicit_snes_jvp
mlir.register_lowering(_differentiable_snes_solve_p, _snes_lowering)
batching.primitive_batchers[_differentiable_snes_solve_p] = _snes_batch


def make_differentiable_snes_solve(primitive: DifferentiableSNESPrimitive):
    """Return `solve(phi, x0)` with forward and reverse IFT rules.

    The solver-key path carries immutable function context in the primitive
    parameters. It never replaces a global function context per timestep.
    First-order reverse mode transposes the custom linear solve in its JVP.
    The legacy solver-free fallback below is primal-only.
    """

    residual = primitive.residual

    if primitive.solver_key is not None:
        #DEBUG PRINT
        #print(f"differentiable_snes make_differentiable_snes_solve: registering solver_key={primitive.solver_key}")
        solver_key = primitive.solver_key

        def solve(phi, x0):
            return _differentiable_snes_solve_p.bind(
                phi, x0, solver_key=solver_key, context=primitive
            )

        return solve

    if primitive.nonlinear_solve is None:
        raise ValueError(
            "DifferentiableSNESPrimitive.nonlinear_solve is required when solver_key is not set"
        )

    nonlinear_solve = primitive.nonlinear_solve
    linear_solve = primitive.linear_solve #or _dense_linear_solve_from_residual(residual)
    transpose_linear_solve = (
        primitive.transpose_linear_solve
    )

    
    def solve(phi, x0):
        
        x_star = nonlinear_solve(phi, jax.lax.stop_gradient(x0))
        return jax.lax.stop_gradient(x_star)

    #This is an old version, I don't think we need it anymore but we'll hold on to it for now
    """
    @solve.defjvp
    def solve_jvp(primals, tangents):
        phi, x0 = primals
        phi_dot, _x0_dot = tangents

        jax.debug.print("inside solve_jvp")
        x_star = solve(phi, x0)

        if type(phi_dot).__name__ == "Zero":
            return x_star, jnp.zeros_like(x_star)

        def residual_at_solution(active_phi):
            return residual(active_phi, x_star)

        _, residual_phi_dot = jax.jvp(
            residual_at_solution,
            (phi,),
            (phi_dot,),
        )
        x_dot = linear_solve(x_star, phi, -residual_phi_dot)
        return x_star, x_dot
    """
    return solve


__all__ = [
    "DifferentiableSNESPrimitive",
    "LinearSolve",
    "NonlinearSolve",
    "ResidualFunction",
    "TransposeLinearSolve",
    "make_differentiable_snes_solve",
    "set_jvp_diagnostics",
    "get_jvp_diagnostics",
    "get_ad_diagnostics",
    "reset_ad_diagnostics",
    "unregister_primitive_context",
]
