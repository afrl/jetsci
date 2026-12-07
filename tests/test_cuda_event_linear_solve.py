"""Linux/CUDA smoke test for direct callback pointers and event-ordered KSP.

Run before the large benchmarks:
  python -m pytest -s -q tests/test_cuda_event_linear_solve.py

No CuPy or DLPack conversion in the experimental callback path. Package/matrix
setup still uses the existing JetSCI implementation and its dependencies.
Not CUDA-graph compatible; one completion-event host wait protects Vec reuse.
"""

import json
from threading import RLock

import jax
import jax.numpy as jnp
from jax.experimental.buffer_callback import buffer_callback
import numpy as np
from petsc4py import PETSc

import jetsci
from jetsci.lifecycle import build_linear_solver_with_reuse, destroy_linear_solver

jax.config.update("jax_enable_x64", True)


def test_cuda_event_linear_solve():
    assert jax.default_backend() == "gpu", "Run this test on the Linux CUDA worker, not the local CPU machine."
    assert PETSc.COMM_WORLD.getSize() == 1, "Event leases currently require one MPI rank/device."
    matrix = jnp.array([[4., -1., .2], [-1., 3., -.4], [.2, -.4, 2.]], dtype=jnp.float64)
    rows, cols = np.indices((3, 3))
    options = jetsci.LinearSolverOptions(
        linear_solver_type=jetsci.LinearSolverType.PETSC_CG,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        linear_relative_tol=1e-12, linear_absolute_tol=1e-14, linear_max_iter=100,
    )
    solver, options = build_linear_solver_with_reuse(options, jetsci.COOData(
        shape=jnp.array([3, 3]), rows=jnp.asarray(rows.ravel()),
        cols=jnp.asarray(cols.ravel()), vals=matrix.ravel()))
    try:
        solver.ksp.setUp()
        solver.prepare_cuda_event_rebinding(3)
        lock = RLock()

        def make_callback(transpose):
            def callback(ctx, out, rhs):
                with lock:
                    solver.solve_from_device_buffers_events(ctx, out, rhs, transpose=transpose)
                    if solver.ksp.getConvergedReason() <= 0:
                        raise RuntimeError(f"Event CG failed: transpose={transpose}, reason={solver.ksp.getConvergedReason()}")
            return callback

        normal_callback, transpose_callback = make_callback(False), make_callback(True)

        def normal(_, rhs):
            return buffer_callback(normal_callback, jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                                   vmap_method="sequential")(rhs)

        def transpose(_, rhs):
            return buffer_callback(transpose_callback, jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                                   vmap_method="sequential")(rhs)

        # symmetric=False deliberately exercises the explicit transpose callback
        # in reverse AD, even though CG requires this test matrix to be SPD.
        def solve(a, rhs):
            return jax.lax.custom_linear_solve(lambda v: a @ v, rhs, solve=normal,
                                             transpose_solve=transpose, symmetric=False)

        compiled = jax.jit(solve)
        jvp = jax.jit(lambda a, b, d: jax.jvp(lambda r: solve(a, r), (b,), (d,)))
        reverse = jax.jit(jax.value_and_grad(lambda b, a, w: jnp.vdot(w, solve(a, b)), argnums=0))
        transpose_only = jax.jit(lambda b: transpose(None, b))
        rhs = jnp.array([1., -2., .3])
        direction = jnp.array([.2, .4, -.1])
        weights = jnp.array([-.3, .5, 1.2])
        for scale in (1., -.5, 2., 0., 1.5):
            b = scale * rhs
            expected = jnp.linalg.solve(matrix, b)
            np.testing.assert_allclose(compiled(matrix, b), expected, atol=1e-11, rtol=1e-10)
            value, tangent = jvp(matrix, b, direction)
            np.testing.assert_allclose(value, expected, atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(tangent, jnp.linalg.solve(matrix, direction), atol=1e-11, rtol=1e-10)
            loss, gradient = reverse(b, matrix, weights)
            np.testing.assert_allclose(loss, jnp.vdot(weights, expected), atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(gradient, jnp.linalg.solve(matrix.T, weights), atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(transpose_only(b), jnp.linalg.solve(matrix.T, b), atol=1e-11, rtol=1e-10)
            np.testing.assert_array_equal(b, scale * rhs)  # no RHS mutation
            assert solver._cuda_event_rebinder._owners is None
            assert not solver._cuda_event_rebinder._rhs_placed
            assert not solver._cuda_event_rebinder._out_placed
        # Chain changing RHS values inside one XLA execution, rather than only
        # launching separate Python calls with identical device-buffer layouts.
        def history(a, initial):
            def step(state, _):
                state = solve(a, state) + .1
                return state, state
            return jax.lax.scan(step, initial, xs=None, length=4)[0]

        actual = jax.jit(history)(matrix, rhs)
        expected = rhs
        for _ in range(4):
            expected = jnp.linalg.solve(matrix, expected) + .1
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-10)
        lease = solver._cuda_event_rebinder
        print("CUDA_EVENT_CHECK " + json.dumps({
            "jax_version": jax.__version__, "petsc_version": PETSc.Sys.getVersion(),
            "device": lease.device, "xla_stream": lease._callback_stream,
            "petsc_stream": lease._petsc_stream, "petsc_context": lease._petsc_context,
            "checks": ["primal", "jvp", "reverse", "transpose", "zero_rhs", "changing_rhs", "scan"],
            "completion": "solve event host wait before Vec reset, not device-wide synchronization",
        }), flush=True)
    finally:
        destroy_linear_solver(options.solver_key)
