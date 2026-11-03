"""CUDA/PETSc regressions for implicit derivatives and explicit history state.

Run on the Linux GPU machine: pytest -q tests/test_differentiable_snes_history.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import jetsci
from jetsci.petsc_snes.solver_lifecycle import destroy_petsc_solver, get_petsc_solver_objects_from_key
from jetsci.petsc_snes import differentiable_snes as snes_ad


def test_derivative_context_reuses_traces_and_releases_on_cleanup(monkeypatch):
    """Same functions/shapes, different numerical data must not retrace AD."""
    traces = {"residual": 0}

    def residual(p, x):
        if isinstance(p, jax.core.Tracer) or isinstance(x, jax.core.Tracer):
            traces["residual"] += 1
        return (2.0 + p[0]) * x - p[1:]

    def jacobian(p, x):
        return jetsci.COOData(
            shape=jnp.array([2, 2]), rows=jnp.array([0, 1]),
            cols=jnp.array([0, 1]), vals=jnp.full((2,), 2.0 + p[0]),
        )

    options = jetsci.SolverOptions(
        nonlinear_solver_type=jetsci.NonlinearSolverType.PETSC_SNES,
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        nonlinear_absolute_tol=1e-12, nonlinear_relative_tol=1e-12,
        linear_absolute_tol=1e-12, linear_relative_tol=1e-12,
    )
    p = jnp.array([0.5, 1.2, -0.4], dtype=jnp.float64)
    direction = jnp.array([0.2, -0.3, 0.1], dtype=p.dtype)
    x0 = jnp.zeros(2, dtype=p.dtype)
    _, options = jetsci.differentiable_solve(options, residual, jacobian, x0, p)
    solver, _ = get_petsc_solver_objects_from_key(options.solver_key)

    def solve(p):
        return jetsci.differentiable_solve(options, residual, jacobian, x0, p)[0]

    def exact(p):
        return p[1:] / (2.0 + p[0])

    grad = jax.grad(lambda p: jnp.sum(solve(p)))
    try:
        # Warm both forward and transposed compiled kernels.
        jax.jvp(solve, (p,), (direction,))[1].block_until_ready()
        grad(p).block_until_ready()
        context = next(iter(solver._derivative_contexts.values()))
        warmed_traces = traces["residual"]
        for shift in (0.01, 0.03, -0.02):
            active = p + shift
            actual = jax.jvp(solve, (active,), (direction,))
            actual[1].block_until_ready()
            expected = jax.jvp(exact, (active,), (direction,))
            np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-10)
            np.testing.assert_allclose(grad(active), jax.grad(lambda p: jnp.sum(exact(p)))(active), atol=1e-10)
        assert traces["residual"] == warmed_traces
        assert len(solver._derivative_contexts) == 1
        assert next(iter(solver._derivative_contexts.values())) is context

        # A distinct callback gets its own context even on the same solver.
        other = snes_ad.DifferentiableSNESPrimitive(
            residual=lambda p, x: residual(p, x) - 0.1,
            jacobian=jacobian, solver_key=options.solver_key,
        )
        assert snes_ad._get_derivative_context(other) is not context
        assert len(solver._derivative_contexts) == 2
        _, pullback = jax.vjp(solve, p)
        monkeypatch.setattr(snes_ad, "_MAX_DERIVATIVE_CONTEXTS", 2)
        third = snes_ad.DifferentiableSNESPrimitive(
            residual=lambda p, x: residual(p, x) - 0.2,
            jacobian=jacobian, solver_key=options.solver_key,
        )
        snes_ad._get_derivative_context(other)  # make the original oldest
        snes_ad._get_derivative_context(third)
        assert len(solver._derivative_contexts) == 2
        assert context not in solver._derivative_contexts.values()
        # Eviction must not invalidate an already-saved reverse linearization.
        np.testing.assert_allclose(
            pullback(jnp.ones_like(x0))[0],
            jax.grad(lambda p: jnp.sum(exact(p)))(p), atol=1e-10,
        )
    finally:
        destroy_petsc_solver(options.solver_key)
    assert not solver._derivative_contexts


def test_public_snes_history_derivatives():
    # A nonsymmetric, parameter-dependent operator catches transpose errors
    # and reuse of the last step's matrix in an earlier step's adjoint.
    def matrix(p):
        return jnp.array([[2.0 + p[0], 0.3], [-0.2, 3.0 + p[0]]])

    def residual(p, x):
        return matrix(p) @ x - p[1:]

    def jacobian(p, x):
        del x
        a = matrix(p)
        return jetsci.COOData(
            shape=jnp.array([2, 2]), rows=jnp.array([0, 0, 1, 1]),
            cols=jnp.array([0, 1, 0, 1]), vals=a.reshape(-1),
        )

    options = jetsci.SolverOptions(
        nonlinear_solver_type=jetsci.NonlinearSolverType.PETSC_SNES,
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        nonlinear_absolute_tol=1e-12, nonlinear_relative_tol=1e-12,
        linear_absolute_tol=1e-12, linear_relative_tol=1e-12,
        linear_max_iter=100,
    )
    theta = jnp.array([0.5, 1.2, -0.4], dtype=jnp.float64)
    direction = jnp.array([0.2, -0.3, 0.1], dtype=jnp.float64)
    x0 = jnp.zeros(2, dtype=jnp.float64)
    _, options = jetsci.differentiable_solve(options, residual, jacobian, x0, theta)

    def solve(p):
        return jetsci.differentiable_solve(options, residual, jacobian, x0, p)[0]

    def history(p, use_petsc):
        # Carry only the current constitutive state, never a solver/iteration
        # tape. Four steps exercise the complete history chain rule.
        state = p[1:]
        for step in range(4):
            data = jnp.concatenate((p[:1] + 0.15 * step, state))
            offset = 0.1 * (step + 1)

            def step_residual(parameters, x, offset=offset):
                return residual(parameters, x) - offset

            # Distinct residual closures share one key. An older adjoint
            # must not pick up the last closure stored in a mutable registry.
            x = jetsci.differentiable_solve(
                options, step_residual, jacobian, x0, data,
            )[0] if use_petsc else jnp.linalg.solve(matrix(data), state + offset)
            state = 0.6 * state + jnp.tanh(x)
        return jnp.sum(state**2)

    try:
        expected = jnp.linalg.inv(matrix(theta))
        expected_solution = jnp.linalg.solve(matrix(theta), theta[1:])
        expected_jacobian = jnp.column_stack((-expected @ expected_solution, expected))
        # Exercise a single callback before jacfwd batches its RHS vectors.
        # An output/RHS buffer swap corrupts inputs and reads uninitialized
        # output memory; verify the parameters also survive unchanged.
        theta_before = np.asarray(theta).copy()
        actual_solution, actual_dot = jax.jvp(solve, (theta,), (direction,))
        actual_dot.block_until_ready()
        np.testing.assert_allclose(actual_solution, expected_solution, atol=1e-9)
        np.testing.assert_allclose(actual_dot, expected_jacobian @ direction, atol=1e-9)
        np.testing.assert_array_equal(np.asarray(theta), theta_before)
        np.testing.assert_allclose(jax.jacfwd(solve)(theta)[:, 1:], expected, atol=1e-9)
        np.testing.assert_allclose(jax.jacrev(solve)(theta), jax.jacfwd(solve)(theta), atol=1e-9)
        np.testing.assert_allclose(jax.jit(solve)(theta), solve(theta), atol=1e-9)
        batch = jnp.stack((theta, theta + 0.1))
        np.testing.assert_allclose(
            jax.vmap(solve)(batch), jax.vmap(lambda p: jnp.linalg.solve(matrix(p), p[1:]))(batch), atol=1e-9,
        )
        for transformed in (False, True):
            petsc_history = lambda p: history(p, True)
            jax_history = lambda p: history(p, False)
            if transformed:
                petsc_history = jax.jit(petsc_history)
                jax_history = jax.jit(jax_history)
            actual_value, actual_dot = jax.jvp(petsc_history, (theta,), (direction,))
            expected_value, expected_dot = jax.jvp(jax_history, (theta,), (direction,))
            np.testing.assert_allclose(actual_value, expected_value, atol=1e-9)
            np.testing.assert_allclose(actual_dot, expected_dot, atol=1e-9)
            gradient = jax.grad(petsc_history)(theta)
            np.testing.assert_allclose(gradient, jax.grad(jax_history)(theta), atol=1e-9)
            np.testing.assert_allclose(jnp.vdot(gradient, direction), actual_dot, atol=1e-9)
        np.testing.assert_array_equal(
            jax.grad(lambda guess: jnp.sum(jetsci.differentiable_solve(
                options, residual, jacobian, guess, theta,
            )[0]))(x0), jnp.zeros_like(x0),
        )
    finally:
        destroy_petsc_solver(options.solver_key)
