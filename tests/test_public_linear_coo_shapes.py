"""Public sparse linear solve: both documented COOData shape forms, primal/AD.

Run in the Linux CUDA/PETSc test environment, not on the Windows source host.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import jetsci
from jetsci.lifecycle import destroy_linear_solver


@pytest.mark.parametrize("array_shape", [False, True], ids=["tuple_shape", "array_shape"])
@pytest.mark.parametrize("transpose", [False, True], ids=["normal", "transpose"])
def test_public_linear_coo_shapes(array_shape, transpose):
    jax.config.update("jax_enable_x64", True)
    # Nonsymmetric matrix exposes incorrect transpose handling too.
    matrix = jnp.array([[3., .4], [-.2, 2.]])
    rhs = jnp.array([1., -.3])
    coo = jetsci.COOData(
        shape=jnp.array([2, 2]) if array_shape else (2, 2),
        rows=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        cols=jnp.array([0, 1, 0, 1], dtype=jnp.int32), vals=matrix.reshape(-1),
    )
    options = jetsci.LinearSolverOptions(
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_NONE,
        linear_relative_tol=1e-12, linear_absolute_tol=1e-14, linear_max_iter=100,
    )
    A = lambda x, scale: coo
    b = lambda x, scale: scale * rhs
    x0 = jnp.zeros_like(rhs)
    expected = jnp.linalg.solve(matrix.T if transpose else matrix, rhs)
    try:
        actual, options, _ = jetsci.differentiable_linear_solve(
            options, A, b, x0, jnp.array(1.), transpose=transpose,
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)

        def solve(scale):
            return jetsci.differentiable_linear_solve(
                options, A, b, x0, scale, transpose=transpose,
            )[0]

        value, tangent = jax.jvp(solve, (jnp.array(1.),), (jnp.array(.25),))
        np.testing.assert_allclose(value, expected, atol=1e-10)
        np.testing.assert_allclose(tangent, .25 * expected, atol=1e-10)
        np.testing.assert_allclose(jax.grad(lambda scale: jnp.sum(solve(scale)))(jnp.array(1.)),
                                   jnp.sum(expected), atol=1e-10)
    finally:
        if options.solver_key is not None:
            destroy_linear_solver(options.solver_key)
