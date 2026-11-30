"""Linux/GPU: time only JetSci's public solve; JETSCI_MATRIX_FILE selects a CSV."""
import os
from pathlib import Path
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
import jetsci
from jetsci.lifecycle import destroy_linear_solver


def test_public_linear_solve_timing():
    jax.config.update("jax_enable_x64", True)
    path = Path(os.environ.get("JETSCI_MATRIX_FILE", "sparse_matrix_coo_500.csv"))
    if not path.is_absolute():
        path = Path(__file__).parent / "matrixFiles" / path
    entries = np.loadtxt(path, delimiter=",", ndmin=2)
    assert entries.shape[1] == 3 and np.isfinite(entries).all()
    assert (entries[:, :2] >= 1).all() and (entries[:, :2] == np.floor(entries[:, :2])).all()
    rows, cols = (jnp.asarray(entries[:, i], dtype=jnp.int32) - 1 for i in (0, 1))
    values = jnp.asarray(entries[:, 2], dtype=jnp.float64)
    n = int(entries[:, :2].max())

    def A(_):
        return jetsci.COOData(shape=jnp.array([n, n]), rows=rows, cols=cols, vals=values)

    def matvec(x):
        return jnp.zeros(n, dtype=x.dtype).at[rows].add(values * x[cols])

    expected = jax.random.normal(jax.random.key(42), (n,), dtype=jnp.float64)
    rhs = matvec(expected).block_until_ready()
    x0 = jnp.zeros_like(expected).block_until_ready()
    options = jetsci.LinearSolverOptions(
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_NONE,
        linear_relative_tol=1e-8, linear_absolute_tol=1e-12, linear_max_iter=10000,
    )
    try:
        for call in range(3):  # One first-call/warmup, then two measured repeats.
            start = perf_counter()
            x, options, _ = jetsci.differentiable_linear_solve(options, A, lambda _: rhs, x0)
            x.block_until_ready()
            elapsed = perf_counter() - start
            residual = float(jnp.linalg.norm(matvec(x) - rhs))
            error = float(jnp.linalg.norm(x - expected) / jnp.linalg.norm(expected))
            print(f"{'first' if call == 0 else f'repeat {call}'}: {elapsed:.6f}s; residual={residual:.6g}; relative_x_error={error:.6g}", flush=True)
            assert residual <= max(1e-12, 1e-8 * float(jnp.linalg.norm(rhs)))
            assert error <= 1e-5
    finally:
        if options.solver_key is not None:
            destroy_linear_solver(options.solver_key)
