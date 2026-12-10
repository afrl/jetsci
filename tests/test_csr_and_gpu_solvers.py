"""Unit tests for additive JAX-native CSR, GPU preconditioners, Krylov, and Newton solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import jetsci
from jetsci.jax_linear import (
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    CSRMatrix,
    IdentityPreconditioner,
    JacobiPreconditioner,
    LinearSolveInfo,
    LinearSolverConfig,
    SmoothedAggregationAMG,
    build_ell_map_numpy,
    build_jax_preconditioner,
    extract_nodal_blocks_csr,
    resolve_solver_choices,
    solve_cg,
    solve_direct,
    solve_gmres,
    solve_linear,
)
from jetsci.jax_newton_raph import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    newton_solve,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_2d_laplacian_csr(
    nx: int,
    ny: int,
    *,
    scale: float = 1.0,
    build_ell: bool = True,
) -> tuple[CSRMatrix, jax.Array, jax.Array]:
    """Build 2D 5-point Dirichlet Laplacian SPD CSRMatrix on an (nx+1)x(ny+1) grid."""
    nvx, nvy = nx + 1, ny + 1
    n = nvx * nvy
    ix = np.arange(nvx)
    iy = np.arange(nvy)
    gx, gy = np.meshgrid(ix, iy, indexing="xy")
    bc = ((gx == 0) | (gx == nx) | (gy == 0) | (gy == ny)).ravel()

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for y in range(nvy):
        for x in range(nvx):
            i = y * nvx + x
            if bc[i]:
                rows.append(i)
                cols.append(i)
                vals.append(1.0)
            else:
                rows.append(i)
                cols.append(i)
                vals.append(4.0 * scale)
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    j = (y + dy) * nvx + (x + dx)
                    if not bc[j]:
                        rows.append(i)
                        cols.append(j)
                        vals.append(-1.0 * scale)

    A_sc = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    A = CSRMatrix.from_scipy(A_sc, dtype=jnp.float64, build_ell=build_ell)
    coords_x = gx.ravel() / float(nx)
    coords_y = gy.ravel() / float(ny)
    rhs_np = np.where(
        bc,
        0.0,
        scale * (1.0 + np.sin(3.0 * np.pi * coords_x) * np.cos(2.0 * np.pi * coords_y)),
    )
    return A, jnp.asarray(rhs_np, dtype=jnp.float64), jnp.asarray(bc, dtype=jnp.bool_)


def _make_coupled_block_spd_csr(
    nx: int,
    ny: int,
    block_size: int = 2,
    *,
    scale: float = 1.0,
    build_ell: bool = True,
) -> tuple[CSRMatrix, jax.Array, jax.Array]:
    """Build a coupled SPD vector-field CSRMatrix with nodal block_size in {2, 3}."""
    nvx, nvy = nx + 1, ny + 1
    n_nodes = nvx * nvy
    n_dofs = n_nodes * block_size

    # Coupled SPD local block
    if block_size == 2:
        D_loc = np.array([[4.0, 0.7], [0.7, 3.5]], dtype=np.float64) * scale
        C_off = np.array([[-0.9, -0.15], [-0.15, -0.8]], dtype=np.float64) * scale
    else:
        D_loc = np.array(
            [[5.0, 0.6, 0.4], [0.6, 4.5, 0.5], [0.4, 0.5, 4.2]], dtype=np.float64
        ) * scale
        C_off = np.array(
            [[-0.8, -0.1, -0.05], [-0.1, -0.75, -0.1], [-0.05, -0.1, -0.7]],
            dtype=np.float64,
        ) * scale

    bc_dofs = np.zeros(n_dofs, dtype=bool)
    # Clamp x == 0 completely, roller (component 0 fixed) on y == 0
    for y in range(nvy):
        for x in range(nvx):
            node = y * nvx + x
            if x == 0:
                bc_dofs[node * block_size : (node + 1) * block_size] = True
            elif y == 0:
                bc_dofs[node * block_size] = True

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for y in range(nvy):
        for x in range(nvx):
            ni = y * nvx + x
            for a in range(block_size):
                ri = ni * block_size + a
                if bc_dofs[ri]:
                    rows.append(ri)
                    cols.append(ri)
                    vals.append(1.0)
                    continue
                for b in range(block_size):
                    ci = ni * block_size + b
                    if not bc_dofs[ci]:
                        rows.append(ri)
                        cols.append(ci)
                        vals.append(D_loc[a, b])
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < nvx and 0 <= yy < nvy:
                        nj = yy * nvx + xx
                        for b in range(block_size):
                            cj = nj * block_size + b
                            if not bc_dofs[cj]:
                                rows.append(ri)
                                cols.append(cj)
                                vals.append(C_off[a, b])

    A_sc = sp.csr_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.float64)
    A = CSRMatrix.from_scipy(A_sc, dtype=jnp.float64, build_ell=build_ell)
    rng = np.random.default_rng(42)
    b_np = np.where(bc_dofs, 0.0, scale * rng.standard_normal(n_dofs))
    return A, jnp.asarray(b_np, dtype=jnp.float64), jnp.asarray(bc_dofs, dtype=jnp.bool_)


# ---------------------------------------------------------------------------
# 1. Top-level API Invariance
# ---------------------------------------------------------------------------


def test_top_level_jetsci_api_unchanged():
    expected_all = [
        "COOData",
        "to_coo_data",
        "NonlinearSolverType",
        "PreconditionerType",
        "LinearSolverType",
        "LinearSolverOptions",
        "SolverOptions",
        "linear_solver",
        "differentiable_solve",
        "differentiable_linear_solve",
        "build_solver_with_reuse",
        "build_linear_solver_with_reuse",
        "linear_solve",
        "LinearSolverResultInfo",
        "cg_w_info",
        "build_preconditioner",
        "JAXNewtonRaphsonSolver",
        "JAXOPT_AVAILABLE",
        "CUPY_AVAILABLE",
        "PYPARDISO_AVAILABLE",
        "PYAMGX_AVAILABLE",
    ]
    assert jetsci.__all__ == expected_all
    for name in (
        "CSRMatrix",
        "solve_cg",
        "solve_gmres",
        "solve_direct",
        "solve_linear",
        "newton_solve",
        "SmoothedAggregationAMG",
        "ChebyshevPreconditioner",
        "BlockJacobiPreconditioner",
        "build_jax_preconditioner",
    ):
        assert not hasattr(jetsci, name), f"{name} must not leak into top-level jetsci"


# ---------------------------------------------------------------------------
# 2. CSRMatrix, ELLPACK map, and Nodal Block Extraction
# ---------------------------------------------------------------------------


def test_csr_matrix_operations_ell_and_bcsr():
    A_ell, b, _ = _make_2d_laplacian_csr(6, 5, build_ell=True)
    A_bcsr, _, _ = _make_2d_laplacian_csr(6, 5, build_ell=False)

    assert A_ell.ell_data is not None and A_ell.ell_indices is not None
    assert A_bcsr.ell_data is None and A_bcsr.ell_indices is None
    assert A_ell.nnz == A_bcsr.nnz
    assert A_ell.dtype == jnp.float64

    A_dense = A_ell.todense()
    np.testing.assert_allclose(A_ell @ b, A_dense @ b, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(A_bcsr.matvec(b), A_dense @ b, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(A_ell.rmatvec(b), A_dense.T @ b, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(A_ell.diagonal(), jnp.diag(A_dense), rtol=1e-14, atol=1e-14)

    # Non-symmetric rmatvec check
    rng = np.random.default_rng(7)
    M_dense = rng.standard_normal((12, 10))
    M_csr = CSRMatrix.from_scipy(sp.csr_matrix(M_dense), build_ell=True)
    v_in = jnp.asarray(rng.standard_normal(10))
    v_out = jnp.asarray(rng.standard_normal(12))
    np.testing.assert_allclose(M_csr.matvec(v_in), M_dense @ np.asarray(v_in), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(M_csr.rmatvec(v_out), M_dense.T @ np.asarray(v_out), rtol=1e-13, atol=1e-13)

    # astype, scaled, to_scipy_csr, pytree under jit
    A_f32 = A_ell.astype(jnp.float32)
    assert A_f32.dtype == jnp.float32
    assert A_f32.ell_data is not None and A_f32.ell_data.dtype == jnp.float32

    A_sc2 = A_ell.scaled(jnp.asarray(2.5))
    np.testing.assert_allclose(A_sc2 @ b, 2.5 * (A_ell @ b), rtol=1e-13, atol=1e-13)

    rt = A_ell.to_scipy_csr()
    np.testing.assert_allclose(rt.toarray(), np.asarray(A_dense), rtol=1e-14)

    @jax.jit
    def jit_mv(mat, vec):
        return mat.matvec(vec)

    np.testing.assert_allclose(jit_mv(A_ell, b), A_dense @ b, rtol=1e-13, atol=1e-13)


def test_build_ell_map_numpy_edge_cases():
    assert build_ell_map_numpy(np.array([0], dtype=np.int32), np.array([], dtype=np.int32), 0) is None
    # Skewed star graph with 1 dense row of width > max_ell_width returns None
    indptr = np.array([0, 100, 101, 102], dtype=np.int32)
    indices = np.arange(102, dtype=np.int32)
    assert build_ell_map_numpy(indptr, indices, 3, max_ell_width=96) is None

    # Regular tridiagonal graph succeeds
    tri = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(10, 10), format="csr")
    res = build_ell_map_numpy(tri.indptr, tri.indices, 10)
    assert res is not None
    ell_csr_idx, ell_indices, ell_mask = res
    assert ell_csr_idx.shape == (3, 10)
    assert ell_indices.shape == (3, 10)
    assert ell_mask.shape == (3, 10)


def test_extract_nodal_blocks_csr():
    for u in (1, 2, 3):
        A, _, _ = _make_coupled_block_spd_csr(3, 3, block_size=u)
        blocks = extract_nodal_blocks_csr(A, u)
        n_nodes = A.shape[0] // u
        assert blocks.shape == (n_nodes, u, u)
        A_dense = np.asarray(A.todense())
        for n_idx in range(n_nodes):
            expected = A_dense[n_idx * u : (n_idx + 1) * u, n_idx * u : (n_idx + 1) * u]
            np.testing.assert_allclose(blocks[n_idx], expected, rtol=1e-13, atol=1e-13)

    with pytest.raises(ValueError):
        extract_nodal_blocks_csr(A, 0)
    with pytest.raises(ValueError):
        extract_nodal_blocks_csr(A, 5)


# ---------------------------------------------------------------------------
# 3. GPU Preconditioners & build_jax_preconditioner
# ---------------------------------------------------------------------------


def test_identity_and_jacobi_preconditioners_extreme_scale():
    ident = IdentityPreconditioner()
    v = jnp.array([1.0, -2.0, 3.0], dtype=jnp.float64)
    np.testing.assert_allclose(ident(v), v)

    # Extreme scale E = 1e-20 (would break naive 1e-15 zero guard)
    d_tiny = jnp.array([1e-20, 2e-20, 0.0, 4e-20], dtype=jnp.float64)
    mask = jnp.array([False, False, False, True])
    jac = JacobiPreconditioner.from_diagonal(d_tiny, constrained_mask=mask)
    expected = jnp.array([1e20, 0.5e20, 1.0, 1.0], dtype=jnp.float64)
    np.testing.assert_allclose(jac.inv_diag, expected, rtol=1e-13)
    np.testing.assert_allclose(jac(jnp.ones(4)), expected, rtol=1e-13)


@pytest.mark.parametrize("block_size", [2, 3])
@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e20])
def test_block_jacobi_preconditioner_scale_and_roller_bc(block_size: int, scale: float):
    A, b, bc = _make_coupled_block_spd_csr(4, 4, block_size=block_size, scale=scale)
    M = BlockJacobiPreconditioner.from_csr(A, block_size=block_size, constrained_mask=bc)
    assert isinstance(M, BlockJacobiPreconditioner)
    assert M.block_size == block_size

    # Verify M @ D_blocks == I on every nodal block (including roller/clamped BCs)
    raw_blocks = np.asarray(extract_nodal_blocks_csr(A, block_size))
    inv_blocks = np.asarray(M.inv_blocks)
    assert np.all(np.isfinite(inv_blocks))
    eye = np.eye(block_size)
    for k in range(raw_blocks.shape[0]):
        np.testing.assert_allclose(inv_blocks[k] @ raw_blocks[k], eye, rtol=1e-11, atol=1e-11)

    x, info = solve_cg(A.matvec, b, M=M, rtol=1e-11, atol=1e-300, max_iter=500)
    assert bool(info.converged)
    assert float(info.relative_residual) < 1e-10


@pytest.mark.parametrize("work_dtype", ["float64", "float32"])
def test_chebyshev_preconditioner_csr_operator_extreme_scale_and_ad(work_dtype: str):
    A, b, bc = _make_2d_laplacian_csr(10, 10, scale=1e-20)
    M = ChebyshevPreconditioner.from_csr(
        A, degree=4, constrained_mask=bc, work_dtype=work_dtype
    )
    x, info = solve_cg(A.matvec, b, M=M, rtol=1e-10, atol=1e-300, max_iter=500)
    assert bool(info.converged)
    assert float(info.relative_residual) < 1e-9

    # Matrix-free operator mode
    A1, b1, bc1 = _make_2d_laplacian_csr(8, 8, scale=1.0)
    M_op = ChebyshevPreconditioner.from_operator(
        A1.matvec, A1.diagonal(), degree=3, constrained_mask=bc1
    )
    x_op, info_op = solve_cg(A1.matvec, b1, M=M_op, rtol=1e-10, atol=1e-12, max_iter=500)
    assert bool(info_op.converged)
    assert float(info_op.relative_residual) < 1e-9

    # AD safety under @jax.jit + jax.grad
    @jax.jit
    def loss(alpha):
        A_s = A1.scaled(alpha)
        M_s = ChebyshevPreconditioner.from_csr(A_s, degree=3, constrained_mask=bc1)
        sol, _ = solve_cg(A_s.matvec, b1, M=M_s, rtol=1e-12, atol=1e-14, max_iter=500)
        return 0.5 * jnp.dot(b1, sol)

    alpha0 = jnp.asarray(2.0, dtype=jnp.float64)
    val = loss(alpha0)
    grad_ad = jax.grad(loss)(alpha0)
    # Since A(alpha) = alpha * A1 => u(alpha) = (1/alpha) u1 => loss(alpha) = loss(1) / alpha
    # => d loss / d alpha = -loss(alpha) / alpha
    np.testing.assert_allclose(grad_ad, -val / alpha0, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("work_dtype", ["float64", "float32"])
def test_smoothed_aggregation_amg_scalar_and_vector_extreme_scale(work_dtype: str):
    # Scalar 2D Laplacian at extreme scale E = 1e-20
    A, b, bc = _make_2d_laplacian_csr(24, 24, scale=1e-20)
    amg = SmoothedAggregationAMG.from_csr(
        A, block_size=1, constrained_mask=bc, max_coarse_size=64, work_dtype=work_dtype
    )
    assert amg.num_levels >= 2
    x, info = solve_cg(A.matvec, b, M=amg, rtol=1e-10, atol=1e-300, max_iter=100)
    assert bool(info.converged)
    assert int(info.iterations) <= 25
    assert float(info.relative_residual) < 1e-9

    # Coupled 2D vector field with near-nullspace
    A_vec, b_vec, bc_vec = _make_coupled_block_spd_csr(16, 16, block_size=2, scale=1.0)
    n_nodes = 17 * 17
    coords_x = np.tile(np.linspace(0.0, 1.0, 17), 17)
    coords_y = np.repeat(np.linspace(0.0, 1.0, 17), 17)
    B = np.zeros((2 * n_nodes, 3), dtype=np.float64)
    B[0::2, 0] = 1.0
    B[1::2, 1] = 1.0
    B[0::2, 2] = -(coords_y - 0.5)
    B[1::2, 2] = coords_x - 0.5
    amg_vec = SmoothedAggregationAMG.from_csr(
        A_vec,
        block_size=2,
        constrained_mask=bc_vec,
        near_nullspace=B,
        max_coarse_size=64,
        work_dtype=work_dtype,
    )
    assert amg_vec.num_levels >= 2
    x_vec, info_vec = solve_cg(A_vec.matvec, b_vec, M=amg_vec, rtol=1e-10, atol=1e-12, max_iter=100)
    assert bool(info_vec.converged)
    assert int(info_vec.iterations) <= 35


def test_build_jax_preconditioner_dispatcher():
    A, _, bc = _make_coupled_block_spd_csr(6, 6, block_size=2)
    assert isinstance(build_jax_preconditioner("none", A), IdentityPreconditioner)
    assert isinstance(
        build_jax_preconditioner("jacobi", A, constrained_mask=bc), JacobiPreconditioner
    )
    assert isinstance(
        build_jax_preconditioner("block_jacobi", A, block_size=2, constrained_mask=bc),
        BlockJacobiPreconditioner,
    )
    assert isinstance(
        build_jax_preconditioner("chebyshev", A, constrained_mask=bc),
        ChebyshevPreconditioner,
    )
    assert isinstance(
        build_jax_preconditioner("amg", A, block_size=2, constrained_mask=bc),
        SmoothedAggregationAMG,
    )
    with pytest.raises(ValueError):
        build_jax_preconditioner("unknown_prec", A)


# ---------------------------------------------------------------------------
# 4. Linear Solvers: solve_cg, solve_gmres, solve_direct, solve_linear
# ---------------------------------------------------------------------------


def test_solve_cg_x0_breakdown_and_ad():
    A, b, bc = _make_2d_laplacian_csr(6, 6)
    M = JacobiPreconditioner.from_csr(A, constrained_mask=bc)
    x_ref = jnp.linalg.solve(A.todense(), b)

    # Poor initial guess x0 should still converge tightly
    x0_bad = jnp.ones_like(b) * 1e4
    x, info = solve_cg(A.matvec, b, x0=x0_bad, M=M, rtol=1e-10, atol=1e-12, max_iter=500)
    assert bool(info.converged)
    np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-8)

    # Indefinite operator triggers breakdown guard without NaN
    A_indef = jnp.diag(jnp.array([-2.0, -3.0, 1.0, 4.0], dtype=jnp.float64))
    b_indef = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
    x_bad, info_bad = solve_cg(lambda v: A_indef @ v, b_indef, max_iter=20)
    assert bool(jnp.all(jnp.isfinite(x_bad)))
    assert not bool(info_bad.converged)

    # Forward & reverse AD with x0 under @jax.jit
    A_small = jnp.array([[5.0, 1.0, 0.2], [1.0, 4.0, 0.5], [0.2, 0.5, 3.0]], dtype=jnp.float64)
    b_small = jnp.array([1.0, -2.0, 3.0], dtype=jnp.float64)

    @jax.jit
    def cg_map(theta):
        mat = A_small + theta * jnp.eye(3, dtype=jnp.float64)
        sol, _ = solve_cg(
            lambda v: mat @ v,
            b_small,
            x0=jnp.array([0.5, -0.5, 0.25], dtype=jnp.float64),
            rtol=1e-13,
            atol=1e-14,
            max_iter=100,
        )
        return sol

    def exact_map(theta):
        mat = A_small + theta * jnp.eye(3, dtype=jnp.float64)
        return jnp.linalg.solve(mat, b_small)

    th = jnp.asarray(0.7, dtype=jnp.float64)
    np.testing.assert_allclose(jax.jacfwd(cg_map)(th), jax.jacfwd(exact_map)(th), rtol=1e-9)
    np.testing.assert_allclose(
        jax.grad(lambda t: jnp.sum(cg_map(t) ** 2))(th),
        jax.grad(lambda t: jnp.sum(exact_map(t) ** 2))(th),
        rtol=1e-9,
    )


def test_solve_gmres_nonsymmetric_restart_and_ad():
    rng = np.random.default_rng(123)
    n = 24
    base = 4.0 * np.eye(n) + 0.35 * rng.standard_normal((n, n))
    # Make strongly non-symmetric
    base = base + 0.5 * np.triu(rng.standard_normal((n, n)), 1)
    A_dense = jnp.asarray(base, dtype=jnp.float64)
    A_csr = CSRMatrix.from_scipy(sp.csr_matrix(base), build_ell=True)
    b = jnp.asarray(rng.standard_normal(n), dtype=jnp.float64)
    M = BlockJacobiPreconditioner.from_csr(A_csr, block_size=2)

    x, info = solve_gmres(
        A_csr.matvec,
        b,
        M=M,
        rtol=1e-11,
        atol=1e-13,
        restart=8,
        max_iter=400,
        transpose_matvec=A_csr.rmatvec,
    )
    x_ref = jnp.linalg.solve(A_dense, b)
    assert bool(info.converged)
    assert info.method == "gmres"
    np.testing.assert_allclose(x, x_ref, rtol=1e-9, atol=1e-9)

    # Reverse & forward AD on non-symmetric system under @jax.jit
    @jax.jit
    def gmres_map(theta):
        mat = A_dense + theta * jnp.eye(n, dtype=jnp.float64)
        prec = JacobiPreconditioner.from_diagonal(jnp.diag(mat))
        sol, _ = solve_gmres(
            lambda v: mat @ v,
            b,
            M=prec,
            rtol=1e-12,
            atol=1e-14,
            restart=12,
            max_iter=200,
        )
        return sol

    def exact_map(theta):
        return jnp.linalg.solve(A_dense + theta * jnp.eye(n, dtype=jnp.float64), b)

    th = jnp.asarray(0.4, dtype=jnp.float64)
    np.testing.assert_allclose(jax.jacfwd(gmres_map)(th), jax.jacfwd(exact_map)(th), rtol=1e-8)
    np.testing.assert_allclose(
        jax.grad(lambda t: jnp.dot(b, gmres_map(t)))(th),
        jax.grad(lambda t: jnp.dot(b, exact_map(t)))(th),
        rtol=1e-8,
    )


def test_solve_direct_spd_indefinite_nonsymmetric_and_scipy():
    A_spd, b, _ = _make_2d_laplacian_csr(5, 5)
    x_jax, info_jax = solve_direct(A_spd, b, symmetric=True, backend="jax")
    x_sc, info_sc = solve_direct(A_spd, b, symmetric=True, backend="scipy")
    assert bool(info_jax.converged) and bool(info_sc.converged)
    np.testing.assert_allclose(x_jax, x_sc, rtol=1e-11, atol=1e-11)

    # Symmetric indefinite saddle-point matrix: Cholesky fails -> automatic LU fallback
    A_saddle = jnp.array(
        [[2.0, 0.0, 1.0], [0.0, 3.0, -1.0], [1.0, -1.0, 0.0]], dtype=jnp.float64
    )
    b_s = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
    x_s, info_s = solve_direct(A_saddle, b_s, symmetric=True, backend="jax")
    assert bool(info_s.converged)
    np.testing.assert_allclose(A_saddle @ x_s, b_s, rtol=1e-12, atol=1e-12)

    # Non-symmetric direct
    A_ns = jnp.array([[3.0, 2.0], [-1.0, 4.0]], dtype=jnp.float64)
    b_ns = jnp.array([5.0, 3.0], dtype=jnp.float64)
    x_ns, info_ns = solve_direct(A_ns, b_ns, symmetric=False, backend="jax")
    assert bool(info_ns.converged)
    np.testing.assert_allclose(A_ns @ x_ns, b_ns, rtol=1e-12, atol=1e-12)


def test_resolve_solver_choices_and_solve_linear():
    cfg_auto = LinearSolverConfig()
    assert resolve_solver_choices(
        200,
        cfg_auto,
        is_csr=True,
        symmetric=True,
        block_size=1,
        has_diag=True,
        has_nodal_blocks=False,
        reuse_operator=False,
        traced=False,
    ) == ("direct", "none")

    assert resolve_solver_choices(
        2000,
        cfg_auto,
        is_csr=True,
        symmetric=True,
        block_size=1,
        has_diag=True,
        has_nodal_blocks=False,
        reuse_operator=True,
        traced=False,
    ) == ("cg", "amg")

    assert resolve_solver_choices(
        2000,
        LinearSolverConfig(method="cg", preconditioner="amg"),
        is_csr=True,
        symmetric=True,
        block_size=2,
        has_diag=True,
        has_nodal_blocks=True,
        reuse_operator=False,
        traced=True,
    ) == ("cg", "block_jacobi")

    assert resolve_solver_choices(
        2000,
        cfg_auto,
        is_csr=False,
        symmetric=False,
        block_size=2,
        has_diag=True,
        has_nodal_blocks=True,
        reuse_operator=False,
        traced=False,
    ) == ("gmres", "block_jacobi")

    # End-to-end solve_linear on CSR and matrix-free
    A, b, bc = _make_2d_laplacian_csr(8, 8)
    x_csr, info_csr = solve_linear(
        A,
        b,
        LinearSolverConfig(method="cg", preconditioner="chebyshev", rtol=1e-10),
        constrained_mask=bc,
    )
    assert isinstance(info_csr, LinearSolveInfo)
    assert bool(info_csr.converged)
    assert info_csr.method == "cg"

    x_mf, info_mf = solve_linear(
        A.matvec,
        b,
        LinearSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-10),
        diag=A.diagonal(),
        constrained_mask=bc,
    )
    assert bool(info_mf.converged)
    np.testing.assert_allclose(x_csr, x_mf, rtol=1e-8, atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Nonlinear Solver: newton_solve (Armijo NaN guard + IFT AD)
# ---------------------------------------------------------------------------


def test_newton_solve_armijo_nan_guard_neohookean_style():
    """Verify Armijo line search backtracks away from NaN domain singularities (log(1 - u))."""

    def residual(u, p):
        # Singular at u >= 1.0 (mimics det(F) <= 0 -> log(J) = NaN in Neo-Hookean elasticity)
        return u - p * jnp.log(1.0 - u) - 0.85

    def tangent_solve(u, p, rhs, *, transpose=False):
        jac = 1.0 + p / (1.0 - u)
        return rhs / jac, LinearSolveInfo(1, 0.0, 0.0, True, "direct", "none")

    cfg = NonlinearSolverConfig(max_iter=30, rtol=1e-11, atol=1e-12, line_search=True)
    p = jnp.asarray(0.5, dtype=jnp.float64)
    # Initial guess near 0 causes full Newton step to overshoot u > 1.0 -> NaN!
    u0 = jnp.asarray([-0.5], dtype=jnp.float64)

    # Eager path
    u_eager, info_eager = newton_solve(residual, tangent_solve, u0, p, cfg)
    assert isinstance(info_eager, NonlinearSolveInfo)
    assert bool(info_eager.converged)
    assert bool(jnp.all(jnp.isfinite(u_eager)))
    assert float(jnp.linalg.norm(residual(u_eager, p))) < 1e-11

    # Traced (@jax.jit) path
    u_traced, info_traced = jax.jit(
        lambda p_in: newton_solve(residual, tangent_solve, u0, p_in, cfg)
    )(p)
    assert bool(info_traced.converged)
    np.testing.assert_allclose(u_traced, u_eager, rtol=1e-12, atol=1e-12)


def test_newton_solve_nonsymmetric_ift_ad_under_jit():
    """Verify exact forward (jacfwd) and reverse (grad) IFT AD on a non-symmetric system."""

    def residual(u, params):
        a = params["a"]
        b = params["b"]
        return jnp.array(
            [
                a * u[0] + 0.3 * u[0] ** 3 + 0.4 * u[1] - b[0],
                -0.25 * u[0] + 2.5 * u[1] + 0.2 * u[1] ** 3 - b[1],
            ],
            dtype=jnp.float64,
        )

    def tangent_solve(u, params, rhs, *, transpose=False):
        J = jax.jacfwd(lambda u_: residual(u_, params))(u)
        M = J.T if transpose else J
        return solve_direct(M, rhs, symmetric=False)

    cfg = NonlinearSolverConfig(max_iter=25, rtol=1e-12, atol=1e-13)
    u0 = jnp.zeros((2,), dtype=jnp.float64)
    params = {"a": jnp.asarray(3.0, dtype=jnp.float64), "b": jnp.array([1.2, -0.8], dtype=jnp.float64)}

    @jax.jit
    def solve_u(p):
        u_star, _ = newton_solve(residual, tangent_solve, u0, p, cfg, symmetric=False)
        return u_star

    u_star = solve_u(params)
    assert float(jnp.linalg.norm(residual(u_star, params))) < 1e-12

    # Analytical IFT derivative: du/dp = -J_u^{-1} J_p
    J_u = jax.jacfwd(lambda u_: residual(u_, params))(u_star)
    J_a = jax.jacfwd(lambda a_: residual(u_star, {"a": a_, "b": params["b"]}))(params["a"])
    J_b = jax.jacfwd(lambda b_: residual(u_star, {"a": params["a"], "b": b_}))(params["b"])
    expected_du_da = -jnp.linalg.solve(J_u, J_a)
    expected_du_db = -jnp.linalg.solve(J_u, J_b)

    # Forward-mode AD (jacfwd)
    jac_fwd = jax.jacfwd(solve_u)(params)
    np.testing.assert_allclose(jac_fwd["a"], expected_du_da, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(jac_fwd["b"], expected_du_db, rtol=1e-9, atol=1e-9)

    # Reverse-mode AD (grad) on scalar objective L(u) = w^T u
    w = jnp.array([1.5, -0.7], dtype=jnp.float64)
    grad_rev = jax.grad(lambda p: jnp.dot(w, solve_u(p)))(params)
    np.testing.assert_allclose(grad_rev["a"], jnp.dot(w, expected_du_da), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(grad_rev["b"], w @ expected_du_db, rtol=1e-9, atol=1e-9)
