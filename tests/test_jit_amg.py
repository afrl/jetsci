"""Tests for top-level JIT-compatible AMG (AMGSymbolicHierarchy) and ambient trace detection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

import jetsci
import jetsci.jax_linear as jl
from jetsci.jax_linear import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    CSRMatrix,
    IdentityPreconditioner,
    JacobiPreconditioner,
    LinearSolverConfig,
    SmoothedAggregationAMG,
    solve_cg,
    solve_direct,
    solve_linear,
)
from jetsci.jax_newton_raph import (
    NonlinearSolverConfig,
    PicardSolverConfig,
    newton_solve,
    picard_solve,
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
) -> tuple[CSRMatrix, jax.Array, jax.Array, np.ndarray, np.ndarray]:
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
    return A, jnp.asarray(rhs_np, dtype=jnp.float64), jnp.asarray(bc, dtype=jnp.bool_), coords_x, coords_y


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
    rng = np.random.default_rng(42 + block_size)
    b_np = np.where(bc_dofs, 0.0, scale * rng.standard_normal(n_dofs))
    return A, jnp.asarray(b_np, dtype=jnp.float64), jnp.asarray(bc_dofs, dtype=jnp.bool_)


# ---------------------------------------------------------------------------
# 1. API Export Placement
# ---------------------------------------------------------------------------


def test_amg_symbolic_hierarchy_export_location():
    assert "AMGSymbolicHierarchy" in jl.__all__
    assert not hasattr(jetsci, "AMGSymbolicHierarchy")
    assert "AMGSymbolicHierarchy" not in jetsci.__all__


# ---------------------------------------------------------------------------
# 2. Pure-JAX JIT AMG across block_size, extreme scales, and work_dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [1, 2, 3])
@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e20])
@pytest.mark.parametrize("work_dtype", ["float64", "float32"])
def test_jit_amg_scalar_vector_extreme_scales_and_dtypes(
    block_size: int, scale: float, work_dtype: str
):
    if block_size == 1:
        A, b, bc, _, _ = _make_2d_laplacian_csr(18, 18, scale=scale)
    elif block_size == 2:
        A, b, bc = _make_coupled_block_spd_csr(12, 12, block_size=2, scale=scale)
    else:
        A, b, bc = _make_coupled_block_spd_csr(10, 10, block_size=3, scale=scale)

    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr,
        A.indices,
        A.shape,
        block_size=block_size,
        constrained_mask=bc,
        max_coarse_size=64,
        work_dtype=work_dtype,
    )
    assert hier.num_levels >= 2

    @jax.jit
    def jit_solve(a_data, rhs):
        A_dyn = CSRMatrix(
            data=a_data,
            indices=A.indices,
            indptr=A.indptr,
            shape=A.shape,
        )
        amg = hier.build_amg(A_dyn, constrained_mask=bc)
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(
                method="cg",
                preconditioner="amg",
                rtol=1e-11,
                atol=1e-300,
                max_iter=200,
            ),
            preconditioner=amg,
        )

    x_amg, info = jit_solve(A.data, b)
    x_ref, _ = solve_direct(A, b, symmetric=True, backend="scipy")

    assert bool(info.converged)
    assert info.method == "cg"
    assert info.preconditioner == "amg"
    assert int(info.iterations) <= 45
    assert float(info.relative_residual) < 1e-10
    ref_norm = float(jnp.linalg.norm(x_ref))
    rel_err = float(jnp.linalg.norm(x_amg - x_ref)) / max(ref_norm, 1e-300)
    assert rel_err < 1e-9


def test_jit_amg_near_nullspace_vector_field():
    A_vec, b_vec, bc_vec = _make_coupled_block_spd_csr(14, 14, block_size=2, scale=1.0)
    n_nodes = 15 * 15
    coords_x = np.tile(np.linspace(0.0, 1.0, 15), 15)
    coords_y = np.repeat(np.linspace(0.0, 1.0, 15), 15)
    B = np.zeros((2 * n_nodes, 3), dtype=np.float64)
    B[0::2, 0] = 1.0
    B[1::2, 1] = 1.0
    B[0::2, 2] = -(coords_y - 0.5)
    B[1::2, 2] = coords_x - 0.5

    hier = AMGSymbolicHierarchy.from_sparsity(
        A_vec.indptr,
        A_vec.indices,
        A_vec.shape,
        block_size=2,
        constrained_mask=bc_vec,
        near_nullspace=B,
        max_coarse_size=64,
        work_dtype="float64",
    )
    assert hier.num_levels >= 2

    @jax.jit
    def solve_fn(a_data, rhs):
        A_dyn = CSRMatrix(
            data=a_data,
            indices=A_vec.indices,
            indptr=A_vec.indptr,
            shape=A_vec.shape,
        )
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=150),
            block_size=2,
            constrained_mask=bc_vec,
            amg_hierarchy=hier,
        )

    x_amg, info = solve_fn(A_vec.data, b_vec)
    x_ref, _ = solve_direct(A_vec, b_vec, symmetric=True, backend="scipy")
    assert bool(info.converged)
    assert info.preconditioner == "amg"
    assert int(info.iterations) <= 35
    np.testing.assert_allclose(np.asarray(x_amg), np.asarray(x_ref), rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Zero Retracing Across Repeated Calls with Updated A.data
# ---------------------------------------------------------------------------


def test_jit_amg_zero_retracing_explicit_and_auto_hierarchy():
    A, b, bc, _, _ = _make_2d_laplacian_csr(16, 16, scale=1.0)
    rows = A.row_indices()
    is_diag = rows == A.indices
    free_diag = is_diag & (~bc[rows])

    hier = AMGSymbolicHierarchy.from_csr(
        A, block_size=1, constrained_mask=bc, max_coarse_size=64, work_dtype="float64"
    )
    assert hier.num_levels >= 2

    trace_count_explicit = 0

    @jax.jit
    def solve_explicit(alpha, diag_shift, rhs):
        nonlocal trace_count_explicit
        trace_count_explicit += 1
        data = jnp.where(bc[rows], A.data, alpha * A.data) + jnp.where(free_diag, diag_shift, 0.0)
        A_dyn = CSRMatrix(data=data, indices=A.indices, indptr=A.indptr, shape=A.shape)
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=150),
            constrained_mask=bc,
            amg_hierarchy=hier,
        )

    trace_count_auto = 0

    @jax.jit
    def solve_auto(alpha, diag_shift, rhs):
        nonlocal trace_count_auto
        trace_count_auto += 1
        data = jnp.where(bc[rows], A.data, alpha * A.data) + jnp.where(free_diag, diag_shift, 0.0)
        A_dyn = CSRMatrix(data=data, indices=A.indices, indptr=A.indptr, shape=A.shape)
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=150),
            constrained_mask=bc,
        )

    for alpha_v, shift_v in [(1.0, 0.0), (2.5, 0.3), (0.4, 1.2), (7.0, 0.05)]:
        a_j = jnp.asarray(alpha_v, dtype=jnp.float64)
        s_j = jnp.asarray(shift_v, dtype=jnp.float64)
        x_exp, info_exp = solve_explicit(a_j, s_j, b)
        x_auto, info_auto = solve_auto(a_j, s_j, b)

        data_ref = jnp.where(bc[rows], A.data, a_j * A.data) + jnp.where(free_diag, s_j, 0.0)
        A_ref = CSRMatrix(data=data_ref, indices=A.indices, indptr=A.indptr, shape=A.shape)
        x_dir, _ = solve_direct(A_ref, b, symmetric=True, backend="scipy")

        assert bool(info_exp.converged) and info_exp.preconditioner == "amg"
        assert bool(info_auto.converged) and info_auto.preconditioner == "amg"
        np.testing.assert_allclose(np.asarray(x_exp), np.asarray(x_dir), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(np.asarray(x_auto), np.asarray(x_dir), rtol=1e-9, atol=1e-9)

    assert trace_count_explicit == 1
    assert trace_count_auto == 1


# ---------------------------------------------------------------------------
# 4. Linear AD (jax.grad and jax.jacfwd) Through @jax.jit AMG Solve
# ---------------------------------------------------------------------------


def test_jit_amg_linear_grad_and_jacfwd():
    A, b, bc, coords_x, _ = _make_2d_laplacian_csr(14, 14, scale=1.0)
    rows = A.row_indices()
    cols = A.indices
    is_diag = rows == cols
    free_entry = ~(bc[rows] | bc[cols])
    # Symmetric spatially varying edge weights: left vs right half of domain
    mid_x = 0.5 * (coords_x[np.asarray(rows)] + coords_x[np.asarray(cols)])
    w_right = jnp.asarray(mid_x, dtype=jnp.float64)
    w_left = 1.0 - w_right

    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr, A.indices, A.shape, block_size=1, constrained_mask=bc, max_coarse_size=64
    )
    assert hier.num_levels >= 2

    def build_A(theta):
        # theta = [k_left, k_right, mass_diag]
        edge_scale = theta[0] * w_left + theta[1] * w_right
        scaled_off = jnp.where(free_entry & (~is_diag), edge_scale * A.data, A.data)
        # Recompute SPD diagonal from negative sum of off-diagonals + mass_diag on free DOFs
        off_vals = jnp.where(free_entry & (~is_diag), scaled_off, 0.0)
        row_off_sum = jnp.zeros((A.shape[0],), dtype=jnp.float64).at[rows].add(-off_vals)
        # Add Dirichlet-coupled Laplacian boundary diagonal contribution
        base_free_diag = A.diagonal() + jnp.zeros((A.shape[0],), dtype=jnp.float64).at[rows].add(
            jnp.where(free_entry & (~is_diag), A.data, 0.0)
        )
        new_diag = row_off_sum + (theta[0] * (1.0 - jnp.asarray(coords_x)) + theta[1] * jnp.asarray(coords_x)) * base_free_diag + theta[2]
        data = jnp.where(is_diag & (~bc[rows]), new_diag[rows], scaled_off)
        return CSRMatrix(data=data, indices=A.indices, indptr=A.indptr, shape=A.shape)

    @jax.jit
    def solve_amg(theta):
        A_t = build_A(theta)
        x, info = solve_linear(
            A_t,
            b,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14, max_iter=200),
            constrained_mask=bc,
            amg_hierarchy=hier,
        )
        return x, info

    @jax.jit
    def solve_ref(theta):
        A_t = build_A(theta)
        x, _ = solve_direct(A_t, b, symmetric=True, backend="jax")
        return x

    theta0 = jnp.array([1.5, 2.8, 0.4], dtype=jnp.float64)
    x_amg, info_amg = solve_amg(theta0)
    x_ref = solve_ref(theta0)
    assert bool(info_amg.converged)
    assert info_amg.preconditioner == "amg"
    np.testing.assert_allclose(np.asarray(x_amg), np.asarray(x_ref), rtol=1e-10, atol=1e-10)

    # Reverse-mode AD (jax.grad)
    w_obj = jnp.sin(jnp.linspace(0.2, 2.5, A.shape[0], dtype=jnp.float64))
    grad_amg = jax.grad(lambda t: jnp.dot(w_obj, solve_amg(t)[0]))(theta0)
    grad_ref = jax.grad(lambda t: jnp.dot(w_obj, solve_ref(t)))(theta0)
    np.testing.assert_allclose(np.asarray(grad_amg), np.asarray(grad_ref), rtol=1e-8, atol=1e-8)

    # Forward-mode AD (jax.jacfwd)
    jac_amg = jax.jacfwd(lambda t: solve_amg(t)[0])(theta0)
    jac_ref = jax.jacfwd(solve_ref)(theta0)
    np.testing.assert_allclose(np.asarray(jac_amg), np.asarray(jac_ref), rtol=1e-8, atol=1e-8)

    # Central finite differences check
    eps = 1e-6
    jac_fd = np.zeros((A.shape[0], 3), dtype=np.float64)
    for k in range(3):
        ek = jnp.zeros(3, dtype=jnp.float64).at[k].set(eps)
        jac_fd[:, k] = np.asarray((solve_amg(theta0 + ek)[0] - solve_amg(theta0 - ek)[0]) / (2.0 * eps))
    np.testing.assert_allclose(np.asarray(jac_amg), jac_fd, rtol=1e-7, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. Nonlinear @jax.jit newton_solve with Per-Step AMG Rebuild & IFT AD
# ---------------------------------------------------------------------------


def test_jit_newton_amg_rebuilt_every_step_and_ift_ad():
    """Nonlinear SPD PDE: K(p) u + c * u^3 = f(p), solved with @jax.jit newton_solve
    rebuilding multi-level AMG from K_tan(u_k, p) at every Newton step inside lax.while_loop.
    """
    A_base, b_base, bc, _, _ = _make_2d_laplacian_csr(14, 14, scale=1.0)
    n = A_base.shape[0]
    rows = A_base.row_indices()
    cols = A_base.indices
    is_diag = rows == cols
    free_dof = ~bc
    free_mask_entries = ~bc[rows]

    hier = AMGSymbolicHierarchy.from_sparsity(
        A_base.indptr,
        A_base.indices,
        A_base.shape,
        block_size=1,
        constrained_mask=bc,
        max_coarse_size=64,
        work_dtype="float64",
    )
    assert hier.num_levels >= 2

    def residual_fn(u, params):
        k_lin, c_cub, f_scale = params[0], params[1], params[2]
        Au = A_base.matvec(u)
        r_free = k_lin * Au + c_cub * (u ** 3) - f_scale * b_base
        return jnp.where(bc, u, r_free)

    def build_tangent_csr(u, params):
        k_lin, c_cub = params[0], params[1]
        # Tangent Jacobian J(u) = k_lin * A_base + diag(3 * c_cub * u^2) on free DOFs, I on bc
        data = jnp.where(free_mask_entries, k_lin * A_base.data, A_base.data)
        data = data + jnp.where(is_diag & free_mask_entries, 3.0 * c_cub * (u[rows] ** 2), 0.0)
        return CSRMatrix(data=data, indices=A_base.indices, indptr=A_base.indptr, shape=A_base.shape)

    last_prec_seen: list[str] = []

    def tangent_solve_amg(u, params, rhs, *, transpose=False):
        J_csr = build_tangent_csr(u, params)
        du, lin_info = solve_linear(
            J_csr,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14, max_iter=200),
            constrained_mask=bc,
            amg_hierarchy=hier,
        )
        last_prec_seen.append(lin_info.preconditioner)
        return du, lin_info

    cfg = NonlinearSolverConfig(max_iter=20, rtol=1e-11, atol=1e-12, line_search=True)
    u0 = jnp.zeros((n,), dtype=jnp.float64)
    trace_count = 0

    @jax.jit
    def solve_u(params):
        nonlocal trace_count
        trace_count += 1
        return newton_solve(residual_fn, tangent_solve_amg, u0, params, cfg, symmetric=True)

    p0 = jnp.array([1.2, 4.5, 2.0], dtype=jnp.float64)
    u_star, nl_info = solve_u(p0)
    assert bool(nl_info.converged)
    assert int(nl_info.iterations) >= 2
    assert float(jnp.linalg.norm(residual_fn(u_star, p0))) < 1e-10
    assert len(last_prec_seen) > 0 and all(p == "amg" for p in last_prec_seen)

    # Second call with different params must NOT retrace
    p1 = jnp.array([1.8, 3.0, 1.5], dtype=jnp.float64)
    u_star_1, nl_info_1 = solve_u(p1)
    assert bool(nl_info_1.converged)
    assert float(jnp.linalg.norm(residual_fn(u_star_1, p1))) < 1e-10
    assert trace_count == 1

    # Central finite differences vs jax.jacfwd and jax.grad
    eps = 1e-6
    jac_fd = np.zeros((n, 3), dtype=np.float64)
    for k in range(3):
        ek = jnp.zeros(3, dtype=jnp.float64).at[k].set(eps)
        jac_fd[:, k] = np.asarray((solve_u(p0 + ek)[0] - solve_u(p0 - ek)[0]) / (2.0 * eps))

    jac_fwd = np.asarray(jax.jacfwd(lambda p: solve_u(p)[0])(p0))
    np.testing.assert_allclose(jac_fwd, jac_fd, rtol=1e-7, atol=1e-7)

    w_obj = jnp.where(free_dof, jnp.cos(jnp.linspace(0.1, 3.0, n, dtype=jnp.float64)), 0.0)
    grad_rev = np.asarray(jax.grad(lambda p: jnp.dot(w_obj, solve_u(p)[0]))(p0))
    grad_fd = np.asarray(w_obj) @ jac_fd
    np.testing.assert_allclose(grad_rev, grad_fd, rtol=1e-7, atol=1e-7)


# ---------------------------------------------------------------------------
# 6. Edge Cases: Dynamic Traced Mask, Single-Level, Triples Guard, Labels, Errors
# ---------------------------------------------------------------------------


def test_jit_amg_traced_constrained_mask():
    A, b, bc_base, coords_x, coords_y = _make_2d_laplacian_csr(14, 14, scale=1.0)
    # Build hierarchy WITHOUT static constrained_mask so dynamic traced mask is exercised fully
    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr, A.indices, A.shape, block_size=1, constrained_mask=None, max_coarse_size=64
    )
    assert hier.num_levels >= 2

    # Pin an additional interior square block dynamically (constraining an entire aggregate!)
    extra_bc = jnp.asarray((coords_x >= 0.4) & (coords_x <= 0.6) & (coords_y >= 0.4) & (coords_y <= 0.6))
    bc_dyn = bc_base | extra_bc

    rows = A.row_indices()
    cols = A.indices
    is_diag = rows == cols

    @jax.jit
    def solve_with_dyn_mask(mask_in, rhs_in):
        keep = ~(mask_in[rows] | mask_in[cols])
        data = jnp.where(keep, A.data, 0.0)
        data = jnp.where(is_diag & mask_in[rows], 1.0, data)
        A_m = CSRMatrix(data=data, indices=A.indices, indptr=A.indptr, shape=A.shape)
        rhs_m = jnp.where(mask_in, 0.0, rhs_in)
        x, info = solve_linear(
            A_m,
            rhs_m,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=200),
            constrained_mask=mask_in,
            amg_hierarchy=hier,
        )
        # Also test auto-built hierarchy when constrained_mask is traced!
        amg_auto = SmoothedAggregationAMG.from_csr(
            A_m, block_size=1, constrained_mask=mask_in, max_coarse_size=64
        )
        x_auto, info_auto = solve_cg(A_m.matvec, rhs_m, M=amg_auto, rtol=1e-11, atol=1e-13, max_iter=200)
        return x, info, x_auto, info_auto, A_m, rhs_m

    x_dyn, info_dyn, x_auto, info_auto, A_m, rhs_m = solve_with_dyn_mask(bc_dyn, b)
    x_ref, _ = solve_direct(A_m, rhs_m, symmetric=True, backend="scipy")

    assert bool(info_dyn.converged) and info_dyn.preconditioner == "amg"
    assert bool(info_auto.converged) and info_auto.preconditioner == "amg"
    np.testing.assert_allclose(np.asarray(x_dyn), np.asarray(x_ref), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(x_auto), np.asarray(x_ref), rtol=1e-9, atol=1e-9)


def test_jit_amg_single_level_coarse_only():
    A, b, bc, _, _ = _make_2d_laplacian_csr(6, 6, scale=1.0)
    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr, A.indices, A.shape, block_size=1, constrained_mask=bc, max_coarse_size=256
    )
    assert len(hier.levels) == 0
    assert hier.num_levels == 1

    @jax.jit
    def solve_small(a_data, rhs):
        A_dyn = CSRMatrix(data=a_data, indices=A.indices, indptr=A.indptr, shape=A.shape)
        amg = hier.build_amg(A_dyn, constrained_mask=bc)
        assert amg.num_levels == 1
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14, max_iter=20),
            preconditioner=amg,
        )

    x, info = solve_small(A.data, b)
    x_ref, _ = solve_direct(A, b, symmetric=True, backend="scipy")
    assert bool(info.converged)
    assert info.preconditioner == "amg"
    assert int(info.iterations) <= 2
    np.testing.assert_allclose(np.asarray(x), np.asarray(x_ref), rtol=1e-10, atol=1e-10)


def test_jit_amg_max_spmm_triples_guard_falls_back_to_unsmoothed():
    A, b, bc, _, _ = _make_2d_laplacian_csr(16, 16, scale=1.0)
    # Tight triples cap forces unsmoothed P = P0 fallback while preserving AMG
    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr,
        A.indices,
        A.shape,
        block_size=1,
        constrained_mask=bc,
        max_coarse_size=64,
        max_spmm_triples=500,
    )
    assert hier.num_levels >= 2
    assert any(not lvl.use_smoothed for lvl in hier.levels)
    assert hier.smooth_steps >= 2

    @jax.jit
    def solve_guarded(a_data, rhs):
        A_dyn = CSRMatrix(data=a_data, indices=A.indices, indptr=A.indptr, shape=A.shape)
        return solve_linear(
            A_dyn,
            rhs,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-10, atol=1e-12, max_iter=150),
            constrained_mask=bc,
            amg_hierarchy=hier,
        )

    x, info = solve_guarded(A.data, b)
    x_ref, _ = solve_direct(A, b, symmetric=True, backend="scipy")
    assert bool(info.converged)
    assert info.preconditioner == "amg"
    np.testing.assert_allclose(np.asarray(x), np.asarray(x_ref), rtol=1e-9, atol=1e-9)


def test_jit_amg_coarse_eigh_fallback_and_traced_indices_error():
    # Single-level indefinite coarse matrix triggers pure-JAX eigh fallback without NaN
    A_dense = np.array([[2.0, -1.0, 0.0], [-1.0, 0.2, -1.0], [0.0, -1.0, 2.0]], dtype=np.float64)
    A_csr = CSRMatrix.from_scipy(sp.csr_matrix(A_dense))
    hier = AMGSymbolicHierarchy.from_sparsity(
        A_csr.indptr, A_csr.indices, A_csr.shape, max_coarse_size=64
    )

    @jax.jit
    def build_coarse(data):
        return hier.build_amg(
            CSRMatrix(data=data, indices=A_csr.indices, indptr=A_csr.indptr, shape=A_csr.shape)
        )

    amg = build_coarse(A_csr.data)
    assert bool(jnp.all(jnp.isfinite(amg.coarse_inv)))
    np.testing.assert_allclose(np.asarray(amg.coarse_inv), np.asarray(amg.coarse_inv.T), atol=1e-14)

    # Traced indptr / indices must raise actionable ValueError (never silently downgrade)
    @jax.jit
    def bad_traced_sparsity(data, indices, indptr):
        A_tr = CSRMatrix(data=data, indices=indices, indptr=indptr, shape=A_csr.shape)
        return SmoothedAggregationAMG.from_csr(A_tr)

    with pytest.raises(ValueError, match="AMGSymbolicHierarchy"):
        bad_traced_sparsity(A_csr.data, A_csr.indices, A_csr.indptr)


def test_solve_linear_explicit_preconditioner_label_mapping():
    A, b, bc = _make_coupled_block_spd_csr(6, 6, block_size=2)
    cfg = LinearSolverConfig(method="cg", preconditioner="auto", rtol=1e-10, atol=1e-12, max_iter=500)

    cases = [
        (SmoothedAggregationAMG.from_csr(A, block_size=2, constrained_mask=bc), "amg"),
        (JacobiPreconditioner.from_csr(A, constrained_mask=bc), "jacobi"),
        (BlockJacobiPreconditioner.from_csr(A, block_size=2, constrained_mask=bc), "block_jacobi"),
        (ChebyshevPreconditioner.from_csr(A, constrained_mask=bc), "chebyshev"),
        (IdentityPreconditioner(), "none"),
        (lambda r: r, "function"),
    ]
    for prec_obj, expected_label in cases:
        _, info = solve_linear(A, b, cfg, preconditioner=prec_obj)
        assert info.preconditioner == expected_label


# ---------------------------------------------------------------------------
# 7. 0-arg @jax.jit Ambient Trace Detection (newton_solve, picard_solve, solve_linear)
# ---------------------------------------------------------------------------


def test_zero_arg_jit_newton_picard_and_amg_no_concretization_error():
    """0-arg @jax.jit capturing concrete arrays must enter traced paths cleanly."""

    # 1. 0-arg @jax.jit newton_solve
    p_concrete = jnp.asarray(2.0, dtype=jnp.float64)
    u0_concrete = jnp.array([0.5, -0.5], dtype=jnp.float64)

    def nl_residual(u, p):
        return jnp.array([p * u[0] + 0.4 * u[0] ** 3 - 1.5, 3.0 * u[1] + 0.2 * u[1] ** 3 + 0.7])

    def nl_tangent(u, p, rhs, *, transpose=False):
        J = jax.jacfwd(lambda u_: nl_residual(u_, p))(u)
        return solve_direct(J.T if transpose else J, rhs, symmetric=True)

    @jax.jit
    def zero_arg_newton():
        return newton_solve(
            nl_residual,
            nl_tangent,
            u0_concrete,
            p_concrete,
            NonlinearSolverConfig(max_iter=20, rtol=1e-12, atol=1e-13),
        )

    u_n, info_n = zero_arg_newton()
    assert bool(info_n.converged)
    assert float(jnp.linalg.norm(nl_residual(u_n, p_concrete))) < 1e-11

    # 2. 0-arg @jax.jit picard_solve
    A0 = jnp.array([[4.0, -0.8], [-0.5, 3.5]], dtype=jnp.float64)
    b_p = jnp.array([1.2, -0.9], dtype=jnp.float64)

    def A_pic(u, p):
        return p * A0 + 0.3 * jnp.diag(jnp.tanh(u))

    def pic_res(u, p):
        return A_pic(u, p) @ u - b_p

    def pic_lagged(u_k, p, rhs, *, transpose=False):
        Ak = A_pic(u_k, p)
        return solve_direct(Ak.T if transpose else Ak, rhs, symmetric=False)

    @jax.jit
    def zero_arg_picard():
        return picard_solve(
            pic_res,
            pic_lagged,
            u0_concrete,
            p_concrete,
            PicardSolverConfig(max_iter=40, rtol=1e-11, atol=1e-12, relaxation=0.9),
        )

    u_p, info_p = zero_arg_picard()
    assert bool(info_p.converged)
    assert float(jnp.linalg.norm(pic_res(u_p, p_concrete))) < 1e-10

    # 3. 0-arg @jax.jit solve_linear with explicit preconditioner="amg"
    A_lap, b_lap, bc_lap, _, _ = _make_2d_laplacian_csr(12, 12)

    @jax.jit
    def zero_arg_amg():
        return solve_linear(
            A_lap,
            b_lap,
            LinearSolverConfig(method="cg", preconditioner="amg", rtol=1e-11, atol=1e-13, max_iter=100),
            constrained_mask=bc_lap,
        )

    x_a, info_a = zero_arg_amg()
    x_a_ref, _ = solve_direct(A_lap, b_lap, symmetric=True, backend="scipy")
    assert bool(info_a.converged)
    assert info_a.preconditioner == "amg"
    np.testing.assert_allclose(np.asarray(x_a), np.asarray(x_a_ref), rtol=1e-9, atol=1e-9)


def test_amg_symbolic_hierarchy_pytree_vmap_and_empty_matrix():
    # Empty 0x0 matrix edge case (e.g. fully constrained reduced system)
    A_empty = CSRMatrix(
        data=jnp.zeros((0,), dtype=jnp.float64),
        indices=jnp.zeros((0,), dtype=jnp.int32),
        indptr=jnp.zeros((1,), dtype=jnp.int32),
        shape=(0, 0),
    )
    h_empty = AMGSymbolicHierarchy.from_csr(A_empty)
    assert h_empty.num_levels == 1
    amg_empty = jax.jit(lambda h, mat: h.build_amg(mat))(h_empty, A_empty)
    assert amg_empty.apply(jnp.zeros((0,), dtype=jnp.float64)).shape == (0,)

    # Explicit PyTree argument + jax.vmap across batch of scaled operators
    A, b, bc, _, _ = _make_2d_laplacian_csr(12, 12, scale=1.0)
    hier = AMGSymbolicHierarchy.from_sparsity(
        A.indptr, A.indices, A.shape, block_size=1, constrained_mask=bc, max_coarse_size=64
    )
    rows = A.row_indices()
    scales = jnp.array([0.5, 1.5, 4.0], dtype=jnp.float64)

    @jax.jit
    def batched_solve(h, s_batch):
        def single(s):
            data = jnp.where(bc[rows], A.data, s * A.data)
            A_s = CSRMatrix(data=data, indices=A.indices, indptr=A.indptr, shape=A.shape)
            amg_s = h.build_amg(A_s, constrained_mask=bc)
            x, info = solve_cg(A_s.matvec, b, M=amg_s, rtol=1e-11, atol=1e-13, max_iter=150)
            return x, info

        return jax.vmap(single)(s_batch)

    xs, infos = batched_solve(hier, scales)
    x1_ref, _ = solve_direct(A, b, symmetric=True, backend="scipy")
    assert bool(jnp.all(infos.converged))
    assert infos.preconditioner == "amg"
    for idx, s in enumerate([0.5, 1.5, 4.0]):
        np.testing.assert_allclose(np.asarray(xs[idx]), np.asarray(x1_ref) / s, rtol=1e-9, atol=1e-9)

