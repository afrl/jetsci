"""Unit and physics-inspired tests for jetsci.jax_newton_raph.lbfgs_solve (Preconditioned L-BFGS)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jetsci.jax_linear import (
    BlockJacobiPreconditioner,
    JacobiPreconditioner,
    LinearSolverConfig,
    solve_direct,
)
from jetsci.jax_newton_raph import (
    FIRESolverConfig,
    LBFGSSolverConfig,
    NonlinearSolveInfo,
    fire_solve,
    lbfgs_solve,
)


def _make_nonlinear_spring_chain(n: int = 16):
    f_ext = jnp.sin(jnp.linspace(0.4, 2.8, n, dtype=jnp.float64)) * 2.5

    def energy_fn(u: jax.Array, params: jax.Array) -> jax.Array:
        k_lin, k_nl, k_wall = params[0], params[1], params[2]
        u_pad = jnp.concatenate([jnp.zeros((1,), dtype=u.dtype), u, jnp.zeros((1,), dtype=u.dtype)])
        du = jnp.diff(u_pad)
        e_int = jnp.sum(0.5 * k_lin * du * du + 0.25 * k_nl * (du**4))
        pen = jnp.maximum(u - 0.35, 0.0)
        e_wall = jnp.sum((k_wall / 3.0) * (pen**3))
        return e_int + e_wall - jnp.dot(f_ext, u)

    residual_fn = jax.grad(energy_fn, argnums=0)
    return energy_fn, residual_fn


def test_lbfgs_primal_eager_jit_and_auto_grad():
    energy_fn, residual_fn = _make_nonlinear_spring_chain(16)
    params = jnp.array([10.0, 25.0, 400.0], dtype=jnp.float64)
    u0 = jnp.zeros((16,), dtype=jnp.float64)

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        return JacobiPreconditioner.from_diagonal(jnp.maximum(jnp.diag(H), 1e-6))

    cfg = LBFGSSolverConfig(
        max_iter=200,
        rtol=1e-12,
        atol=1e-13,
        history_size=12,
        preconditioner_refresh_every=10,
    )

    # Automatic residual via jax.grad(energy_fn)
    u_eager, info_eager = lbfgs_solve(energy_fn, u0, params, cfg, preconditioner_fn=prec_fn)
    assert isinstance(info_eager, NonlinearSolveInfo)
    assert bool(info_eager.converged)
    assert int(info_eager.total_linear_iterations) == 0
    assert int(info_eager.iterations) < 60
    assert float(jnp.linalg.norm(residual_fn(u_eager, params))) < 1e-11
    assert float(jnp.max(u_eager)) > 0.35

    # Explicit residual_fn under @jax.jit
    @jax.jit
    def solve_jitted(p):
        return lbfgs_solve(
            energy_fn, u0, p, cfg, residual_fn=residual_fn, preconditioner_fn=prec_fn
        )

    u_jit, info_jit = solve_jitted(params)
    assert bool(info_jit.converged)
    assert float(jnp.linalg.norm(residual_fn(u_jit, params))) < 1e-11
    np.testing.assert_allclose(np.asarray(u_jit), np.asarray(u_eager), rtol=1e-11, atol=1e-12)


def test_lbfgs_mixed_unit_6dof_beam_with_contact_block_jacobi():
    """6-DOF beam + stiff unilateral contact spanning 4+ orders of magnitude in stiffness.
    Preconditioned L-BFGS with BlockJacobiPreconditioner converges superlinearly in < 60 iters.
    """
    n_nodes = 10
    n_dofs = 6 * n_nodes

    base_node = jnp.array(
        [
            [2.0e5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.5e4, 0.0, 0.0, 0.0, 6.0e2],
            [0.0, 0.0, 1.5e4, 0.0, -6.0e2, 0.0],
            [0.0, 0.0, 0.0, 4.0e1, 0.0, 0.0],
            [0.0, 0.0, -6.0e2, 0.0, 8.0e1, 0.0],
            [0.0, 6.0e2, 0.0, 0.0, 0.0, 8.0e1],
        ],
        dtype=jnp.float64,
    )
    K_beam = jnp.zeros((n_dofs, n_dofs), dtype=jnp.float64)
    for i in range(n_nodes):
        s = 6 * i
        K_beam = K_beam.at[s : s + 6, s : s + 6].add(2.0 * base_node)
        if i + 1 < n_nodes:
            s2 = 6 * (i + 1)
            coup = -0.35 * base_node
            K_beam = K_beam.at[s : s + 6, s2 : s2 + 6].add(coup)
            K_beam = K_beam.at[s2 : s2 + 6, s : s + 6].add(coup.T)

    f_ext = jnp.zeros((n_nodes, 6), dtype=jnp.float64)
    f_ext = f_ext.at[:, 1].set(350.0)
    f_ext = f_ext.at[:, 2].set(-220.0)
    f_ext = f_ext.at[:, 4].set(1.5)
    f_ext = f_ext.at[:, 5].set(-1.2)
    f_ext_flat = f_ext.ravel()

    k_contact = 1.0e6
    y_wall = 0.015

    def energy_fn(u: jax.Array, _p: Any) -> jax.Array:
        u_2d = u.reshape(n_nodes, 6)
        e_el = 0.5 * jnp.dot(u, K_beam @ u)
        pen = jnp.maximum(u_2d[:, 1] - y_wall, 0.0)
        e_c = jnp.sum((k_contact / 3.0) * (pen**3) / 0.01)
        return e_el + e_c - jnp.dot(f_ext_flat, u)

    residual_fn = jax.grad(energy_fn, argnums=0)
    hess_fn = jax.jacfwd(residual_fn, argnums=0)

    def block_prec_fn(u: jax.Array, p: Any) -> BlockJacobiPreconditioner:
        H = hess_fn(u, p)
        blocks = jnp.stack([H[6 * i : 6 * (i + 1), 6 * i : 6 * (i + 1)] for i in range(n_nodes)], axis=0)
        return BlockJacobiPreconditioner.from_blocks(blocks)

    u0 = jnp.zeros((n_dofs,), dtype=jnp.float64)
    cfg = LBFGSSolverConfig(
        max_iter=120,
        rtol=1e-12,
        atol=1e-12,
        history_size=15,
        preconditioner_refresh_every=10,
    )

    u_sol, info = jax.jit(
        lambda x0: lbfgs_solve(energy_fn, x0, None, cfg, residual_fn=residual_fn, preconditioner_fn=block_prec_fn)
    )(u0)
    assert bool(info.converged), f"6-DOF beam+contact L-BFGS did not converge: {info}"
    assert int(info.iterations) < 60
    assert float(info.relative_residual) <= 1e-12
    assert float(jnp.linalg.norm(residual_fn(u_sol, None))) < 1e-8


def test_lbfgs_nan_log_barrier_guard_and_max_step():
    """Verify Armijo NaN barrier guard (det(F) <= 0 / log barrier) and max_step capping."""
    def barrier_energy(u: jax.Array, _p: Any) -> jax.Array:
        safe_gap = jnp.where(u < 1.0, 1.0 - u, jnp.nan)
        return jnp.sum(25.0 * u * u - jnp.log(safe_gap) - 45.0 * u)

    cfg = LBFGSSolverConfig(
        max_iter=100,
        rtol=1e-12,
        atol=1e-12,
        history_size=10,
        max_step=0.25,
    )
    u0 = jnp.array([0.0, 0.1, -0.2], dtype=jnp.float64)
    u_sol, info = jax.jit(lambda x0: lbfgs_solve(barrier_energy, x0, None, cfg))(u0)
    assert bool(info.converged)
    assert bool(jnp.all(jnp.isfinite(u_sol)))
    assert bool(jnp.all(u_sol < 1.0))
    g_sol = jax.grad(barrier_energy, argnums=0)(u_sol, None)
    assert float(jnp.linalg.norm(g_sol)) < 1e-10


def test_lbfgs_vmap_batched_ensemble():
    energy_fn, residual_fn = _make_nonlinear_spring_chain(10)
    batch_size = 10
    k_lin_batch = jnp.linspace(6.0, 20.0, batch_size, dtype=jnp.float64)
    params_batch = jnp.stack(
        [k_lin_batch, jnp.full(batch_size, 15.0), jnp.full(batch_size, 300.0)],
        axis=1,
    )
    u0_batch = jnp.zeros((batch_size, 10), dtype=jnp.float64)

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        return JacobiPreconditioner.from_diagonal(jnp.maximum(jnp.diag(H), 1e-6))

    cfg = LBFGSSolverConfig(max_iter=120, rtol=1e-11, atol=1e-12, history_size=10)

    @jax.jit
    def solve_batch(u0s, ps):
        return jax.vmap(
            lambda x0, p: lbfgs_solve(energy_fn, x0, p, cfg, preconditioner_fn=prec_fn)
        )(u0s, ps)

    u_stars, infos = solve_batch(u0_batch, params_batch)
    assert u_stars.shape == (batch_size, 10)
    assert bool(jnp.all(infos.converged))
    res_norms = jax.vmap(lambda u, p: jnp.linalg.norm(residual_fn(u, p)))(u_stars, params_batch)
    assert float(jnp.max(res_norms)) < 1e-10


def test_lbfgs_exact_ift_and_hybrid_fire_lbfgs():
    """Verify exact IFT sensitivities under jax.jacfwd & jax.grad (CG, GMRES, adjoint_solve_fn)
    and hybrid fire_solve -> lbfgs_solve globalization.
    """
    energy_fn, residual_fn = _make_nonlinear_spring_chain(10)
    params = jnp.array([12.0, 20.0, 350.0], dtype=jnp.float64)
    u0 = jnp.zeros((10,), dtype=jnp.float64)
    w_obj = jnp.cos(jnp.linspace(0.2, 2.2, 10, dtype=jnp.float64))

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        return JacobiPreconditioner.from_diagonal(jnp.maximum(jnp.diag(H), 1e-6))

    cfg_cg = LBFGSSolverConfig(
        max_iter=150,
        rtol=1e-12,
        atol=1e-13,
        history_size=12,
        linear=LinearSolverConfig(method="cg", rtol=1e-12, atol=1e-14, max_iter=200),
    )
    cfg_gmres = LBFGSSolverConfig(
        max_iter=150,
        rtol=1e-12,
        atol=1e-13,
        history_size=12,
        linear=LinearSolverConfig(method="gmres", rtol=1e-12, atol=1e-14, max_iter=200),
    )

    @jax.jit
    def solve_cg(p):
        u_s, _ = lbfgs_solve(energy_fn, u0, p, cfg_cg, preconditioner_fn=prec_fn, symmetric=True)
        return u_s

    @jax.jit
    def solve_gmres(p):
        u_s, _ = lbfgs_solve(energy_fn, u0, p, cfg_gmres, preconditioner_fn=prec_fn, symmetric=True)
        return u_s

    u_star = solve_cg(params)
    assert float(jnp.linalg.norm(residual_fn(u_star, params))) < 1e-11

    eps = 1e-6
    jac_fd = np.zeros((10, 3), dtype=np.float64)
    for j in range(3):
        e_j = jnp.zeros(3, dtype=jnp.float64).at[j].set(eps)
        jac_fd[:, j] = np.asarray((solve_cg(params + e_j) - solve_cg(params - e_j)) / (2.0 * eps))
    grad_fd = np.asarray(u_star - w_obj) @ jac_fd

    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_cg)(params)), jac_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_gmres)(params)), jac_fd, rtol=1e-7, atol=1e-8)

    grad_cg = np.asarray(jax.grad(lambda p: 0.5 * jnp.sum((solve_cg(p) - w_obj) ** 2))(params))
    grad_gmres = np.asarray(jax.grad(lambda p: 0.5 * jnp.sum((solve_gmres(p) - w_obj) ** 2))(params))
    np.testing.assert_allclose(grad_cg, grad_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(grad_gmres, grad_fd, rtol=1e-7, atol=1e-8)

    # Explicit adjoint_solve_fn
    def direct_adj(u_s, p, rhs, *, transpose: bool = False):
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u_s)
        return solve_direct(H.T if transpose else H, rhs, symmetric=True)

    @jax.jit
    def loss_direct_adj(p):
        u_s, _ = lbfgs_solve(
            energy_fn, u0, p, cfg_cg, preconditioner_fn=prec_fn, adjoint_solve_fn=direct_adj
        )
        return 0.5 * jnp.sum((u_s - w_obj) ** 2)

    np.testing.assert_allclose(np.asarray(jax.grad(loss_direct_adj)(params)), grad_fd, rtol=1e-7, atol=1e-8)

    # Hybrid globalization: loose FIRE warm-start -> L-BFGS tight polish
    cfg_warm = FIRESolverConfig(max_iter=150, rtol=1e-2, atol=1e-3, dt_init=0.25, dt_max=1.5)

    @jax.jit
    def solve_hybrid(p):
        u_w, _ = fire_solve(residual_fn, u0, p, cfg_warm, preconditioner_fn=prec_fn)
        u_p, info_p = lbfgs_solve(energy_fn, u_w, p, cfg_cg, preconditioner_fn=prec_fn)
        return u_p, info_p

    u_hyb, info_hyb = solve_hybrid(params)
    assert bool(info_hyb.converged)
    grad_hyb = np.asarray(
        jax.grad(lambda p: 0.5 * jnp.sum((solve_hybrid(p)[0] - w_obj) ** 2))(params)
    )
    np.testing.assert_allclose(grad_hyb, grad_fd, rtol=1e-7, atol=1e-8)


def test_lbfgs_validation_and_error_handling():
    with pytest.raises(ValueError, match="max_iter"):
        LBFGSSolverConfig(max_iter=0)
    with pytest.raises(ValueError, match="history_size"):
        LBFGSSolverConfig(history_size=0)
    with pytest.raises(ValueError, match="line_search_c1"):
        LBFGSSolverConfig(line_search_c1=1.0)
    with pytest.raises(ValueError, match="line_search_max_steps"):
        LBFGSSolverConfig(line_search_max_steps=0)
    with pytest.raises(ValueError, match="line_search_shrink"):
        LBFGSSolverConfig(line_search_shrink=1.5)
    with pytest.raises(ValueError, match="curvature_tol"):
        LBFGSSolverConfig(curvature_tol=-1e-6)
    with pytest.raises(ValueError, match="max_step"):
        LBFGSSolverConfig(max_step=0.0)
    with pytest.raises(ValueError, match="preconditioner_refresh_every"):
        LBFGSSolverConfig(preconditioner_refresh_every=-1)

    e_quad = lambda u, _p: jnp.sum((u - 0.5) ** 2)
    u0 = jnp.zeros((4,), dtype=jnp.float64)

    with pytest.raises(ValueError, match="not both"):
        lbfgs_solve(
            e_quad,
            u0,
            preconditioner=jnp.ones(4),
            preconditioner_fn=lambda u, p: jnp.ones_like(u),
        )

    with pytest.raises(ValueError, match="1D vector"):
        lbfgs_solve(e_quad, jnp.zeros((2, 2), dtype=jnp.float64))

    # Non-PyTree closure preconditioner_fn: works eagerly, raises actionable TypeError under jit
    closure_prec_fn = lambda u, p: (lambda r: 0.5 * r)
    cfg_ref = LBFGSSolverConfig(max_iter=50, rtol=1e-10, atol=1e-11, preconditioner_refresh_every=2)
    u_eag, info_eag = lbfgs_solve(e_quad, u0, None, cfg_ref, preconditioner_fn=closure_prec_fn)
    assert bool(info_eag.converged)
    np.testing.assert_allclose(np.asarray(u_eag), 0.5, rtol=1e-9)

    with pytest.raises(TypeError, match="JAX PyTree"):
        jax.jit(lambda x0: lbfgs_solve(e_quad, x0, None, cfg_ref, preconditioner_fn=closure_prec_fn))(u0)

    # Indefinite (negative) preconditioner fails cleanly
    _, info_bad = lbfgs_solve(
        e_quad,
        u0,
        None,
        LBFGSSolverConfig(max_iter=20),
        preconditioner=-jnp.ones((4,), dtype=jnp.float64),
    )
    assert not bool(info_bad.converged)
