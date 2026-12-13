"""Unit and physics-inspired tests for jetsci.jax_newton_raph.fire_solve (Preconditioned FIRE 2.0)."""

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
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    fire_solve,
    newton_solve,
)


def _make_nonlinear_spring_chain(n: int = 16):
    """Conservative 1D nonlinear spring chain with cubic hardening + smooth unilateral contact wall."""
    # Energy: sum_i (0.5*k_lin*(u_{i+1}-u_i)^2 + 0.25*k_nl*(u_{i+1}-u_i)^4) + contact wall at u_i <= u_wall
    f_ext = jnp.sin(jnp.linspace(0.4, 2.8, n, dtype=jnp.float64)) * 2.5

    def energy_fn(u: jax.Array, params: jax.Array) -> jax.Array:
        k_lin, k_nl, k_wall = params[0], params[1], params[2]
        # Pin both ends via boundary springs
        u_pad = jnp.concatenate([jnp.zeros((1,), dtype=u.dtype), u, jnp.zeros((1,), dtype=u.dtype)])
        du = jnp.diff(u_pad)
        e_int = jnp.sum(0.5 * k_lin * du * du + 0.25 * k_nl * (du**4))
        # Smooth cubic unilateral contact barrier at u_wall = 0.35
        pen = jnp.maximum(u - 0.35, 0.0)
        e_wall = jnp.sum((k_wall / 3.0) * (pen**3))
        return e_int + e_wall - jnp.dot(f_ext, u)

    residual_fn = jax.grad(energy_fn, argnums=0)
    return energy_fn, residual_fn


def test_fire_primal_eager_and_jitted_preconditioned():
    _, residual_fn = _make_nonlinear_spring_chain(16)
    params = jnp.array([10.0, 25.0, 400.0], dtype=jnp.float64)
    u0 = jnp.zeros((16,), dtype=jnp.float64)

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        diag = jnp.maximum(jnp.diag(H), 1e-6)
        return JacobiPreconditioner.from_diagonal(diag)

    cfg = FIRESolverConfig(
        max_iter=1500,
        rtol=1e-11,
        atol=1e-12,
        dt_init=0.25,
        dt_max=1.5,
        preconditioner_refresh_every=25,
    )

    u_eager, info_eager = fire_solve(residual_fn, u0, params, cfg, preconditioner_fn=prec_fn)
    assert isinstance(info_eager, NonlinearSolveInfo)
    assert bool(info_eager.converged)
    assert int(info_eager.total_linear_iterations) == 0
    assert float(jnp.linalg.norm(residual_fn(u_eager, params))) < 1e-10
    # Verify contact wall was actively engaged (u approaches 0.35 smoothly)
    assert float(jnp.max(u_eager)) > 0.35

    @jax.jit
    def solve_jitted(p):
        return fire_solve(residual_fn, u0, p, cfg, preconditioner_fn=prec_fn)

    u_jit, info_jit = solve_jitted(params)
    assert bool(info_jit.converged)
    assert float(jnp.linalg.norm(residual_fn(u_jit, params))) < 1e-10
    np.testing.assert_allclose(np.asarray(u_jit), np.asarray(u_eager), rtol=1e-11, atol=1e-12)


def test_fire_mixed_unit_6dof_beam_with_contact_block_jacobi():
    """6-DOF beam-like system mixing translations (u ~ 1e5 stiffness) & rotations (theta ~ 1e1 stiffness)
    plus stiff unilateral contact. BlockJacobiPreconditioner makes FIRE unit-invariant and fast.
    """
    n_nodes = 8
    n_dofs = 6 * n_nodes

    # Construct an SPD 6x6 per-node coupled block + neighbor beam coupling representing
    # axial/bending/torsion multi-scale stiffnesses spanning 4 orders of magnitude.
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
    # Build block-tridiagonal SPD stiffness K_beam
    K_beam = jnp.zeros((n_dofs, n_dofs), dtype=jnp.float64)
    for i in range(n_nodes):
        s = 6 * i
        K_beam = K_beam.at[s : s + 6, s : s + 6].add(2.0 * base_node)
        if i + 1 < n_nodes:
            s2 = 6 * (i + 1)
            coup = -0.35 * base_node
            K_beam = K_beam.at[s : s + 6, s2 : s2 + 6].add(coup)
            K_beam = K_beam.at[s2 : s2 + 6, s : s + 6].add(coup.T)

    # External forces (N) on translations and moments (N*m) on rotations
    f_ext = jnp.zeros((n_nodes, 6), dtype=jnp.float64)
    f_ext = f_ext.at[:, 1].set(350.0)   # transverse force
    f_ext = f_ext.at[:, 2].set(-220.0)
    f_ext = f_ext.at[:, 4].set(1.5)     # bending moment
    f_ext = f_ext.at[:, 5].set(-1.2)
    f_ext_flat = f_ext.ravel()

    k_contact = 1.0e6
    y_wall = 0.015

    def energy_fn(u: jax.Array, _p: Any) -> jax.Array:
        u_2d = u.reshape(n_nodes, 6)
        e_el = 0.5 * jnp.dot(u, K_beam @ u)
        # Smooth piecewise-quadratic unilateral contact on y-displacement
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
    cfg = FIRESolverConfig(
        max_iter=800,
        rtol=1e-12,
        atol=1e-12,
        dt_init=0.25,
        dt_max=1.2,
        preconditioner_refresh_every=20,
    )

    u_sol, info = jax.jit(lambda x0: fire_solve(residual_fn, x0, None, cfg, preconditioner_fn=block_prec_fn))(u0)
    assert bool(info.converged), f"6-DOF beam+contact FIRE did not converge: {info}"
    assert int(info.iterations) < 400
    assert float(info.relative_residual) <= 1e-12
    assert float(jnp.linalg.norm(residual_fn(u_sol, None))) < 1e-8


def test_fire_slack_to_taut_3d_truss_singular_initial_jacobian():
    """3D crossed slack cable net with ZERO pre-strain -> initial tangent K(u0) has zero
    transverse stiffness (singular!), yet Preconditioned FIRE 2.0 smoothly pulls it taut.
    """
    # Center node at (0, 0, 0) connected to 4 fixed anchors at (+-1, 0, 0) and (0, +-1, 0).
    # At u0 = [0, 0, 0], d^2(E_truss)/du_z^2 == 0 identically (singular Jacobian!).
    anchors = jnp.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=jnp.float64,
    )
    EA = 1.0e4
    L0 = 1.0
    load = jnp.array([0.0, 0.0, -50.0], dtype=jnp.float64)

    def energy_fn(u: jax.Array, _p: Any) -> jax.Array:
        dx = anchors - u[None, :]
        L_sq = jnp.sum(dx * dx, axis=-1)
        eps_gl = 0.5 * (L_sq - L0 * L0) / (L0 * L0)
        return jnp.sum(0.5 * EA * L0 * eps_gl * eps_gl) - jnp.dot(load, u)

    residual_fn = jax.grad(energy_fn, argnums=0)
    u0 = jnp.zeros((3,), dtype=jnp.float64)

    # Confirm initial Jacobian is truly singular along z!
    H0 = jax.jacfwd(lambda x: residual_fn(x, None))(u0)
    assert abs(float(H0[2, 2])) < 1e-14

    def safe_diag_prec(u: jax.Array, p: Any) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        # Positive floor handles zero transverse stiffness when slack
        diag = jnp.maximum(jnp.diag(H), 100.0)
        return JacobiPreconditioner.from_diagonal(diag)

    cfg = FIRESolverConfig(
        max_iter=1000,
        rtol=1e-12,
        atol=1e-12,
        dt_init=0.2,
        dt_max=1.2,
        preconditioner_refresh_every=10,
    )
    u_star, info = fire_solve(residual_fn, u0, None, cfg, preconditioner_fn=safe_diag_prec)
    assert bool(info.converged)
    assert float(u_star[2]) < -0.1
    assert abs(float(u_star[0])) < 1e-10 and abs(float(u_star[1])) < 1e-10
    assert float(info.relative_residual) <= 1e-12
    assert float(jnp.linalg.norm(residual_fn(u_star, None))) < 1e-9


def test_fire_nan_barrier_guard_oversized_dt_and_max_step():
    """Verify IEEE-754 NaN rejection (log barrier like det(F) <= 0), oversized dt_init recovery,
    and max_step capping on deeply overlapping penalty forces.
    """
    # 1. Log-barrier energy (undefined / NaN for u >= 1.0) with intentionally oversized dt_init.
    def barrier_residual(u: jax.Array, _p: Any) -> jax.Array:
        # Exact derivative of 0.5 * k * u^2 - log(1 - u) - f * u
        return 50.0 * u + 1.0 / jnp.where(u < 1.0, 1.0 - u, jnp.nan) - 45.0

    cfg_oversized = FIRESolverConfig(
        max_iter=1200,
        rtol=1e-10,
        atol=1e-11,
        dt_init=2.0,  # ~14x above explicit CFL limit (2 / sqrt(50) ~ 0.28) -> triggers NaN & stepback!
        dt_max=4.0,
        dt_min=1e-6,
        stepback=True,
    )
    u0 = jnp.array([0.0, 0.1, -0.2], dtype=jnp.float64)
    u_sol, info = fire_solve(barrier_residual, u0, None, cfg_oversized)
    assert bool(info.converged)
    assert bool(jnp.all(jnp.isfinite(u_sol)))
    assert bool(jnp.all(u_sol < 1.0))
    assert float(jnp.linalg.norm(barrier_residual(u_sol, None))) < 1e-9

    # 2. Deep overlap with huge initial repulsive force controlled by max_step.
    def overlap_residual(u: jax.Array, _p: Any) -> jax.Array:
        # Target equilibrium at u = 1.0; huge cubic stiffness near u = 0
        diff = u - 1.0
        return 1.0e5 * (diff + 10.0 * diff**3)

    cfg_capped = FIRESolverConfig(
        max_iter=1500,
        rtol=1e-9,
        atol=1e-9,
        dt_init=0.05,
        dt_max=0.2,
        dt_min=1e-7,
        max_step=0.1,
    )
    u_ov, info_ov = fire_solve(
        overlap_residual,
        jnp.array([0.0, -0.5], dtype=jnp.float64),
        None,
        cfg_capped,
        preconditioner=jnp.array([1e-5, 1e-5], dtype=jnp.float64),
    )
    assert bool(info_ov.converged)
    np.testing.assert_allclose(np.asarray(u_ov), np.array([1.0, 1.0]), rtol=1e-7, atol=1e-8)


def test_fire_vmap_batched_ensemble():
    """Verify fire_solve composes cleanly with jax.vmap + jax.jit across an ensemble of problems."""
    _, residual_fn = _make_nonlinear_spring_chain(10)
    batch_size = 12
    k_lin_batch = jnp.linspace(6.0, 20.0, batch_size, dtype=jnp.float64)
    params_batch = jnp.stack(
        [k_lin_batch, jnp.full(batch_size, 15.0), jnp.full(batch_size, 300.0)],
        axis=1,
    )
    u0_batch = jnp.zeros((batch_size, 10), dtype=jnp.float64)

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        return JacobiPreconditioner.from_diagonal(jnp.maximum(jnp.diag(H), 1e-6))

    cfg = FIRESolverConfig(
        max_iter=1500,
        rtol=1e-10,
        atol=1e-11,
        dt_init=0.25,
        dt_max=1.5,
        preconditioner_refresh_every=25,
    )

    @jax.jit
    def solve_batch(u0s, ps):
        return jax.vmap(
            lambda x0, p: fire_solve(residual_fn, x0, p, cfg, preconditioner_fn=prec_fn)
        )(u0s, ps)

    u_stars, infos = solve_batch(u0_batch, params_batch)
    assert u_stars.shape == (batch_size, 10)
    assert bool(jnp.all(infos.converged))
    res_norms = jax.vmap(lambda u, p: jnp.linalg.norm(residual_fn(u, p)))(u_stars, params_batch)
    assert float(jnp.max(res_norms)) < 1e-9


def test_fire_exact_ift_jacfwd_grad_and_hybrid_fire_newton():
    """Verify exact IFT sensitivities under jax.jacfwd & jax.grad (CG, GMRES, adjoint_solve_fn,
    and hybrid fire_solve -> newton_solve globalization).
    """
    _, residual_fn = _make_nonlinear_spring_chain(10)
    params = jnp.array([12.0, 20.0, 350.0], dtype=jnp.float64)
    u0 = jnp.zeros((10,), dtype=jnp.float64)
    w_obj = jnp.cos(jnp.linspace(0.2, 2.2, 10, dtype=jnp.float64))

    def prec_fn(u: jax.Array, p: jax.Array) -> JacobiPreconditioner:
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u)
        return JacobiPreconditioner.from_diagonal(jnp.maximum(jnp.diag(H), 1e-6))

    cfg_gmres = FIRESolverConfig(
        max_iter=2000,
        rtol=1e-12,
        atol=1e-13,
        dt_init=0.25,
        dt_max=1.5,
        preconditioner_refresh_every=25,
        linear=LinearSolverConfig(method="gmres", rtol=1e-12, atol=1e-14, max_iter=200),
    )
    cfg_cg = FIRESolverConfig(
        max_iter=2000,
        rtol=1e-12,
        atol=1e-13,
        dt_init=0.25,
        dt_max=1.5,
        preconditioner_refresh_every=25,
        linear=LinearSolverConfig(method="cg", rtol=1e-12, atol=1e-14, max_iter=200),
    )

    @jax.jit
    def solve_u_gmres(p):
        u_s, _ = fire_solve(residual_fn, u0, p, cfg_gmres, preconditioner_fn=prec_fn, symmetric=True)
        return u_s

    @jax.jit
    def solve_u_cg(p):
        u_s, _ = fire_solve(residual_fn, u0, p, cfg_cg, preconditioner_fn=prec_fn, symmetric=True)
        return u_s

    u_star = solve_u_gmres(params)
    assert float(jnp.linalg.norm(residual_fn(u_star, params))) < 1e-11

    # Central finite-difference Jacobian reference
    eps = 1e-6
    jac_fd = np.zeros((10, 3), dtype=np.float64)
    for j in range(3):
        e_j = jnp.zeros(3, dtype=jnp.float64).at[j].set(eps)
        jac_fd[:, j] = np.asarray((solve_u_gmres(params + e_j) - solve_u_gmres(params - e_j)) / (2.0 * eps))
    grad_fd = np.asarray(u_star - w_obj) @ jac_fd

    # 1. Forward-mode AD (jacfwd) and reverse-mode AD (grad) with default matrix-free GMRES & CG
    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_u_gmres)(params)), jac_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_u_cg)(params)), jac_fd, rtol=1e-7, atol=1e-8)

    grad_gmres = np.asarray(jax.grad(lambda p: 0.5 * jnp.sum((solve_u_gmres(p) - w_obj) ** 2))(params))
    grad_cg = np.asarray(jax.grad(lambda p: 0.5 * jnp.sum((solve_u_cg(p) - w_obj) ** 2))(params))
    np.testing.assert_allclose(grad_gmres, grad_fd, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(grad_cg, grad_fd, rtol=1e-7, atol=1e-8)

    # 2. Explicit adjoint_solve_fn
    def direct_adj(u_s, p, rhs, *, transpose: bool = False):
        H = jax.jacfwd(lambda x: residual_fn(x, p))(u_s)
        return solve_direct(H.T if transpose else H, rhs, symmetric=True)

    @jax.jit
    def loss_direct_adj(p):
        u_s, _ = fire_solve(
            residual_fn, u0, p, cfg_gmres, preconditioner_fn=prec_fn, adjoint_solve_fn=direct_adj
        )
        return 0.5 * jnp.sum((u_s - w_obj) ** 2)

    np.testing.assert_allclose(np.asarray(jax.grad(loss_direct_adj)(params)), grad_fd, rtol=1e-7, atol=1e-8)

    # 3. Hybrid globalization: loose FIRE warm-start (rtol=1e-2) -> Newton polish (rtol=1e-12)
    cfg_warm = FIRESolverConfig(max_iter=200, rtol=1e-2, atol=1e-3, dt_init=0.25, dt_max=1.5)
    cfg_nr = NonlinearSolverConfig(max_iter=15, rtol=1e-12, atol=1e-13)

    @jax.jit
    def solve_hybrid(p):
        u_warm, _ = fire_solve(residual_fn, u0, p, cfg_warm, preconditioner_fn=prec_fn)
        u_pol, info_nr = newton_solve(residual_fn, direct_adj, u_warm, p, cfg_nr, symmetric=True)
        return u_pol, info_nr

    u_hyb, info_hyb = solve_hybrid(params)
    assert bool(info_hyb.converged)
    assert int(info_hyb.iterations) <= 6
    grad_hyb = np.asarray(
        jax.grad(lambda p: 0.5 * jnp.sum((solve_hybrid(p)[0] - w_obj) ** 2))(params)
    )
    np.testing.assert_allclose(grad_hyb, grad_fd, rtol=1e-7, atol=1e-8)


def test_fire_ift_nonsymmetric_jacobian():
    """Verify exact IFT sensitivities with symmetric=False (exercises GMRES transpose VJP)."""
    # Weakly non-symmetric residual (e.g., follower-load coupling) where FIRE converges cleanly
    A_asym = jnp.array(
        [
            [4.0, 0.8, 0.0, 0.0],
            [-0.4, 5.0, 0.6, 0.0],
            [0.0, -0.3, 4.5, 0.7],
            [0.0, 0.0, -0.5, 3.5],
        ],
        dtype=jnp.float64,
    )
    rhs0 = jnp.array([1.2, -0.8, 0.9, -1.1], dtype=jnp.float64)

    def res_nonsym(u: jax.Array, p: jax.Array) -> jax.Array:
        return (p[0] * A_asym) @ u + p[1] * (u**3) - rhs0

    u0 = jnp.zeros((4,), dtype=jnp.float64)
    params = jnp.array([1.2, 0.8], dtype=jnp.float64)
    w = jnp.array([0.4, -0.7, 1.1, 0.3], dtype=jnp.float64)
    cfg = FIRESolverConfig(
        max_iter=1500,
        rtol=1e-12,
        atol=1e-13,
        dt_init=0.15,
        dt_max=0.6,
        linear=LinearSolverConfig(method="gmres", rtol=1e-12, atol=1e-14, max_iter=50),
    )

    @jax.jit
    def solve_ns(p):
        u_s, _ = fire_solve(res_nonsym, u0, p, cfg, symmetric=False)
        return u_s

    u_star = solve_ns(params)
    assert float(jnp.linalg.norm(res_nonsym(u_star, params))) < 1e-11

    eps = 1e-6
    jac_fd = np.zeros((4, 2), dtype=np.float64)
    for j in range(2):
        e_j = jnp.zeros(2, dtype=jnp.float64).at[j].set(eps)
        jac_fd[:, j] = np.asarray((solve_ns(params + e_j) - solve_ns(params - e_j)) / (2.0 * eps))
    grad_fd = np.asarray(w) @ jac_fd

    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_ns)(params)), jac_fd, rtol=1e-7, atol=1e-8)
    grad_ad = np.asarray(jax.grad(lambda p: jnp.dot(w, solve_ns(p)))(params))
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-8)


def test_fire_validation_and_error_handling():
    # Config validation
    with pytest.raises(ValueError, match="max_iter"):
        FIRESolverConfig(max_iter=0)
    with pytest.raises(ValueError, match="dt_init"):
        FIRESolverConfig(dt_init=0.0)
    with pytest.raises(ValueError, match="dt_max"):
        FIRESolverConfig(dt_init=2.0, dt_max=1.0)
    with pytest.raises(ValueError, match="dt_min"):
        FIRESolverConfig(dt_init=0.1, dt_min=0.2)
    with pytest.raises(ValueError, match="f_inc"):
        FIRESolverConfig(f_inc=1.0)
    with pytest.raises(ValueError, match="f_dec"):
        FIRESolverConfig(f_dec=1.0)
    with pytest.raises(ValueError, match="alpha_start"):
        FIRESolverConfig(alpha_start=0.0)
    with pytest.raises(ValueError, match="f_alpha"):
        FIRESolverConfig(f_alpha=1.5)
    with pytest.raises(ValueError, match="max_step"):
        FIRESolverConfig(max_step=-0.1)
    with pytest.raises(ValueError, match="preconditioner_refresh_every"):
        FIRESolverConfig(preconditioner_refresh_every=-1)

    res_lin = lambda u, _p: 2.0 * u - 1.0
    u0 = jnp.zeros((4,), dtype=jnp.float64)

    # Mutually exclusive preconditioner and preconditioner_fn
    with pytest.raises(ValueError, match="not both"):
        fire_solve(
            res_lin,
            u0,
            preconditioner=jnp.ones(4),
            preconditioner_fn=lambda u, p: jnp.ones_like(u),
        )

    # Non-1D u0 rejected
    with pytest.raises(ValueError, match="1D vector"):
        fire_solve(res_lin, jnp.zeros((2, 2), dtype=jnp.float64))

    # Non-PyTree callable returned by preconditioner_fn with refresh > 1:
    # works eagerly, raises actionable TypeError under @jax.jit
    closure_prec_fn = lambda u, p: (lambda r: 0.5 * r)
    cfg_ref = FIRESolverConfig(max_iter=100, rtol=1e-9, atol=1e-10, preconditioner_refresh_every=5)
    u_eag, info_eag = fire_solve(res_lin, u0, None, cfg_ref, preconditioner_fn=closure_prec_fn)
    assert bool(info_eag.converged)
    np.testing.assert_allclose(np.asarray(u_eag), 0.5, rtol=1e-8)

    with pytest.raises(TypeError, match="JAX PyTree"):
        jax.jit(lambda x0: fire_solve(res_lin, x0, None, cfg_ref, preconditioner_fn=closure_prec_fn))(u0)

    # Indefinite (negative) preconditioner fails fast cleanly (converged=False)
    _, info_bad = fire_solve(
        res_lin,
        u0,
        None,
        FIRESolverConfig(max_iter=50),
        preconditioner=-jnp.ones((4,), dtype=jnp.float64),
    )
    assert not bool(info_bad.converged)
