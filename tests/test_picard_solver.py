"""Unit tests for jetsci.jax_newton_raph.picard_solve and exact IFT differentiation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jetsci.jax_linear import (
    JacobiPreconditioner,
    LinearSolverConfig,
    solve_direct,
    solve_gmres,
)
from jetsci.jax_newton_raph import (
    NonlinearSolveInfo,
    PicardSolverConfig,
    picard_solve,
)


def _make_nonsymmetric_state_dependent_system(n: int = 12):
    """Non-symmetric, strongly state-dependent system A(u, theta) u = b.

    A(u, theta) = A_base(theta) + c * diag(tanh(u)) + alpha * shift_coupling(u, theta)
    where d(A(u) u)/du != A(u), so frozen-operator gradients would be markedly wrong
    while exact IFT gradients match central finite differences to < 1e-8.
    """
    idx = jnp.arange(n)
    # Non-symmetric diagonally dominant base matrix (tridiagonal with advection asymmetry).
    A0 = (
        4.0 * jnp.eye(n, dtype=jnp.float64)
        - 1.2 * jnp.eye(n, k=1, dtype=jnp.float64)
        - 0.7 * jnp.eye(n, k=-1, dtype=jnp.float64)
    )
    b_vec = jnp.sin(jnp.linspace(0.3, 2.7, n, dtype=jnp.float64)) + 0.5
    w_obj = jnp.cos(jnp.linspace(0.1, 1.9, n, dtype=jnp.float64))

    def A_of(u: jax.Array, theta: jax.Array) -> jax.Array:
        # theta = [theta0, theta1, theta2]
        # Strong state dependence in both diagonal and off-diagonal entries.
        s = jnp.tanh(u)
        off = jnp.roll(s, 1) * jnp.asarray(idx > 0, dtype=jnp.float64)
        return (
            (1.0 + 0.3 * theta[0]) * A0
            + theta[1] * jnp.diag(0.6 * s + 0.25 * u * u / (1.0 + u * u))
            + theta[2] * 0.35 * jnp.outer(s, jnp.sin(jnp.linspace(0.2, 1.4, n))) / n
            + 0.2 * theta[1] * jnp.diag(off)
        )

    def residual_fn(u: jax.Array, theta: jax.Array) -> jax.Array:
        return A_of(u, theta) @ u - b_vec

    return A_of, b_vec, w_obj, residual_fn


def test_picard_primal_eager_and_jitted_gmres():
    A_of, _, _, residual_fn = _make_nonsymmetric_state_dependent_system(14)
    theta = jnp.array([0.8, 0.7, 0.5], dtype=jnp.float64)
    u0 = jnp.zeros((14,), dtype=jnp.float64)

    def lagged_solve_fn(u_k, p, rhs, *, transpose: bool = False):
        A_k = A_of(u_k, p)
        if transpose:
            A_k = A_k.T
        M = JacobiPreconditioner.from_diagonal(jnp.diag(A_k))
        return solve_gmres(
            lambda v: A_k @ v,
            rhs,
            M=M,
            rtol=1e-12,
            atol=1e-14,
            restart=20,
            max_iter=200,
        )

    cfg = PicardSolverConfig(
        max_iter=60,
        rtol=1e-11,
        atol=1e-12,
        relaxation=0.85,
        backtracking=True,
        linear=LinearSolverConfig(rtol=1e-12, atol=1e-14, gmres_restart=20, max_iter=200),
    )

    # Eager execution
    u_eager, info_eager = picard_solve(residual_fn, lagged_solve_fn, u0, theta, cfg)
    assert isinstance(info_eager, NonlinearSolveInfo)
    assert bool(info_eager.converged)
    assert float(jnp.linalg.norm(residual_fn(u_eager, theta))) < 1e-10

    # Traced @jax.jit execution
    @jax.jit
    def solve_jitted(p):
        return picard_solve(residual_fn, lagged_solve_fn, u0, p, cfg)

    u_jit, info_jit = solve_jitted(theta)
    assert bool(info_jit.converged)
    assert float(jnp.linalg.norm(residual_fn(u_jit, theta))) < 1e-10
    np.testing.assert_allclose(np.asarray(u_jit), np.asarray(u_eager), rtol=1e-10, atol=1e-11)


def test_picard_exact_ift_jacfwd_and_grad_vs_finite_differences():
    """Verify exact IFT captures (dA/du)u term under both jax.jacfwd and jax.grad."""
    A_of, _, w_obj, residual_fn = _make_nonsymmetric_state_dependent_system(12)
    theta = jnp.array([0.7, 0.9, 0.6], dtype=jnp.float64)
    u0 = jnp.zeros((12,), dtype=jnp.float64)

    def lagged_solve_direct(u_k, p, rhs, *, transpose: bool = False):
        A_k = A_of(u_k, p)
        if transpose:
            A_k = A_k.T
        return solve_direct(A_k, rhs, symmetric=False)

    cfg = PicardSolverConfig(
        max_iter=80,
        rtol=1e-12,
        atol=1e-13,
        relaxation=0.8,
        backtracking=True,
        linear=LinearSolverConfig(rtol=1e-12, atol=1e-14, gmres_restart=20, max_iter=200),
    )

    @jax.jit
    def solve_u(p):
        u_star, _ = picard_solve(residual_fn, lagged_solve_direct, u0, p, cfg)
        return u_star

    # Confirm the exact Jacobian truly differs significantly from the frozen Picard operator A(u*)
    u_star = solve_u(theta)
    A_frozen = A_of(u_star, theta)
    J_exact = jax.jacfwd(lambda u: residual_fn(u, theta))(u_star)
    diff_ratio = float(jnp.linalg.norm(J_exact - A_frozen) / jnp.linalg.norm(J_exact))
    assert diff_ratio > 0.05, f"Expected strong state dependence, got diff_ratio={diff_ratio}"

    # Central finite differences of u*(theta)
    eps = 1e-6
    jac_fd = np.zeros((12, 3), dtype=np.float64)
    for j in range(3):
        e_j = jnp.zeros(3, dtype=jnp.float64).at[j].set(eps)
        jac_fd[:, j] = np.asarray((solve_u(theta + e_j) - solve_u(theta - e_j)) / (2.0 * eps))

    # Forward-mode AD (jacfwd)
    jac_fwd = np.asarray(jax.jacfwd(solve_u)(theta))
    np.testing.assert_allclose(jac_fwd, jac_fd, rtol=1e-7, atol=1e-8)

    # Reverse-mode AD (grad of scalar objective)
    def loss_fn(p):
        u = solve_u(p)
        return 0.5 * jnp.sum((u - w_obj) ** 2)

    grad_rev = np.asarray(jax.grad(loss_fn)(theta))
    grad_fd = (np.asarray(u_star - w_obj) @ jac_fd)
    np.testing.assert_allclose(grad_rev, grad_fd, rtol=1e-7, atol=1e-8)

    # Also verify with explicit lightweight adjoint_preconditioner_fn (no nested GMRES!)
    def adj_prec(u_s, p, *, transpose: bool = False):
        A_s = A_of(u_s, p)
        if transpose:
            A_s = A_s.T
        return JacobiPreconditioner.from_diagonal(jnp.diag(A_s))

    @jax.jit
    def loss_with_prec(p):
        u, _ = picard_solve(
            residual_fn,
            lagged_solve_direct,
            u0,
            p,
            cfg,
            adjoint_preconditioner_fn=adj_prec,
        )
        return 0.5 * jnp.sum((u - w_obj) ** 2)

    grad_rev_prec = np.asarray(jax.grad(loss_with_prec)(theta))
    np.testing.assert_allclose(grad_rev_prec, grad_fd, rtol=1e-7, atol=1e-8)


def test_picard_anderson_acceleration_speedup_jit_vmap_and_ift():
    """Verify Type-II Anderson Acceleration accelerates Picard, matches eager/JIT/vmap,
    and preserves exact IFT sensitivities under jax.jacfwd and jax.grad.
    """
    A_of, _, w_obj, residual_fn = _make_nonsymmetric_state_dependent_system(14)
    # Stronger state coupling so plain Picard needs noticeably more iterations than AA(5)
    theta = jnp.array([0.5, 2.2, 1.4], dtype=jnp.float64)
    u0 = jnp.zeros((14,), dtype=jnp.float64)

    def lagged_solve_direct(u_k, p, rhs, *, transpose: bool = False):
        A_k = A_of(u_k, p)
        if transpose:
            A_k = A_k.T
        return solve_direct(A_k, rhs, symmetric=False)

    cfg_plain = PicardSolverConfig(
        max_iter=120,
        rtol=1e-12,
        atol=1e-13,
        relaxation=0.7,
        backtracking=True,
        anderson_depth=0,
        linear=LinearSolverConfig(rtol=1e-12, atol=1e-14, gmres_restart=20, max_iter=200),
    )
    cfg_aa = PicardSolverConfig(
        max_iter=120,
        rtol=1e-12,
        atol=1e-13,
        relaxation=0.7,
        backtracking=True,
        anderson_depth=5,
        anderson_reg=1e-10,
        linear=LinearSolverConfig(rtol=1e-12, atol=1e-14, gmres_restart=20, max_iter=200),
    )

    u_plain, info_plain = picard_solve(residual_fn, lagged_solve_direct, u0, theta, cfg_plain)
    u_aa_eager, info_aa_eager = picard_solve(residual_fn, lagged_solve_direct, u0, theta, cfg_aa)

    @jax.jit
    def solve_aa_jit(p):
        return picard_solve(residual_fn, lagged_solve_direct, u0, p, cfg_aa)

    u_aa_jit, info_aa_jit = solve_aa_jit(theta)

    assert bool(info_plain.converged)
    assert bool(info_aa_eager.converged)
    assert bool(info_aa_jit.converged)
    # Anderson acceleration should substantially reduce outer iterations
    assert int(info_aa_jit.iterations) < int(info_plain.iterations)
    assert int(info_aa_eager.iterations) == int(info_aa_jit.iterations)
    np.testing.assert_allclose(np.asarray(u_aa_jit), np.asarray(u_plain), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.asarray(u_aa_eager), np.asarray(u_aa_jit), rtol=1e-11, atol=1e-12)

    # Exact IFT sensitivities under jax.jacfwd and jax.grad
    def solve_u_aa(p):
        u_s, _ = picard_solve(residual_fn, lagged_solve_direct, u0, p, cfg_aa)
        return u_s

    eps = 1e-6
    jac_fd = np.zeros((14, 3), dtype=np.float64)
    for j in range(3):
        e_j = jnp.zeros(3, dtype=jnp.float64).at[j].set(eps)
        jac_fd[:, j] = np.asarray((solve_u_aa(theta + e_j) - solve_u_aa(theta - e_j)) / (2.0 * eps))
    grad_fd = np.asarray(u_aa_jit - w_obj) @ jac_fd

    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve_u_aa)(theta)), jac_fd, rtol=1e-7, atol=1e-8)
    grad_aa = np.asarray(jax.grad(lambda p: 0.5 * jnp.sum((solve_u_aa(p) - w_obj) ** 2))(theta))
    np.testing.assert_allclose(grad_aa, grad_fd, rtol=1e-7, atol=1e-8)

    # vmap compatibility across a batch of parameters
    theta_batch = jnp.stack(
        [
            jnp.linspace(0.3, 0.9, 6, dtype=jnp.float64),
            jnp.linspace(1.0, 2.2, 6, dtype=jnp.float64),
            jnp.linspace(0.5, 1.4, 6, dtype=jnp.float64),
        ],
        axis=1,
    )
    u_batch, info_batch = jax.jit(
        jax.vmap(lambda p: picard_solve(residual_fn, lagged_solve_direct, u0, p, cfg_aa))
    )(theta_batch)
    assert u_batch.shape == (6, 14)
    assert bool(jnp.all(info_batch.converged))


def test_picard_config_validation():
    with pytest.raises(ValueError, match="relaxation"):
        PicardSolverConfig(relaxation=0.0)
    with pytest.raises(ValueError, match="relaxation"):
        PicardSolverConfig(relaxation=1.5)
    with pytest.raises(ValueError, match="max_iter"):
        PicardSolverConfig(max_iter=0)
    with pytest.raises(ValueError, match="anderson_depth"):
        PicardSolverConfig(anderson_depth=-1)
    with pytest.raises(ValueError, match="anderson_reg"):
        PicardSolverConfig(anderson_reg=-1e-8)
    with pytest.raises(ValueError, match="anderson_safeguard_factor"):
        PicardSolverConfig(anderson_safeguard_factor=0.5)
