"""Metric-consistent Preconditioned L-BFGS nonlinear solver with exact IFT autodiff.

Minimizes a scalar potential energy ``E(u, params)`` (equivalently solving the
conservative equilibrium system ``R(u, params) = grad_u E(u, params) = 0``) using
limited-memory BFGS with:

- **Dimensionally-invariant preconditioned scaling:** given an SPD preconditioner
  ``P`` approximating the inverse tangent ``K^{-1}`` (such as
  ``JacobiPreconditioner`` or ``BlockJacobiPreconditioner`` for 6-DOF beams), the
  base inverse Hessian is ``H_0^{(k)} = gamma_k P`` with the dimensionless
  preconditioned Barzilai-Borwein scalar

      gamma_k = (s_{k-1} . y_{k-1}) / (y_{k-1} . (P y_{k-1}))

  which reduces identically to standard Nocedal-Wright scaling when ``P = I`` and
  remains strictly unit-invariant across mixed translational/rotational DOFs.
- **Armijo backtracking line search with explicit IEEE-754 ``NaN``/``Inf`` guard**
  (essential for hyperelasticity where trial steps can produce ``det(F) <= 0`` or
  violate log barriers), evaluating only scalar energy inside line-search trials.
- **Cautious curvature safeguarding & automatic history reset** on non-convex or
  contact-switching steps so the inverse-Hessian operator stays strictly SPD.
- **Exact Implicit Function Theorem (IFT) differentiation** via ``@jax.custom_jvp``
  + ``jax.lax.custom_linear_solve`` under both ``jax.jacfwd`` and ``jax.grad`` in
  ``O(1)`` memory without unrolling L-BFGS iterations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..jax_linear.gpu_preconditioners import IdentityPreconditioner
from ..jax_linear.krylov import (
    LinearSolveInfo,
    LinearSolverConfig,
    _as_apply_fn,
    _as_transpose_apply_fn,
    _cg_core,
    _gmres_core,
    _is_traced,
)
from .fire import _apply_prec_object, _is_jax_pytree_carry
from .newton import NonlinearSolveInfo, _accepts_transpose_kwarg, _call_tangent_solve


@dataclass(frozen=True)
class LBFGSSolverConfig:
    """Configuration for metric-consistent Preconditioned L-BFGS solves."""

    max_iter: int = 500
    rtol: float = 1e-9
    atol: float = 1e-10
    history_size: int = 15
    line_search_c1: float = 1e-4
    line_search_max_steps: int = 30
    line_search_shrink: float = 0.5
    curvature_tol: float = 1e-12
    max_step: float | None = None
    preconditioner_refresh_every: int = 0
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)

    def __post_init__(self) -> None:
        if int(self.max_iter) < 1:
            raise ValueError(
                f"L-BFGS max_iter must be >= 1, got {self.max_iter}."
            )
        if float(self.rtol) < 0.0:
            raise ValueError(f"L-BFGS rtol must be >= 0, got {self.rtol}.")
        if float(self.atol) < 0.0:
            raise ValueError(f"L-BFGS atol must be >= 0, got {self.atol}.")
        if int(self.history_size) < 1:
            raise ValueError(
                f"L-BFGS history_size must be >= 1, got {self.history_size}."
            )
        if not (0.0 < float(self.line_search_c1) < 1.0):
            raise ValueError(
                f"L-BFGS line_search_c1 must lie in (0, 1), got {self.line_search_c1}."
            )
        if int(self.line_search_max_steps) < 1:
            raise ValueError(
                "L-BFGS line_search_max_steps must be >= 1, "
                f"got {self.line_search_max_steps}."
            )
        if not (0.0 < float(self.line_search_shrink) < 1.0):
            raise ValueError(
                "L-BFGS line_search_shrink must lie in (0, 1), "
                f"got {self.line_search_shrink}."
            )
        if float(self.curvature_tol) < 0.0:
            raise ValueError(
                f"L-BFGS curvature_tol must be >= 0, got {self.curvature_tol}."
            )
        if self.max_step is not None and float(self.max_step) <= 0.0:
            raise ValueError(
                f"L-BFGS max_step must be None or > 0, got {self.max_step}."
            )
        if int(self.preconditioner_refresh_every) < 0:
            raise ValueError(
                "L-BFGS preconditioner_refresh_every must be >= 0, "
                f"got {self.preconditioner_refresh_every}."
            )


def _lbfgs_two_loop_direction(
    g: jax.Array,
    S_buf: jax.Array,
    Y_buf: jax.Array,
    rho_buf: jax.Array,
    head: jax.Array,
    count: jax.Array,
    apply_P: Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute preconditioned L-BFGS search direction via two-loop recursion.

    Returns ``(p, slope, reset_history, prec_ok)``.
    """
    dtype = g.dtype
    m = S_buf.shape[0]
    m_i32 = jnp.asarray(m, dtype=jnp.int32)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    alphas0 = jnp.zeros((m,), dtype=dtype)

    def bwd_body(j, carry):
        q_curr, alphas_curr = carry
        active = j < count
        idx = (head - jnp.asarray(1, dtype=jnp.int32) - j) % m_i32
        s_i = S_buf[idx]
        y_i = Y_buf[idx]
        rho_i = rho_buf[idx]
        a_i = jnp.where(active, rho_i * jnp.dot(s_i, q_curr), zero)
        q_next = q_curr - a_i * y_i
        alphas_next = alphas_curr.at[j].set(a_i)
        return q_next, alphas_next

    q_mid, alphas = jax.lax.fori_loop(0, m, bwd_body, (g, alphas0))

    # Dimensionless preconditioned Barzilai-Borwein scaling gamma = (s.y) / (y.Py)
    last_idx = (head - jnp.asarray(1, dtype=jnp.int32)) % m_i32
    s_last = S_buf[last_idx]
    y_last = Y_buf[last_idx]
    Py_last = apply_P(y_last)
    sy_last = jnp.dot(s_last, y_last)
    yPy_last = jnp.dot(y_last, Py_last)

    has_hist = count > 0
    yPy_pos = jnp.isfinite(yPy_last) & (yPy_last > zero) & jnp.isfinite(sy_last) & (sy_last > zero)
    gamma = jnp.where(has_hist & yPy_pos, sy_last / jnp.where(yPy_pos, yPy_last, one), one)
    r_mid = gamma * apply_P(q_mid)

    def fwd_body(t, r_curr):
        j = m_i32 - jnp.asarray(1, dtype=jnp.int32) - t
        active = j < count
        idx = (head - jnp.asarray(1, dtype=jnp.int32) - j) % m_i32
        s_i = S_buf[idx]
        y_i = Y_buf[idx]
        rho_i = rho_buf[idx]
        b_i = jnp.where(active, rho_i * jnp.dot(y_i, r_curr), zero)
        coeff = jnp.where(active, alphas[j] - b_i, zero)
        return r_curr + coeff * s_i

    r_out = jax.lax.fori_loop(0, m, fwd_body, r_mid)
    p_lbfgs = -r_out
    slope_lbfgs = jnp.dot(g, p_lbfgs)

    lbfgs_ok = (
        jnp.isfinite(slope_lbfgs)
        & (slope_lbfgs < zero)
        & jnp.all(jnp.isfinite(p_lbfgs))
        & ((~has_hist) | yPy_pos)
    )

    # Fallback to preconditioned steepest descent if L-BFGS direction is non-descent
    p_sd = -apply_P(g)
    slope_sd = jnp.dot(g, p_sd)
    sd_ok = jnp.isfinite(slope_sd) & (slope_sd < zero) & jnp.all(jnp.isfinite(p_sd))

    p = jnp.where(lbfgs_ok, p_lbfgs, p_sd)
    slope = jnp.where(lbfgs_ok, slope_lbfgs, slope_sd)
    reset_history = (~lbfgs_ok) & sd_ok
    prec_ok = lbfgs_ok | sd_ok
    return p, slope, reset_history, prec_ok


def _armijo_backtrack(
    energy_fn: Callable[[jax.Array, Any], jax.Array],
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u: jax.Array,
    e_curr: jax.Array,
    g_norm: jax.Array,
    p: jax.Array,
    slope: jax.Array,
    params: Any,
    config: LBFGSSolverConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Armijo backtracking line search with NaN/Inf barrier guard, optional max_step,
    and roundoff-aware approximate-Wolfe acceptance near machine-precision energy plateaus.

    Returns ``(u_next, e_next, alpha, accepted)``.
    """
    dtype = u.dtype
    c1 = jnp.asarray(config.line_search_c1, dtype=dtype)
    shrink = jnp.asarray(config.line_search_shrink, dtype=dtype)
    max_ls = int(config.line_search_max_steps)
    eps_mach = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    e_roundoff = jnp.asarray(100.0, dtype=dtype) * eps_mach * (
        jnp.asarray(1.0, dtype=dtype) + jnp.abs(e_curr)
    )

    alpha0 = jnp.asarray(1.0, dtype=dtype)
    if config.max_step is not None:
        max_s = jnp.asarray(config.max_step, dtype=dtype)
        p_inf = jnp.max(jnp.abs(p))
        cap = jnp.where(
            p_inf > max_s,
            max_s / jnp.maximum(p_inf, jnp.asarray(1e-30, dtype=dtype)),
            alpha0,
        )
        alpha0 = jnp.minimum(alpha0, cap)

    def _eval_trial(alpha_val: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        u_t = u + alpha_val * p
        e_t = jnp.asarray(energy_fn(u_t, params), dtype=dtype)
        armijo_ok = jnp.isfinite(e_t) & (e_t <= e_curr + c1 * alpha_val * slope)
        near_plateau = (
            (~armijo_ok)
            & jnp.isfinite(e_t)
            & (e_t <= e_curr + e_roundoff)
        )

        def _check_grad_decrease(_):
            g_t = residual_fn(u_t, params)
            gn_t = jnp.linalg.norm(g_t)
            return jnp.isfinite(gn_t) & (gn_t < g_norm)

        approx_ok = jax.lax.cond(
            near_plateau, _check_grad_decrease, lambda _: jnp.asarray(False), operand=None
        )
        return u_t, e_t, armijo_ok | approx_ok

    u_tr0, e_tr0, acc0 = _eval_trial(alpha0)

    def ls_cond(ls_state):
        _, _, _, acc, ls_it = ls_state
        return (~acc) & (ls_it < max_ls)

    def ls_body(ls_state):
        alpha, _, _, _, ls_it = ls_state
        alpha_next = alpha * shrink
        u_next, e_next, acc_next = _eval_trial(alpha_next)
        return alpha_next, u_next, e_next, acc_next, ls_it + jnp.asarray(1, dtype=jnp.int32)

    alpha_f, u_f, e_f, acc_f, _ = jax.lax.while_loop(
        ls_cond,
        ls_body,
        (alpha0, u_tr0, e_tr0, acc0, jnp.asarray(0, dtype=jnp.int32)),
    )
    accepted = acc_f & jnp.all(jnp.isfinite(u_f))
    return u_f, e_f, alpha_f, accepted


def _lbfgs_step_core(
    energy_fn: Callable[[jax.Array, Any], jax.Array],
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    apply_P: Callable[[jax.Array], jax.Array],
    u: jax.Array,
    e_curr: jax.Array,
    g: jax.Array,
    g_norm: jax.Array,
    S_buf: jax.Array,
    Y_buf: jax.Array,
    rho_buf: jax.Array,
    head: jax.Array,
    count: jax.Array,
    params: Any,
    config: LBFGSSolverConfig,
):
    """Execute one preconditioned L-BFGS iteration (traced-safe)."""
    dtype = u.dtype
    m = S_buf.shape[0]
    m_i32 = jnp.asarray(m, dtype=jnp.int32)
    zeros_buf = jnp.zeros_like(S_buf)
    zeros_rho = jnp.zeros_like(rho_buf)

    p, slope, reset_dir, prec_ok = _lbfgs_two_loop_direction(
        g, S_buf, Y_buf, rho_buf, head, count, apply_P
    )
    S_work = jnp.where(reset_dir, zeros_buf, S_buf)
    Y_work = jnp.where(reset_dir, zeros_buf, Y_buf)
    rho_work = jnp.where(reset_dir, zeros_rho, rho_buf)
    head_work = jnp.where(reset_dir, jnp.asarray(0, dtype=jnp.int32), head)
    count_work = jnp.where(reset_dir, jnp.asarray(0, dtype=jnp.int32), count)

    u_tr, e_tr, _, ls_ok = _armijo_backtrack(
        energy_fn, residual_fn, u, e_curr, g_norm, p, slope, params, config
    )

    # If L-BFGS direction failed line search while history was non-empty, reset history
    # and retry once along preconditioned steepest descent before failing.
    need_sd_retry = prec_ok & (~ls_ok) & (count_work > 0)

    def _retry_sd(_):
        p_sd = -apply_P(g)
        slope_sd = jnp.dot(g, p_sd)
        sd_valid = jnp.isfinite(slope_sd) & (slope_sd < jnp.asarray(0.0, dtype=dtype))
        u_sd, e_sd, _, ok_sd = _armijo_backtrack(
            energy_fn, residual_fn, u, e_curr, g_norm, p_sd, slope_sd, params, config
        )
        return (
            u_sd,
            e_sd,
            ok_sd & sd_valid,
            zeros_buf,
            zeros_buf,
            zeros_rho,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

    def _keep_first(_):
        return u_tr, e_tr, ls_ok, S_work, Y_work, rho_work, head_work, count_work

    u_acc, e_acc, step_ok_ls, S_w2, Y_w2, rho_w2, head_w2, count_w2 = jax.lax.cond(
        need_sd_retry, _retry_sd, _keep_first, operand=None
    )

    step_ok = prec_ok & step_ok_ls
    u_next = jnp.where(step_ok, u_acc, u)
    e_next = jnp.where(step_ok, e_acc, e_curr)
    g_next_raw = residual_fn(u_next, params)
    g_next_norm_raw = jnp.linalg.norm(g_next_raw)
    grad_finite = jnp.isfinite(g_next_norm_raw) & jnp.all(jnp.isfinite(g_next_raw))
    full_ok = step_ok & grad_finite

    u_out = jnp.where(full_ok, u_next, u)
    e_out = jnp.where(full_ok, e_next, e_curr)
    g_out = jnp.where(full_ok, g_next_raw, g)
    g_norm_out = jnp.where(full_ok, g_next_norm_raw, g_norm)

    # Cautious curvature update: push (s, y) only if s.y > curv_tol * ||s|| * ||y||
    s_vec = u_out - u
    y_vec = g_out - g
    sy = jnp.dot(s_vec, y_vec)
    s_norm = jnp.linalg.norm(s_vec)
    y_norm = jnp.linalg.norm(y_vec)
    curv_tol = jnp.asarray(config.curvature_tol, dtype=dtype)
    push = (
        full_ok
        & jnp.isfinite(sy)
        & (sy > jnp.asarray(0.0, dtype=dtype))
        & (sy > curv_tol * s_norm * y_norm)
    )
    rho_new = jnp.where(push, jnp.asarray(1.0, dtype=dtype) / jnp.where(push, sy, jnp.asarray(1.0, dtype=dtype)), jnp.asarray(0.0, dtype=dtype))

    S_next = jnp.where(push, S_w2.at[head_w2].set(s_vec), S_w2)
    Y_next = jnp.where(push, Y_w2.at[head_w2].set(y_vec), Y_w2)
    rho_next = jnp.where(push, rho_w2.at[head_w2].set(rho_new), rho_w2)
    head_next = jnp.where(push, (head_w2 + jnp.asarray(1, dtype=jnp.int32)) % m_i32, head_w2)
    count_next = jnp.where(push, jnp.minimum(count_w2 + jnp.asarray(1, dtype=jnp.int32), m_i32), count_w2)

    return (
        u_out,
        e_out,
        g_out,
        g_norm_out,
        S_next,
        Y_next,
        rho_next,
        head_next,
        count_next,
        ~full_ok,
    )


def _lbfgs_primal_traced(
    energy_fn: Callable[[jax.Array, Any], jax.Array],
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any,
    config: LBFGSSolverConfig,
    preconditioner: Any,
    preconditioner_fn: Callable[[jax.Array, Any], Any] | None,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """100% JAX-traceable Preconditioned L-BFGS loop using ``jax.lax.while_loop``."""
    dtype = u0.dtype
    e0 = jnp.asarray(energy_fn(u0, params), dtype=dtype)
    g0 = residual_fn(u0, params)
    init_norm = jnp.linalg.norm(g0)
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * init_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )

    m = int(config.history_size)
    n_dofs = u0.shape[0]
    S0 = jnp.zeros((m, n_dofs), dtype=dtype)
    Y0 = jnp.zeros((m, n_dofs), dtype=dtype)
    rho0 = jnp.zeros((m,), dtype=dtype)
    refresh_every = int(config.preconditioner_refresh_every)

    if preconditioner_fn is not None:
        prec_init = preconditioner_fn(u0, params)
        can_refresh_in_loop = refresh_every > 0
        if can_refresh_in_loop and not _is_jax_pytree_carry(prec_init):
            raise TypeError(
                f"preconditioner_fn returned a non-PyTree object of type "
                f"{type(prec_init).__name__}, which cannot be refreshed inside a "
                "JIT-traced L-BFGS while_loop. Fix: return a registered JAX PyTree "
                "(e.g., JacobiPreconditioner, BlockJacobiPreconditioner, or a 1D "
                "jax.Array), set preconditioner_refresh_every=0, or call lbfgs_solve "
                "eagerly."
            )
    else:
        prec_init = preconditioner
        can_refresh_in_loop = False

    if can_refresh_in_loop:
        init_state = (
            u0,
            e0,
            g0,
            init_norm,
            S0,
            Y0,
            rho0,
            jnp.asarray(0, dtype=jnp.int32),  # head
            jnp.asarray(0, dtype=jnp.int32),  # count
            jnp.asarray(0, dtype=jnp.int32),  # it
            jnp.asarray(False),  # failed
            prec_init,
        )

        def cond_fn(state):
            _, e_c, _, curr_norm, _, _, _, _, _, it, failed, _ = state
            return (
                (it < config.max_iter)
                & (curr_norm > tol)
                & jnp.isfinite(curr_norm)
                & jnp.isfinite(e_c)
                & (~failed)
            )

        def body_fn(state):
            u, e_c, g, curr_norm, S_b, Y_b, rho_b, head, count, it, _, prec_curr = state
            should_refresh = (it > 0) & ((it % refresh_every) == 0)
            prec_next = jax.lax.cond(
                should_refresh,
                lambda u_in: preconditioner_fn(jax.lax.stop_gradient(u_in), params),  # type: ignore[misc]
                lambda _: prec_curr,
                operand=u,
            )
            apply_P = lambda x: _apply_prec_object(prec_next, x)
            (
                u_n,
                e_n,
                g_n,
                gn_n,
                S_n,
                Y_n,
                rho_n,
                head_n,
                count_n,
                failed_n,
            ) = _lbfgs_step_core(
                energy_fn,
                residual_fn,
                apply_P,
                u,
                e_c,
                g,
                curr_norm,
                S_b,
                Y_b,
                rho_b,
                head,
                count,
                params,
                config,
            )
            return (
                u_n,
                e_n,
                g_n,
                gn_n,
                S_n,
                Y_n,
                rho_n,
                head_n,
                count_n,
                it + jnp.asarray(1, dtype=jnp.int32),
                failed_n,
                prec_next,
            )

        out = jax.lax.while_loop(cond_fn, body_fn, init_state)
        u_star, _, _, final_norm, _, _, _, _, _, iters, failed, _ = out
    else:
        apply_P_static = lambda x: _apply_prec_object(prec_init, x)
        init_state = (
            u0,
            e0,
            g0,
            init_norm,
            S0,
            Y0,
            rho0,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False),
        )

        def cond_fn(state):
            _, e_c, _, curr_norm, _, _, _, _, _, it, failed = state
            return (
                (it < config.max_iter)
                & (curr_norm > tol)
                & jnp.isfinite(curr_norm)
                & jnp.isfinite(e_c)
                & (~failed)
            )

        def body_fn(state):
            u, e_c, g, curr_norm, S_b, Y_b, rho_b, head, count, it, _ = state
            (
                u_n,
                e_n,
                g_n,
                gn_n,
                S_n,
                Y_n,
                rho_n,
                head_n,
                count_n,
                failed_n,
            ) = _lbfgs_step_core(
                energy_fn,
                residual_fn,
                apply_P_static,
                u,
                e_c,
                g,
                curr_norm,
                S_b,
                Y_b,
                rho_b,
                head,
                count,
                params,
                config,
            )
            return (
                u_n,
                e_n,
                g_n,
                gn_n,
                S_n,
                Y_n,
                rho_n,
                head_n,
                count_n,
                it + jnp.asarray(1, dtype=jnp.int32),
                failed_n,
            )

        out = jax.lax.while_loop(cond_fn, body_fn, init_state)
        u_star, _, _, final_norm, _, _, _, _, _, iters, failed = out

    rel_res = final_norm / jnp.maximum(init_norm, jnp.asarray(1e-30, dtype=dtype))
    converged = (final_norm <= tol) & jnp.isfinite(final_norm) & (~failed)
    info = NonlinearSolveInfo(
        iterations=iters,
        residual_norm=final_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=jnp.asarray(0, dtype=jnp.int32),
    )
    return u_star, info


def _lbfgs_primal_eager(
    energy_fn: Callable[[jax.Array, Any], jax.Array],
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any,
    config: LBFGSSolverConfig,
    preconditioner: Any,
    preconditioner_fn: Callable[[jax.Array, Any], Any] | None,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Eager Preconditioned L-BFGS loop supporting non-PyTree closure preconditioners."""
    dtype = u0.dtype
    u = u0
    e_curr = jnp.asarray(energy_fn(u, params), dtype=dtype)
    g = residual_fn(u, params)
    g_norm = jnp.linalg.norm(g)
    init_norm_val = float(g_norm)
    tol_val = max(config.rtol * init_norm_val, config.atol)

    m = int(config.history_size)
    n_dofs = u0.shape[0]
    S_buf = jnp.zeros((m, n_dofs), dtype=dtype)
    Y_buf = jnp.zeros((m, n_dofs), dtype=dtype)
    rho_buf = jnp.zeros((m,), dtype=dtype)
    head = jnp.asarray(0, dtype=jnp.int32)
    count = jnp.asarray(0, dtype=jnp.int32)
    refresh_every = int(config.preconditioner_refresh_every)

    prec_curr = preconditioner_fn(u, params) if preconditioner_fn is not None else preconditioner
    it = 0
    failed = (not np.isfinite(init_norm_val)) or (not np.isfinite(float(e_curr)))

    while (it < config.max_iter) and (float(g_norm) > tol_val) and (not failed):
        if preconditioner_fn is not None and refresh_every > 0 and it > 0 and (it % refresh_every) == 0:
            prec_curr = preconditioner_fn(u, params)
        apply_P = lambda x, _p=prec_curr: _apply_prec_object(_p, x)
        (
            u,
            e_curr,
            g,
            g_norm,
            S_buf,
            Y_buf,
            rho_buf,
            head,
            count,
            failed_arr,
        ) = _lbfgs_step_core(
            energy_fn,
            residual_fn,
            apply_P,
            u,
            e_curr,
            g,
            g_norm,
            S_buf,
            Y_buf,
            rho_buf,
            head,
            count,
            params,
            config,
        )
        failed = bool(failed_arr)
        it += 1

    final_norm = jnp.asarray(float(g_norm), dtype=dtype)
    rel_res = jnp.asarray(float(g_norm) / max(init_norm_val, 1e-30), dtype=dtype)
    converged = jnp.asarray(
        (float(g_norm) <= tol_val) and np.isfinite(float(g_norm)) and (not failed)
    )
    info = NonlinearSolveInfo(
        iterations=jnp.asarray(it, dtype=jnp.int32),
        residual_norm=final_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=jnp.asarray(0, dtype=jnp.int32),
    )
    return u, info


def lbfgs_solve(
    energy_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any = None,
    config: LBFGSSolverConfig | None = None,
    *,
    residual_fn: Callable[[jax.Array, Any], jax.Array] | None = None,
    preconditioner: Any = None,
    preconditioner_fn: Callable[[jax.Array, Any], Any] | None = None,
    adjoint_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]] | None = None,
    adjoint_preconditioner_fn: Callable[..., Any] | None = None,
    symmetric: bool = True,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Minimize ``energy_fn(u, params)`` via metric-consistent Preconditioned L-BFGS.

    Parameters
    ----------
    energy_fn:
        Scalar potential energy ``(u, params) -> E`` (must return a scalar).
    u0:
        Initial 1D state vector of shape ``(N,)``.
    params:
        Optional PyTree of parameters passed to ``energy_fn`` / ``residual_fn``
        and differentiated against under ``jax.jacfwd`` / ``jax.grad``.
    config:
        Optional :class:`LBFGSSolverConfig`.
    residual_fn:
        Optional gradient ``(u, params) -> grad_u E(u, params)``. If omitted,
        computed automatically via ``jax.grad(energy_fn, argnums=0)``.
    preconditioner:
        Optional static SPD preconditioner ``P ~ K^{-1}`` (object with ``.apply(r)``,
        callable ``r -> P r``, or 1D inverse-diagonal array). Mutually exclusive
        with ``preconditioner_fn``.
    preconditioner_fn:
        Optional callable ``(u, params) -> P`` constructing an SPD preconditioner.
        Evaluated at ``u0`` and refreshed every ``config.preconditioner_refresh_every``
        steps when ``> 0``.
    adjoint_solve_fn:
        Optional custom linear solver ``(u*, params, rhs, *, transpose=False) -> (dx, info)``
        for exact IFT differentiation at the converged equilibrium ``u*``.
    adjoint_preconditioner_fn:
        Optional preconditioner builder ``(u*, params, *, transpose=False) -> M``
        for the matrix-free IFT Krylov solve when ``adjoint_solve_fn`` is omitted.
    symmetric:
        Whether the equilibrium Hessian ``dR/du*`` is symmetric (default ``True``).

    Returns
    -------
    tuple[jax.Array, NonlinearSolveInfo]
        Converged equilibrium vector ``u*`` and solver diagnostics.
    """
    cfg = LBFGSSolverConfig() if config is None else config
    if preconditioner is not None and preconditioner_fn is not None:
        raise ValueError(
            "Provide either `preconditioner` or `preconditioner_fn`, not both."
        )
    u0 = jnp.asarray(u0)
    if u0.ndim != 1:
        raise ValueError(
            f"lbfgs_solve expects a 1D vector u0 of shape (N,), got shape {u0.shape}."
        )

    res_fn = jax.grad(energy_fn, argnums=0) if residual_fn is None else residual_fn
    adj_has_transpose = (
        _accepts_transpose_kwarg(adjoint_solve_fn) if adjoint_solve_fn is not None else False
    )

    @jax.custom_jvp
    def _solve_root(p_in, u0_in):
        if _is_traced(p_in, u0_in):
            return _lbfgs_primal_traced(
                energy_fn, res_fn, u0_in, p_in, cfg, preconditioner, preconditioner_fn
            )
        if preconditioner_fn is not None and cfg.preconditioner_refresh_every > 0:
            probe = preconditioner_fn(u0_in, p_in)
            if not _is_jax_pytree_carry(probe):
                return _lbfgs_primal_eager(
                    energy_fn, res_fn, u0_in, p_in, cfg, preconditioner, preconditioner_fn
                )
        return _lbfgs_primal_traced(
            energy_fn, res_fn, u0_in, p_in, cfg, preconditioner, preconditioner_fn
        )

    @_solve_root.defjvp
    def _solve_root_jvp(primals, tangents):
        p_in, u0_in = primals
        p_dot, _ = tangents
        u_star, info = _solve_root(p_in, u0_in)

        # Exact Implicit Function Theorem: H(u*, p) u_dot = -(dR/dp) p_dot.
        _, r_dot = jax.jvp(lambda p_: res_fn(u_star, p_), (p_in,), (p_dot,))
        rhs_dot = -r_dot

        def J_matvec(v: jax.Array) -> jax.Array:
            return jax.jvp(lambda u_: res_fn(u_, p_in), (u_star,), (v,))[1]

        if adjoint_solve_fn is not None:
            def lin_solve(_mv: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                dx, _ = _call_tangent_solve(
                    adjoint_solve_fn,
                    u_star,
                    p_in,
                    rhs,
                    transpose=False,
                    has_transpose_kwarg=adj_has_transpose,
                )
                return dx

            def trans_solve(_mv_T: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                dy, _ = _call_tangent_solve(
                    adjoint_solve_fn,
                    u_star,
                    p_in,
                    rhs,
                    transpose=True,
                    has_transpose_kwarg=adj_has_transpose,
                )
                return dy
        else:
            if adjoint_preconditioner_fn is not None:
                M_fwd_obj = adjoint_preconditioner_fn(u_star, p_in, transpose=False)
                apply_M_fwd = _as_apply_fn(M_fwd_obj)
                if symmetric:
                    apply_M_T = apply_M_fwd
                else:
                    M_T_obj = adjoint_preconditioner_fn(u_star, p_in, transpose=True)
                    apply_M_T = _as_apply_fn(M_T_obj)
            elif preconditioner_fn is not None:
                prec_star = preconditioner_fn(u_star, p_in)
                apply_M_fwd = lambda v, _p=prec_star: _apply_prec_object(_p, v)
                apply_M_T = (
                    apply_M_fwd
                    if symmetric
                    else _as_transpose_apply_fn(
                        prec_star if hasattr(prec_star, "apply") else IdentityPreconditioner()
                    )
                )
            elif preconditioner is not None:
                apply_M_fwd = lambda v: _apply_prec_object(preconditioner, v)
                apply_M_T = (
                    apply_M_fwd
                    if symmetric
                    else _as_transpose_apply_fn(
                        preconditioner
                        if hasattr(preconditioner, "apply")
                        else IdentityPreconditioner()
                    )
                )
            else:
                apply_M_fwd = lambda v: v
                apply_M_T = lambda v: v

            lin_cfg = cfg.linear
            use_cg = symmetric and (lin_cfg.method.lower() == "cg")

            def lin_solve(mv: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                if use_cg:
                    x, _ = _cg_core(
                        mv,
                        rhs,
                        apply_M_fwd,
                        rtol=lin_cfg.rtol,
                        atol=lin_cfg.atol,
                        max_iter=lin_cfg.max_iter,
                    )
                    return x
                x, _ = _gmres_core(
                    mv,
                    rhs,
                    apply_M_fwd,
                    rtol=lin_cfg.rtol,
                    atol=lin_cfg.atol,
                    restart=lin_cfg.gmres_restart,
                    max_iter=lin_cfg.max_iter,
                )
                return x

            def trans_solve(mv_T: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                if use_cg:
                    y, _ = _cg_core(
                        mv_T,
                        rhs,
                        apply_M_T,
                        rtol=lin_cfg.rtol,
                        atol=lin_cfg.atol,
                        max_iter=lin_cfg.max_iter,
                    )
                    return y
                y, _ = _gmres_core(
                    mv_T,
                    rhs,
                    apply_M_T,
                    rtol=lin_cfg.rtol,
                    atol=lin_cfg.atol,
                    restart=lin_cfg.gmres_restart,
                    max_iter=lin_cfg.max_iter,
                )
                return y

        u_dot = jax.lax.custom_linear_solve(
            J_matvec,
            rhs_dot,
            solve=lin_solve,
            transpose_solve=trans_solve,
            symmetric=symmetric,
        )
        info_dot = jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jax.dtypes.float0)
            if not jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact)
            else jnp.zeros_like(x),
            info,
        )
        return (u_star, info), (u_dot, info_dot)

    return _solve_root(params, u0)
