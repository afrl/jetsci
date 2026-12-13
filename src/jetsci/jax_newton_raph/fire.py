"""Metric-consistent Preconditioned FIRE 2.0 nonlinear solver with exact IFT autodiff.

Implements the Fast Inertial Relaxation Engine 2.0 (Guenole et al., *Comput. Mater.
Sci.* 175, 2020) using semi-implicit Euler integration, half-step backtracking on
uphill overshoots, optional per-step displacement capping, and metric-consistent
preconditioning for multi-scale / mixed-unit systems (such as 6-DOF 3D structural
beams mixing translations and rotations alongside stiff penalty contact).

Canonical preconditioned formulation
------------------------------------
Given a symmetric positive-definite preconditioner ``P`` approximating an inverse
fictitious mass ``M^{-1}`` (e.g. ``JacobiPreconditioner`` or
``BlockJacobiPreconditioner``), the solver tracks position ``u``, velocity ``v``,
and conjugate momentum ``q = P^{-1} v`` satisfying the invariant ``v = P q``:

- Force and preconditioned acceleration: ``F = -R(u, p)``, ``g = P F`` (one
  application of ``P`` per iteration; ``P^{-1}`` is never required).
- Exact work-conjugate mechanical power: ``P_mech = F . v = -R(u, p) . v``.
- Exact ``M``-metric norms: ``||v||_M^2 = v . q``, ``||g||_M^2 = g . F``.
- Metric-consistent steering:
  ``v <- (1 - alpha) v + alpha * sqrt((v . q) / (g . F)) * g``,
  ``q <- (1 - alpha) q + alpha * sqrt((v . q) / (g . F)) * F``.

When ``P = I``, this reduces identically to standard Euclidean FIRE 2.0.
Under ``jax.jacfwd`` and ``jax.grad``, sensitivities at the converged root ``u*``
are computed via the exact Implicit Function Theorem (``@jax.custom_jvp`` +
``jax.lax.custom_linear_solve``) in ``O(1)`` memory without unrolling FIRE steps.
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
from .newton import NonlinearSolveInfo, _accepts_transpose_kwarg, _call_tangent_solve


@dataclass(frozen=True)
class FIRESolverConfig:
    """Configuration for metric-consistent Preconditioned FIRE 2.0 solves."""

    max_iter: int = 2000
    rtol: float = 1e-6
    atol: float = 1e-8
    dt_init: float = 0.1
    dt_max: float = 1.0
    dt_min: float = 1e-5
    f_inc: float = 1.1
    f_dec: float = 0.5
    alpha_start: float = 0.25
    f_alpha: float = 0.99
    n_delay: int = 5
    n_neg_max: int = 500
    stepback: bool = True
    max_step: float | None = None
    preconditioner_refresh_every: int = 0
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)

    def __post_init__(self) -> None:
        if int(self.max_iter) < 1:
            raise ValueError(
                f"FIRE max_iter must be >= 1, got {self.max_iter}. "
                "Set max_iter to a positive integer (e.g. 2000)."
            )
        if float(self.rtol) < 0.0:
            raise ValueError(f"FIRE rtol must be >= 0, got {self.rtol}.")
        if float(self.atol) < 0.0:
            raise ValueError(f"FIRE atol must be >= 0, got {self.atol}.")
        if float(self.dt_init) <= 0.0:
            raise ValueError(
                f"FIRE dt_init must be > 0, got {self.dt_init}. "
                "Specify a positive initial pseudo-timestep (e.g. dt_init=0.1)."
            )
        if float(self.dt_min) < 0.0:
            raise ValueError(f"FIRE dt_min must be >= 0, got {self.dt_min}.")
        if float(self.dt_min) > float(self.dt_init):
            raise ValueError(
                f"FIRE dt_min ({self.dt_min}) must be <= dt_init ({self.dt_init}). "
                "Decrease dt_min or increase dt_init."
            )
        if float(self.dt_max) < float(self.dt_init):
            raise ValueError(
                f"FIRE dt_max ({self.dt_max}) must be >= dt_init ({self.dt_init}). "
                "Increase dt_max or decrease dt_init."
            )
        if float(self.f_inc) <= 1.0:
            raise ValueError(
                f"FIRE f_inc must be > 1.0, got {self.f_inc} (recommended: 1.1)."
            )
        if not (0.0 < float(self.f_dec) < 1.0):
            raise ValueError(
                f"FIRE f_dec must lie in (0, 1), got {self.f_dec} (recommended: 0.5)."
            )
        if not (0.0 < float(self.alpha_start) < 1.0):
            raise ValueError(
                f"FIRE alpha_start must lie in (0, 1), got {self.alpha_start} "
                "(recommended: 0.25 for FIRE 2.0)."
            )
        if not (0.0 < float(self.f_alpha) <= 1.0):
            raise ValueError(
                f"FIRE f_alpha must lie in (0, 1], got {self.f_alpha} (recommended: 0.99)."
            )
        if int(self.n_delay) < 0:
            raise ValueError(f"FIRE n_delay must be >= 0, got {self.n_delay}.")
        if int(self.n_neg_max) < 1:
            raise ValueError(f"FIRE n_neg_max must be >= 1, got {self.n_neg_max}.")
        if self.max_step is not None and float(self.max_step) <= 0.0:
            raise ValueError(
                f"FIRE max_step must be None or > 0, got {self.max_step}."
            )
        if int(self.preconditioner_refresh_every) < 0:
            raise ValueError(
                f"FIRE preconditioner_refresh_every must be >= 0, got "
                f"{self.preconditioner_refresh_every}."
            )


def _apply_prec_object(prec_obj: Any, x: jax.Array) -> jax.Array:
    """Apply a preconditioner object, callable, or 1D inverse-diagonal array to ``x``."""
    if prec_obj is None:
        return x
    if hasattr(prec_obj, "apply"):
        return prec_obj.apply(x)
    if callable(prec_obj):
        return prec_obj(x)
    if isinstance(prec_obj, (jax.Array, np.ndarray)):
        arr = jnp.asarray(prec_obj, dtype=x.dtype)
        if arr.ndim == 1 and arr.shape == x.shape:
            return arr * x
        raise TypeError(
            f"Array preconditioner for FIRE must be a 1D inverse-diagonal of shape "
            f"{x.shape}, got shape {arr.shape}. For dense/block preconditioners, wrap "
            "them in BlockJacobiPreconditioner or pass a callable r -> P(r)."
        )
    raise TypeError(
        f"Unsupported FIRE preconditioner of type {type(prec_obj).__name__}. "
        "Expected None, a preconditioner with .apply(r), a callable r -> z, or a "
        "1D inverse-diagonal array."
    )


def _is_jax_pytree_carry(obj: Any) -> bool:
    """Return True if ``obj`` can be safely stored in a ``jax.lax.while_loop`` carry."""
    if obj is None or isinstance(obj, IdentityPreconditioner):
        return True
    if callable(obj) and not hasattr(obj, "tree_flatten"):
        return False
    leaves = jax.tree_util.tree_leaves(obj)
    if not leaves:
        return hasattr(obj, "tree_flatten")
    return all(
        isinstance(leaf, (jax.Array, np.ndarray, int, float, bool, np.number))
        for leaf in leaves
    )


def _fire_step_core(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    apply_P: Callable[[jax.Array], jax.Array],
    u: jax.Array,
    r: jax.Array,
    curr_norm: jax.Array,
    v: jax.Array,
    q: jax.Array,
    dt: jax.Array,
    alpha: jax.Array,
    n_pos: jax.Array,
    n_neg: jax.Array,
    params: Any,
    tol: jax.Array,
    config: FIRESolverConfig,
    use_cond: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Execute one metric-consistent FIRE 2.0 semi-implicit Euler step."""
    dtype = u.dtype
    eps = jnp.asarray(1e-30 if dtype == jnp.float64 else 1e-20, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    f_vec = -r
    g_vec = apply_P(f_vec)
    g_norm2 = jnp.dot(g_vec, f_vec)  # F^T P F > 0 for SPD P and F != 0

    # Non-SPD or non-finite preconditioner check (fail-fast rather than silently diverging).
    bad_prec = (~jnp.isfinite(g_norm2)) | ((curr_norm > tol) & (g_norm2 <= zero))

    # 1. Semi-implicit Euler momentum/velocity kick preserving v = P q.
    q_a = q + dt * f_vec
    v_a = v + dt * g_vec

    # 2. Metric-consistent velocity steering in the M = P^{-1} inner product.
    v_norm2 = jnp.dot(v_a, q_a)  # v_a^T M v_a >= 0
    valid_norms = (g_norm2 > eps) & (v_norm2 > zero) & jnp.isfinite(v_norm2) & (~bad_prec)
    safe_g = jnp.where(valid_norms, g_norm2, one)
    safe_v = jnp.where(valid_norms, v_norm2, zero)
    beta = jnp.where(valid_norms, alpha * jnp.sqrt(safe_v / safe_g), zero)

    one_minus_alpha = one - alpha
    q_b = one_minus_alpha * q_a + beta * f_vec
    v_b = one_minus_alpha * v_a + beta * g_vec

    # 3. Position increment with optional max_step infinity-norm cap (preserving v = P q).
    du = dt * v_b
    if config.max_step is not None:
        max_step_val = jnp.asarray(config.max_step, dtype=dtype)
        du_inf = jnp.max(jnp.abs(du))
        scale = jnp.where(
            du_inf > max_step_val,
            max_step_val / jnp.maximum(du_inf, eps),
            one,
        )
        du = scale * du
        v_b = scale * v_b
        q_b = scale * q_b

    # 4. Evaluate trial position and exact mechanical power P_new = -R(u_tr) . v_b.
    u_tr = u + du
    r_tr = residual_fn(u_tr, params)
    n_tr = jnp.linalg.norm(r_tr)
    power = -jnp.dot(r_tr, v_b)

    trial_ok = (
        (~bad_prec)
        & jnp.isfinite(n_tr)
        & jnp.isfinite(power)
        & jnp.all(jnp.isfinite(u_tr))
    )
    converged_on_trial = trial_ok & (n_tr <= tol)
    downhill = trial_ok & ((power > zero) | converged_on_trial)

    # 5. Accept downhill step OR apply FIRE 2.0 half-step backtrack + brake on uphill/NaN.
    if config.stepback:
        need_stepback = (~downhill) & trial_ok

        def _do_stepback(_: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            u_bk = u + half * du
            r_bk = residual_fn(u_bk, params)
            n_bk = jnp.linalg.norm(r_bk)
            # Only take half-step if it stays finite and does not blow up past curr_norm;
            # otherwise revert fully to u so severe stiffness jumps / oversized dt_init
            # cannot cause exponential divergence.
            bk_ok = (
                jnp.isfinite(n_bk)
                & jnp.all(jnp.isfinite(u_bk))
                & (n_bk <= curr_norm)
            )
            return (
                jnp.where(bk_ok, u_bk, u),
                jnp.where(bk_ok, r_bk, r),
                jnp.where(bk_ok, n_bk, curr_norm),
            )

        def _no_stepback(_: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            return (
                jnp.where(downhill, u_tr, u),
                jnp.where(downhill, r_tr, r),
                jnp.where(downhill, n_tr, curr_norm),
            )

        if use_cond:
            u_next, r_next, norm_next = jax.lax.cond(
                need_stepback, _do_stepback, _no_stepback, operand=None
            )
        else:
            if bool(need_stepback):
                u_next, r_next, norm_next = _do_stepback(None)
            else:
                u_next, r_next, norm_next = _no_stepback(None)
    else:
        u_next = jnp.where(trial_ok, u_tr, u)
        r_next = jnp.where(trial_ok, r_tr, r)
        norm_next = jnp.where(trial_ok, n_tr, curr_norm)

    # 6. Update velocity, momentum, timestep dt, and steering alpha.
    zeros_u = jnp.zeros_like(u)
    v_next = jnp.where(downhill, v_b, zeros_u)
    q_next = jnp.where(downhill, q_b, zeros_u)

    n_pos_inc = n_pos + jnp.asarray(1, dtype=jnp.int32)
    n_neg_inc = n_neg + jnp.asarray(1, dtype=jnp.int32)
    n_pos_next = jnp.where(downhill, n_pos_inc, jnp.asarray(0, dtype=jnp.int32))
    n_neg_next = jnp.where(downhill, jnp.asarray(0, dtype=jnp.int32), n_neg_inc)

    accel = downhill & (n_pos_inc > jnp.asarray(config.n_delay, dtype=jnp.int32))
    dt_max_a = jnp.asarray(config.dt_max, dtype=dtype)
    dt_min_a = jnp.asarray(config.dt_min, dtype=dtype)
    dt_up = jnp.minimum(dt * jnp.asarray(config.f_inc, dtype=dtype), dt_max_a)
    dt_dn = jnp.maximum(dt * jnp.asarray(config.f_dec, dtype=dtype), dt_min_a)
    dt_next = jnp.where(downhill, jnp.where(accel, dt_up, dt), dt_dn)

    alpha_up = alpha * jnp.asarray(config.f_alpha, dtype=dtype)
    alpha_reset = jnp.asarray(config.alpha_start, dtype=dtype)
    alpha_next = jnp.where(downhill, jnp.where(accel, alpha_up, alpha), alpha_reset)

    stalled_nan = (~trial_ok) & (dt <= dt_min_a)
    too_many_neg = n_neg_next >= jnp.asarray(config.n_neg_max, dtype=jnp.int32)
    failed = bad_prec | stalled_nan | too_many_neg

    return (
        u_next,
        r_next,
        norm_next,
        v_next,
        q_next,
        dt_next,
        alpha_next,
        n_pos_next,
        n_neg_next,
        failed,
    )


def _fire_primal_while_loop(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any,
    config: FIRESolverConfig,
    *,
    static_prec: Any = None,
    preconditioner_fn: Callable[[jax.Array, Any], Any] | None = None,
    prec_init: Any = None,
    carry_prec: bool = False,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """100% JAX-traceable GPU FIRE 2.0 loop via ``jax.lax.while_loop``."""
    dtype = u0.dtype
    r0 = residual_fn(u0, params)
    init_norm = jnp.linalg.norm(r0)
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * init_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )

    zeros_u = jnp.zeros_like(u0)
    dt0 = jnp.asarray(config.dt_init, dtype=dtype)
    alpha0 = jnp.asarray(config.alpha_start, dtype=dtype)
    i0 = jnp.asarray(0, dtype=jnp.int32)
    refresh = int(config.preconditioner_refresh_every)

    if preconditioner_fn is not None and refresh == 0:
        static_apply = lambda x: _apply_prec_object(prec_init, x)
    elif preconditioner_fn is None:
        static_apply = lambda x: _apply_prec_object(static_prec, x)
    else:
        static_apply = None

    init_state = (
        u0,
        r0,
        init_norm,
        zeros_u,
        zeros_u,
        dt0,
        alpha0,
        i0,
        i0,
        i0,
        jnp.asarray(False),
        prec_init if carry_prec else None,
    )

    def cond_fn(state):
        _, _, curr_norm, _, _, _, _, _, _, it, failed, _ = state
        return (
            (it < config.max_iter)
            & (curr_norm > tol)
            & jnp.isfinite(curr_norm)
            & (~failed)
        )

    def body_fn(state):
        u, r, curr_norm, v, q, dt, alpha, n_pos, n_neg, it, _, prec_cur = state

        if carry_prec:
            assert preconditioner_fn is not None
            do_refresh = (it > 0) & ((it % refresh) == 0)

            def _refresh_fn(_: Any):
                p_new = preconditioner_fn(u, params)
                v_new = _apply_prec_object(p_new, q)
                return p_new, v_new

            def _keep_fn(_: Any):
                return prec_cur, v

            prec_eff, v_eff = jax.lax.cond(do_refresh, _refresh_fn, _keep_fn, operand=None)
            apply_P = lambda x: _apply_prec_object(prec_eff, x)
        elif preconditioner_fn is not None and refresh == 1:
            prec_obj = preconditioner_fn(u, params)
            prec_eff = prec_cur
            apply_P = lambda x: _apply_prec_object(prec_obj, x)
            v_eff = jax.lax.cond(it > 0, lambda _: apply_P(q), lambda _: v, operand=None)
        else:
            assert static_apply is not None
            prec_eff = prec_cur
            v_eff = v
            apply_P = static_apply

        (
            u_next,
            r_next,
            norm_next,
            v_next,
            q_next,
            dt_next,
            alpha_next,
            n_pos_next,
            n_neg_next,
            failed,
        ) = _fire_step_core(
            residual_fn,
            apply_P,
            u,
            r,
            curr_norm,
            v_eff,
            q,
            dt,
            alpha,
            n_pos,
            n_neg,
            params,
            tol,
            config,
            use_cond=True,
        )
        return (
            u_next,
            r_next,
            norm_next,
            v_next,
            q_next,
            dt_next,
            alpha_next,
            n_pos_next,
            n_neg_next,
            it + jnp.asarray(1, dtype=jnp.int32),
            failed,
            prec_eff,
        )

    u_star, _, final_norm, _, _, _, _, _, _, iters, failed, _ = jax.lax.while_loop(
        cond_fn, body_fn, init_state
    )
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


def _fire_primal_eager(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any,
    config: FIRESolverConfig,
    *,
    preconditioner_fn: Callable[[jax.Array, Any], Any],
    prec_init: Any,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Eager FIRE 2.0 loop supporting host-built / non-PyTree periodic preconditioners."""
    dtype = u0.dtype
    u = u0
    r = residual_fn(u, params)
    curr_norm = jnp.linalg.norm(r)
    init_norm = curr_norm
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * init_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )

    v = jnp.zeros_like(u)
    q = jnp.zeros_like(u)
    dt = jnp.asarray(config.dt_init, dtype=dtype)
    alpha = jnp.asarray(config.alpha_start, dtype=dtype)
    n_pos = jnp.asarray(0, dtype=jnp.int32)
    n_neg = jnp.asarray(0, dtype=jnp.int32)
    refresh = int(config.preconditioner_refresh_every)

    prec_cur = prec_init
    apply_P = lambda x: _apply_prec_object(prec_cur, x)

    it = 0
    failed = not bool(jnp.isfinite(curr_norm))

    while (it < config.max_iter) and (float(curr_norm) > float(tol)) and (not failed):
        if refresh > 0 and it > 0 and (it % refresh == 0):
            prec_cur = preconditioner_fn(u, params)
            apply_P = lambda x: _apply_prec_object(prec_cur, x)
            v = apply_P(q)

        (
            u,
            r,
            curr_norm,
            v,
            q,
            dt,
            alpha,
            n_pos,
            n_neg,
            step_failed,
        ) = _fire_step_core(
            residual_fn,
            apply_P,
            u,
            r,
            curr_norm,
            v,
            q,
            dt,
            alpha,
            n_pos,
            n_neg,
            params,
            tol,
            config,
            use_cond=False,
        )
        failed = bool(step_failed)
        it += 1

    rel_res = curr_norm / jnp.maximum(init_norm, jnp.asarray(1e-30, dtype=dtype))
    converged = (curr_norm <= tol) & jnp.isfinite(curr_norm) & jnp.asarray(not failed)
    info = NonlinearSolveInfo(
        iterations=jnp.asarray(it, dtype=jnp.int32),
        residual_norm=curr_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=jnp.asarray(0, dtype=jnp.int32),
    )
    return u, info


def fire_solve(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    u0: jax.Array,
    params: Any = None,
    config: FIRESolverConfig | None = None,
    *,
    preconditioner: Any = None,
    preconditioner_fn: Callable[[jax.Array, Any], Any] | None = None,
    adjoint_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]] | None = None,
    adjoint_preconditioner_fn: Callable[..., Any] | None = None,
    symmetric: bool = True,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Solve nonlinear system ``R(u, params) = 0`` via Preconditioned FIRE 2.0.

    Matrix-free pseudo-transient solver suited to non-convex mechanics, slack-to-taut
    trusses, buckling/crimping 3D beams, active-set contact, softening damage, and
    warm-starting ``newton_solve``.

    Differentiable with respect to ``params`` under BOTH ``jax.jacfwd`` and
    ``jax.grad`` via the exact Implicit Function Theorem (``@jax.custom_jvp`` +
    ``jax.lax.custom_linear_solve``) at the converged root ``u*`` without unrolling
    FIRE iterations.

    Parameters
    ----------
    residual_fn : callable
        Residual map ``(u, params) -> R(u, params)`` of shape ``(n_dofs,)``.
        Force is taken as ``F = -R(u, params)``.
    u0 : jax.Array
        Initial guess of shape ``(n_dofs,)``.
    params : Any, optional
        JAX pytree of model parameters (differentiable).
    config : FIRESolverConfig, optional
        FIRE 2.0 hyperparameters, tolerances, step cap, and refresh cadence.
    preconditioner : Preconditioner | callable | jax.Array | None, optional
        Static SPD inverse-mass preconditioner ``P`` (e.g. ``JacobiPreconditioner``,
        ``BlockJacobiPreconditioner``, callable ``r -> z``, or 1D inverse diagonal).
        Mutually exclusive with ``preconditioner_fn``.
    preconditioner_fn : callable, optional
        State-dependent SPD preconditioner factory ``(u, params) -> P``. Evaluated at
        ``u0`` and refreshed every ``config.preconditioner_refresh_every`` steps
        (when ``> 0``). For traced ``@jax.jit`` refreshes with ``refresh > 1``,
        ``P`` must be a JAX PyTree (e.g. ``JacobiPreconditioner``,
        ``BlockJacobiPreconditioner``, or a 1D ``jax.Array``).
    adjoint_solve_fn : callable, optional
        Optional tangent linear solver ``(u_star, params, rhs, *, transpose=False) ->
        (du, LinearSolveInfo)`` used during IFT differentiation. If omitted, IFT solves
        ``J_u(u*, p) du = -J_p(u*, p) dp`` matrix-free using CG (when ``symmetric=True``
        and ``config.linear.method == "cg"``) or restarted GMRES.
    adjoint_preconditioner_fn : callable, optional
        Optional preconditioner factory ``(u_star, params, *, transpose=False) -> M``
        for the matrix-free IFT Krylov solve when ``adjoint_solve_fn`` is omitted.
        Defaults to reusing ``preconditioner`` or ``preconditioner_fn(u_star, params)``.
    symmetric : bool, default True
        Whether the exact tangent Jacobian ``J_u = dR/du`` at ``u*`` is symmetric.

    Returns
    -------
    tuple[jax.Array, NonlinearSolveInfo]
        Converged root ``u_star`` and solve diagnostics.
    """
    if preconditioner is not None and preconditioner_fn is not None:
        raise ValueError(
            "Specify either `preconditioner` (static) or `preconditioner_fn` "
            "(state-dependent), not both."
        )

    cfg = FIRESolverConfig() if config is None else config
    u0_arr = jnp.asarray(u0)
    if u0_arr.ndim != 1:
        raise ValueError(
            f"FIRE u0 must be a 1D vector of shape (n_dofs,), got shape {u0_arr.shape}. "
            "Flatten nodal fields before calling fire_solve."
        )

    has_adj_transpose = (
        _accepts_transpose_kwarg(adjoint_solve_fn) if adjoint_solve_fn is not None else False
    )

    @jax.custom_jvp
    def _solve_root(p_in, u0_in):
        traced = _is_traced(p_in, u0_in)
        refresh = int(cfg.preconditioner_refresh_every)

        if preconditioner_fn is None:
            return _fire_primal_while_loop(
                residual_fn,
                u0_in,
                p_in,
                cfg,
                static_prec=preconditioner,
            )

        # Evaluate initial preconditioner at u0 (stopped from AD gradients since P only
        # scales the primal trajectory, while IFT handles exact differentiation at u*).
        u0_stop = jax.lax.stop_gradient(u0_in)
        p_stop = jax.lax.stop_gradient(p_in)
        prec0 = preconditioner_fn(u0_stop, p_stop)

        if refresh == 0:
            return _fire_primal_while_loop(
                residual_fn,
                u0_in,
                p_in,
                cfg,
                preconditioner_fn=preconditioner_fn,
                prec_init=prec0,
                carry_prec=False,
            )

        if refresh == 1:
            return _fire_primal_while_loop(
                residual_fn,
                u0_in,
                p_in,
                cfg,
                preconditioner_fn=preconditioner_fn,
                prec_init=None,
                carry_prec=False,
            )

        if _is_jax_pytree_carry(prec0):
            return _fire_primal_while_loop(
                residual_fn,
                u0_in,
                p_in,
                cfg,
                preconditioner_fn=preconditioner_fn,
                prec_init=prec0,
                carry_prec=True,
            )

        if traced:
            raise TypeError(
                f"Traced fire_solve with preconditioner_refresh_every={refresh} > 1 "
                f"requires preconditioner_fn to return a JAX PyTree (such as "
                f"JacobiPreconditioner, BlockJacobiPreconditioner, or a 1D jax.Array), "
                f"got {type(prec0).__name__}. Either return a PyTree preconditioner, "
                "set preconditioner_refresh_every=0 (static from u0), or set "
                "preconditioner_refresh_every=1."
            )

        return _fire_primal_eager(
            residual_fn,
            u0_in,
            p_in,
            cfg,
            preconditioner_fn=preconditioner_fn,
            prec_init=prec0,
        )

    @_solve_root.defjvp
    def _solve_root_jvp(primals, tangents):
        p_in, u0_in = primals
        p_dot, _ = tangents
        u_star, info = _solve_root(p_in, u0_in)

        # Exact Implicit Function Theorem: J_u(u*, p) u_dot = - (dR/dp) p_dot.
        _, r_dot = jax.jvp(lambda p_: residual_fn(u_star, p_), (p_in,), (p_dot,))
        rhs_dot = -r_dot

        def J_matvec(v: jax.Array) -> jax.Array:
            return jax.jvp(lambda u_: residual_fn(u_, p_in), (u_star,), (v,))[1]

        if adjoint_solve_fn is not None:
            def lin_solve(_mv: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                du, _ = _call_tangent_solve(
                    adjoint_solve_fn,
                    u_star,
                    p_in,
                    rhs,
                    transpose=False,
                    has_transpose_kwarg=has_adj_transpose,
                )
                return du

            def trans_solve(_mv_T: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
                du, _ = _call_tangent_solve(
                    adjoint_solve_fn,
                    u_star,
                    p_in,
                    rhs,
                    transpose=not symmetric,
                    has_transpose_kwarg=has_adj_transpose,
                )
                return du
        else:
            if adjoint_preconditioner_fn is not None:
                M_fwd_obj = adjoint_preconditioner_fn(u_star, p_in, transpose=False)
                M_T_obj = (
                    M_fwd_obj
                    if symmetric
                    else adjoint_preconditioner_fn(u_star, p_in, transpose=True)
                )
                apply_M_fwd = lambda x: _apply_prec_object(M_fwd_obj, x)
                apply_M_T = lambda x: _apply_prec_object(M_T_obj, x)
            elif preconditioner_fn is not None:
                M_obj = preconditioner_fn(
                    jax.lax.stop_gradient(u_star), jax.lax.stop_gradient(p_in)
                )
                apply_M_fwd = lambda x: _apply_prec_object(M_obj, x)
                apply_M_T = (
                    apply_M_fwd
                    if symmetric
                    else _as_transpose_apply_fn(apply_M_fwd, u_star)
                )
            elif preconditioner is not None:
                apply_M_fwd = lambda x: _apply_prec_object(preconditioner, x)
                apply_M_T = (
                    apply_M_fwd
                    if symmetric
                    else _as_transpose_apply_fn(
                        preconditioner if hasattr(preconditioner, "apply") else apply_M_fwd,
                        u_star,
                    )
                )
            else:
                apply_M_fwd = _as_apply_fn(None)
                apply_M_T = apply_M_fwd

            lin_cfg = cfg.linear
            use_cg = symmetric and (lin_cfg.method == "cg")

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
            transpose_solve=None if symmetric else trans_solve,
            symmetric=symmetric,
        )

        info_dot = jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jax.dtypes.float0)
            if not jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact)
            else jnp.zeros_like(x),
            info,
        )
        return (u_star, info), (u_dot, info_dot)

    return _solve_root(params, u0_arr)
