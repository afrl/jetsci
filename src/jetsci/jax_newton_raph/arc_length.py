"""Arc-length continuation solver (Crisfield spherical/cylindrical & Riks hyperplane)
with bordered block elimination and exact IFT differentiation.

Traces load-parameterized nonlinear equilibrium paths

    R(u, lam, params) = 0,    u in R^N,  lam in R

cleanly across **limit points (snap-through buckling)**, **snap-back turns**, and
**softening/cohesive/damage post-peak branches** where load-controlled Newton-Raphson
fails because the tangent stiffness ``K = dR/du`` becomes singular or indefinite.

Each predictor-corrector step augments equilibrium with the scalar arc-length
constraint

    g(du, dlam; ds) = ||du||_2^2 + psi^2 * dlam^2 - ds^2 = 0

and solves the bordered ``(N+1) x (N+1)`` Newton system via exact block elimination
(Sherman-Morrison), reusing the caller's existing ``tangent_solve_fn`` for ``K``
without assembling an augmented matrix.

Under ``jax.jacfwd`` and ``jax.grad``, ``arc_length_step`` differentiates exactly
through the bordered equilibrium + arc-length system via ``@jax.custom_jvp`` +
``jax.lax.custom_linear_solve`` in ``O(1)`` memory without unrolling Newton steps.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..jax_linear.krylov import LinearSolveInfo, LinearSolverConfig, _is_traced


@dataclass(frozen=True)
class ArcLengthConfig:
    """Configuration for Crisfield / Riks arc-length continuation."""

    method: str = "crisfield"
    psi: float = 0.0
    max_iter: int = 25
    rtol: float = 1e-9
    atol: float = 1e-10
    constraint_rtol: float = 1e-6
    desired_iter: int = 5
    ds_min: float = 1e-6
    ds_max: float = 1.0
    ds_growth_max: float = 1.5
    cutback_factor: float = 0.5
    max_cutbacks: int = 10
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)

    def __post_init__(self) -> None:
        method_norm = self.method.lower()
        if method_norm not in ("crisfield", "riks"):
            raise ValueError(
                f"ArcLengthConfig method must be 'crisfield' or 'riks', got {self.method!r}."
            )
        if float(self.psi) < 0.0:
            raise ValueError(f"ArcLengthConfig psi must be >= 0, got {self.psi}.")
        if int(self.max_iter) < 1:
            raise ValueError(
                f"ArcLengthConfig max_iter must be >= 1, got {self.max_iter}."
            )
        if float(self.rtol) < 0.0:
            raise ValueError(f"ArcLengthConfig rtol must be >= 0, got {self.rtol}.")
        if float(self.atol) < 0.0:
            raise ValueError(f"ArcLengthConfig atol must be >= 0, got {self.atol}.")
        if float(self.constraint_rtol) <= 0.0:
            raise ValueError(
                f"ArcLengthConfig constraint_rtol must be > 0, got {self.constraint_rtol}."
            )
        if int(self.desired_iter) < 1:
            raise ValueError(
                f"ArcLengthConfig desired_iter must be >= 1, got {self.desired_iter}."
            )
        if float(self.ds_min) <= 0.0:
            raise ValueError(f"ArcLengthConfig ds_min must be > 0, got {self.ds_min}.")
        if float(self.ds_max) < float(self.ds_min):
            raise ValueError(
                f"ArcLengthConfig ds_max ({self.ds_max}) must be >= ds_min ({self.ds_min})."
            )
        if float(self.ds_growth_max) < 1.0:
            raise ValueError(
                f"ArcLengthConfig ds_growth_max must be >= 1.0, got {self.ds_growth_max}."
            )
        if not (0.0 < float(self.cutback_factor) < 1.0):
            raise ValueError(
                "ArcLengthConfig cutback_factor must lie in (0, 1), "
                f"got {self.cutback_factor}."
            )
        if int(self.max_cutbacks) < 0:
            raise ValueError(
                f"ArcLengthConfig max_cutbacks must be >= 0, got {self.max_cutbacks}."
            )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ArcLengthStepInfo:
    """Diagnostic metadata returned by a single :func:`arc_length_step`."""

    iterations: int | jax.Array
    residual_norm: float | jax.Array
    relative_residual: float | jax.Array
    converged: bool | jax.Array
    total_linear_iterations: int | jax.Array
    step_length: float | jax.Array
    direction_sign: float | jax.Array

    def tree_flatten(self):
        children = (
            self.iterations,
            self.residual_norm,
            self.relative_residual,
            self.converged,
            self.total_linear_iterations,
            self.step_length,
            self.direction_sign,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@dataclass(frozen=True)
class ArcLengthPath:
    """Result container returned by :func:`arc_length_solve`."""

    u_history: jax.Array
    lam_history: jax.Array
    step_infos: tuple[ArcLengthStepInfo, ...]
    converged: bool
    stopped_reason: str


def _accepts_transpose_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "transpose":
            return True
    return False


def _call_arc_tangent_solve(
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u: jax.Array,
    lam: jax.Array,
    params: Any,
    rhs: jax.Array,
    *,
    transpose: bool,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, LinearSolveInfo]:
    if has_transpose_kwarg:
        return tangent_solve_fn(u, lam, params, rhs, transpose=transpose)
    if transpose:
        raise TypeError(
            "Non-symmetric reverse-mode AD through arc_length_step requires "
            "tangent_solve_fn to accept keyword argument `transpose: bool = False`."
        )
    return tangent_solve_fn(u, lam, params, rhs)


def _arc_length_step_primal(
    residual_fn: Callable[[jax.Array, jax.Array, Any], jax.Array],
    q_fn: Callable[[jax.Array, jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u_prev: jax.Array,
    lam_prev: jax.Array,
    ds: jax.Array,
    params: Any,
    du_prev: jax.Array,
    dlam_prev: jax.Array,
    has_prev_step: jax.Array,
    config: ArcLengthConfig,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, jax.Array, ArcLengthStepInfo]:
    """100% JAX-traceable predictor-corrector arc-length step."""
    dtype = u_prev.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    psi_sq = jnp.asarray(config.psi * config.psi, dtype=dtype)
    ds_sq = ds * ds
    method_is_crisfield = config.method.lower() == "crisfield"

    # 1. Tangent predictor at (u_prev, lam_prev): K t_u = -q0
    q0 = q_fn(u_prev, lam_prev, params)
    t_u, lin_info0 = _call_arc_tangent_solve(
        tangent_solve_fn,
        jax.lax.stop_gradient(u_prev),
        jax.lax.stop_gradient(lam_prev),
        params,
        -q0,
        transpose=False,
        has_transpose_kwarg=has_transpose_kwarg,
    )
    total_lin0 = jnp.asarray(lin_info0.iterations, dtype=jnp.int32)

    t_norm = jnp.sqrt(jnp.dot(t_u, t_u) + psi_sq)
    pred_ok = jnp.isfinite(t_norm) & (t_norm > jnp.asarray(1e-30, dtype=dtype)) & jnp.all(jnp.isfinite(t_u))
    t_norm_safe = jnp.where(pred_ok, t_norm, one)

    dot_prev = jnp.dot(t_u, du_prev) + psi_sq * dlam_prev
    sign_from_prev = jnp.where(dot_prev >= zero, one, -one)
    sign_initial = jnp.where(dlam_prev < zero, -one, one)
    sign = jnp.where(has_prev_step, sign_from_prev, sign_initial)

    du0 = jnp.where(pred_ok, sign * ds * t_u / t_norm_safe, jnp.zeros_like(u_prev))
    dlam0 = jnp.where(pred_ok, sign * ds / t_norm_safe, zero)

    u_pred = u_prev + du0
    lam_pred = lam_prev + dlam0
    r_pred = residual_fn(u_pred, lam_pred, params)
    pred_res_norm = jnp.linalg.norm(r_pred)

    # Reference scale: predictor residual or incremental load scale ||q0|| * |dlam0|
    load_scale = jnp.linalg.norm(q0) * jnp.abs(dlam0)
    ref_norm = jnp.maximum(pred_res_norm, load_scale)
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * ref_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )
    constr_tol = jnp.maximum(
        jnp.asarray(config.constraint_rtol, dtype=dtype) * ds,
        jnp.asarray(1e-10, dtype=dtype),
    )

    step_len0 = jnp.sqrt(jnp.dot(du0, du0) + psi_sq * dlam0 * dlam0)
    constr_err0 = jnp.abs(step_len0 - ds)
    init_failed = (~pred_ok) | (~jnp.isfinite(pred_res_norm))

    init_state = (
        du0,
        dlam0,
        r_pred,
        pred_res_norm,
        constr_err0,
        jnp.asarray(0, dtype=jnp.int32),
        total_lin0,
        init_failed,
    )

    def cond_fn(state):
        _, _, _, res_norm, c_err, it, _, failed = state
        not_done = (res_norm > tol) | (c_err > constr_tol)
        return (it < config.max_iter) & not_done & jnp.isfinite(res_norm) & (~failed)

    def body_fn(state):
        du, dlam, r, res_norm, c_err, it, tot_lin, _ = state
        u_curr = u_prev + du
        lam_curr = lam_prev + dlam
        q_curr = q_fn(u_curr, lam_curr, params)

        du_r, info_r = _call_arc_tangent_solve(
            tangent_solve_fn,
            jax.lax.stop_gradient(u_curr),
            jax.lax.stop_gradient(lam_curr),
            params,
            -r,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        du_l, info_l = _call_arc_tangent_solve(
            tangent_solve_fn,
            jax.lax.stop_gradient(u_curr),
            jax.lax.stop_gradient(lam_curr),
            params,
            -q_curr,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        lin_added = jnp.asarray(info_r.iterations, dtype=jnp.int32) + jnp.asarray(
            info_l.iterations, dtype=jnp.int32
        )

        solves_finite = jnp.all(jnp.isfinite(du_r)) & jnp.all(jnp.isfinite(du_l))

        if method_is_crisfield:
            u_aux = du + du_r
            a_q = jnp.dot(du_l, du_l) + psi_sq
            b_q = jnp.dot(u_aux, du_l) + psi_sq * dlam
            c_q = jnp.dot(u_aux, u_aux) + psi_sq * dlam * dlam - ds_sq
            disc = b_q * b_q - a_q * c_q

            a_ok = jnp.isfinite(a_q) & (a_q > jnp.asarray(1e-30, dtype=dtype))
            a_safe = jnp.where(a_ok, a_q, one)
            has_real_roots = a_ok & (disc >= zero)
            sqrt_disc = jnp.sqrt(jnp.where(has_real_roots, disc, zero))

            ddlam_1 = (-b_q + sqrt_disc) / a_safe
            ddlam_2 = (-b_q - sqrt_disc) / a_safe

            # Crisfield angle criterion: pick root maximizing inner product with current (du, dlam)
            du_1 = u_aux + ddlam_1 * du_l
            du_2 = u_aux + ddlam_2 * du_l
            cos_1 = jnp.dot(du, du_1) + psi_sq * dlam * (dlam + ddlam_1)
            cos_2 = jnp.dot(du, du_2) + psi_sq * dlam * (dlam + ddlam_2)
            ddlam_real = jnp.where(cos_1 >= cos_2, ddlam_1, ddlam_2)

            # Closest approach to sphere when discriminant < 0
            ddlam_closest = -b_q / a_safe
            ddlam = jnp.where(has_real_roots, ddlam_real, ddlam_closest)
            root_ok = a_ok & jnp.isfinite(ddlam)
        else:
            # Riks / Ramm updated normal hyperplane with exact spherical constraint restoration
            g_val = jnp.dot(du, du) + psi_sq * dlam * dlam - ds_sq
            denom = jnp.dot(du, du_l) + psi_sq * dlam
            denom_ok = jnp.isfinite(denom) & (jnp.abs(denom) > jnp.asarray(1e-30, dtype=dtype))
            denom_safe = jnp.where(denom_ok, denom, one)
            ddlam = -(jnp.dot(du, du_r) + jnp.asarray(0.5, dtype=dtype) * g_val) / denom_safe
            root_ok = denom_ok & jnp.isfinite(ddlam)

        ddu = du_r + ddlam * du_l
        du_cand = du + ddu
        dlam_cand = dlam + ddlam
        u_cand = u_prev + du_cand
        lam_cand = lam_prev + dlam_cand
        r_cand = residual_fn(u_cand, lam_cand, params)
        res_norm_cand = jnp.linalg.norm(r_cand)
        step_len_cand = jnp.sqrt(jnp.dot(du_cand, du_cand) + psi_sq * dlam_cand * dlam_cand)
        c_err_cand = jnp.abs(step_len_cand - ds)

        step_ok = (
            solves_finite
            & root_ok
            & jnp.isfinite(res_norm_cand)
            & jnp.all(jnp.isfinite(du_cand))
            & jnp.isfinite(dlam_cand)
        )

        return (
            jnp.where(step_ok, du_cand, du),
            jnp.where(step_ok, dlam_cand, dlam),
            jnp.where(step_ok, r_cand, r),
            jnp.where(step_ok, res_norm_cand, res_norm),
            jnp.where(step_ok, c_err_cand, c_err),
            it + jnp.asarray(1, dtype=jnp.int32),
            tot_lin + lin_added,
            ~step_ok,
        )

    du_f, dlam_f, _, final_norm, final_c_err, iters, total_lin, failed = jax.lax.while_loop(
        cond_fn, body_fn, init_state
    )

    u_star = u_prev + du_f
    lam_star = lam_prev + dlam_f
    step_len_f = jnp.sqrt(jnp.dot(du_f, du_f) + psi_sq * dlam_f * dlam_f)
    rel_res = final_norm / jnp.maximum(ref_norm, jnp.asarray(1e-30, dtype=dtype))
    converged = (
        (final_norm <= tol)
        & (final_c_err <= constr_tol)
        & jnp.isfinite(final_norm)
        & (~failed)
    )
    info = ArcLengthStepInfo(
        iterations=iters,
        residual_norm=final_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=total_lin,
        step_length=step_len_f,
        direction_sign=sign,
    )
    return u_star, lam_star, info


def arc_length_step(
    residual_fn: Callable[[jax.Array, jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u_prev: jax.Array,
    lam_prev: float | jax.Array,
    ds: float | jax.Array,
    params: Any = None,
    config: ArcLengthConfig | None = None,
    *,
    du_prev: jax.Array | None = None,
    dlam_prev: float | jax.Array | None = None,
    load_tangent_fn: Callable[[jax.Array, jax.Array, Any], jax.Array] | None = None,
    symmetric: bool = False,
) -> tuple[jax.Array, jax.Array, ArcLengthStepInfo]:
    """Advance one arc-length continuation step from ``(u_prev, lam_prev)``.

    Parameters
    ----------
    residual_fn:
        Equilibrium residual ``(u, lam, params) -> R`` of shape ``(N,)``.
    tangent_solve_fn:
        Linear solver ``(u, lam, params, rhs, *, transpose=False) -> (dx, LinearSolveInfo)``
        solving ``(dR/du) dx = rhs``.
    u_prev:
        Previous converged equilibrium displacement vector of shape ``(N,)``.
    lam_prev:
        Previous converged scalar load factor.
    ds:
        Positive target arc-length step size.
    params:
        Optional PyTree of problem parameters (differentiable under ``jax.jacfwd``
        and ``jax.grad``).
    config:
        Optional :class:`ArcLengthConfig`.
    du_prev, dlam_prev:
        Previous converged increments ``(u_prev - u_{prev-1}, lam_prev - lam_{prev-1})``
        used to orient the tangent predictor smoothly across limit points and turns.
        Omit on the initial step (starts in the ``+lam`` direction, or sign of
        ``dlam_prev`` if supplied).
    load_tangent_fn:
        Optional analytical ``(u, lam, params) -> dR/dlam``. Computed automatically
        via ``jax.jvp`` when omitted.
    symmetric:
        Set ``True`` if the tangent matrix ``dR/du`` is symmetric (allows reverse-mode
        AD without ``transpose=True`` on ``tangent_solve_fn``).

    Returns
    -------
    tuple[jax.Array, jax.Array, ArcLengthStepInfo]
        New equilibrium ``(u_next, lam_next, info)``.
    """
    cfg = ArcLengthConfig() if config is None else config
    u_prev = jnp.asarray(u_prev)
    if u_prev.ndim != 1:
        raise ValueError(
            f"arc_length_step expects a 1D vector u_prev of shape (N,), got shape {u_prev.shape}."
        )
    dtype = u_prev.dtype
    lam_prev_arr = jnp.asarray(lam_prev, dtype=dtype)
    if lam_prev_arr.ndim != 0:
        raise ValueError(
            f"arc_length_step expects scalar lam_prev, got shape {lam_prev_arr.shape}."
        )
    ds_arr = jnp.asarray(ds, dtype=dtype)
    if ds_arr.ndim != 0:
        raise ValueError(
            f"arc_length_step expects scalar ds, got shape {ds_arr.shape}."
        )
    if not _is_traced(ds_arr) and float(ds_arr) <= 0.0:
        raise ValueError(f"arc_length_step expects ds > 0, got {float(ds_arr)}.")

    has_prev_flag = du_prev is not None
    if du_prev is None:
        du_prev_arr = jnp.zeros_like(u_prev)
    else:
        du_prev_arr = jnp.asarray(du_prev, dtype=dtype)
        if du_prev_arr.shape != u_prev.shape:
            raise ValueError(
                f"du_prev shape {du_prev_arr.shape} must match u_prev shape {u_prev.shape}."
            )
    dlam_prev_arr = (
        jnp.asarray(1.0, dtype=dtype)
        if dlam_prev is None
        else jnp.asarray(dlam_prev, dtype=dtype)
    )

    has_transpose_kwarg = _accepts_transpose_kwarg(tangent_solve_fn)

    if load_tangent_fn is not None:
        q_fn = load_tangent_fn
    else:
        def q_fn(u_in: jax.Array, lam_in: jax.Array, p_in: Any) -> jax.Array:
            return jax.jvp(
                lambda l_: residual_fn(u_in, l_, p_in),
                (lam_in,),
                (jnp.ones_like(lam_in),),
            )[1]

    psi_sq_val = float(cfg.psi * cfg.psi)

    @jax.custom_jvp
    def _step_root(p_in, u_p, lam_p, ds_in, du_p, dlam_p):
        return _arc_length_step_primal(
            residual_fn,
            q_fn,
            tangent_solve_fn,
            u_p,
            lam_p,
            ds_in,
            p_in,
            du_p,
            dlam_p,
            jnp.asarray(has_prev_flag),
            cfg,
            has_transpose_kwarg,
        )

    @_step_root.defjvp
    def _step_root_jvp(primals, tangents):
        p_in, u_p, lam_p, ds_in, du_p, dlam_p = primals
        p_dot, u_p_dot, lam_p_dot, ds_dot, _, _ = tangents

        u_star, lam_star, info = _step_root(p_in, u_p, lam_p, ds_in, du_p, dlam_p)

        # Bordered IFT system at (u_star, lam_star):
        #   [ K      q    ] [ u_dot   ] = [ -(dR/dp) p_dot                              ]
        #   [ g_u^T  g_l  ] [ lam_dot ]   [ g_u . u_p_dot + g_l * lam_p_dot + 2*ds*ds_dot ]
        psi_sq = jnp.asarray(psi_sq_val, dtype=dtype)
        du_star = u_star - u_p
        dlam_star = lam_star - lam_p
        g_u = jnp.asarray(2.0, dtype=dtype) * du_star
        g_lam = jnp.asarray(2.0, dtype=dtype) * psi_sq * dlam_star
        q_star = q_fn(u_star, lam_star, p_in)

        _, r_p_dot = jax.jvp(lambda p_: residual_fn(u_star, lam_star, p_), (p_in,), (p_dot,))
        b_u = -r_p_dot
        b_lam = (
            jnp.dot(g_u, u_p_dot)
            + g_lam * lam_p_dot
            + jnp.asarray(2.0, dtype=dtype) * ds_in * ds_dot
        )

        b_vec = jnp.concatenate([b_u, b_lam[None]], axis=0)

        def bordered_matvec(v_vec: jax.Array) -> jax.Array:
            v_u = v_vec[:-1]
            v_lam = v_vec[-1]
            Ku = jax.jvp(
                lambda u_: residual_fn(u_, lam_star, p_in), (u_star,), (v_u,)
            )[1]
            top = Ku + q_star * v_lam
            bot = jnp.dot(g_u, v_u) + g_lam * v_lam
            return jnp.concatenate([top, bot[None]], axis=0)

        def bordered_solve(_mv, rhs_vec: jax.Array) -> jax.Array:
            rhs_u = rhs_vec[:-1]
            rhs_lam = rhs_vec[-1]
            y_u, _ = _call_arc_tangent_solve(
                tangent_solve_fn,
                u_star,
                lam_star,
                p_in,
                rhs_u,
                transpose=False,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            y_q, _ = _call_arc_tangent_solve(
                tangent_solve_fn,
                u_star,
                lam_star,
                p_in,
                q_star,
                transpose=False,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            schur = g_lam - jnp.dot(g_u, y_q)
            v_lam = (rhs_lam - jnp.dot(g_u, y_u)) / schur
            v_u = y_u - v_lam * y_q
            return jnp.concatenate([v_u, v_lam[None]], axis=0)

        def bordered_transpose_solve(_mv_T, rhs_vec: jax.Array) -> jax.Array:
            c_u = rhs_vec[:-1]
            c_lam = rhs_vec[-1]
            use_trans = not symmetric
            z_u, _ = _call_arc_tangent_solve(
                tangent_solve_fn,
                u_star,
                lam_star,
                p_in,
                c_u,
                transpose=use_trans,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            z_g, _ = _call_arc_tangent_solve(
                tangent_solve_fn,
                u_star,
                lam_star,
                p_in,
                g_u,
                transpose=use_trans,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            schur = g_lam - jnp.dot(q_star, z_g)
            w_lam = (c_lam - jnp.dot(q_star, z_u)) / schur
            w_u = z_u - w_lam * z_g
            return jnp.concatenate([w_u, w_lam[None]], axis=0)

        z_dot = jax.lax.custom_linear_solve(
            bordered_matvec,
            b_vec,
            solve=bordered_solve,
            transpose_solve=bordered_transpose_solve,
            symmetric=False,
        )
        u_dot = z_dot[:-1]
        lam_dot = z_dot[-1]

        info_dot = jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jax.dtypes.float0)
            if not jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact)
            else jnp.zeros_like(x),
            info,
        )
        return (u_star, lam_star, info), (u_dot, lam_dot, info_dot)

    return _step_root(params, u_prev, lam_prev_arr, ds_arr, du_prev_arr, dlam_prev_arr)


def arc_length_solve(
    residual_fn: Callable[[jax.Array, jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    lam0: float | jax.Array = 0.0,
    ds_init: float = 0.1,
    n_steps: int = 50,
    params: Any = None,
    config: ArcLengthConfig | None = None,
    *,
    lam_target: float | None = None,
    lam_min: float | None = None,
    initial_direction: float = 1.0,
    load_tangent_fn: Callable[[jax.Array, jax.Array, Any], jax.Array] | None = None,
    symmetric: bool = False,
    jit_step: bool = True,
) -> ArcLengthPath:
    """Trace an equilibrium path ``R(u, lam, params) = 0`` with adaptive arc-length control.

    Uses :func:`arc_length_step` (optionally JIT-compiled once for speed) with
    automatic Ramm/Crisfield step-size adaptation and step cutbacks on failed
    corrector iterations.
    """
    cfg = ArcLengthConfig() if config is None else config
    if int(n_steps) < 1:
        raise ValueError(f"arc_length_solve expects n_steps >= 1, got {n_steps}.")
    if float(ds_init) <= 0.0:
        raise ValueError(f"arc_length_solve expects ds_init > 0, got {ds_init}.")
    if float(initial_direction) == 0.0:
        raise ValueError("arc_length_solve initial_direction must be non-zero (+1 or -1).")

    u_curr = jnp.asarray(u0)
    if u_curr.ndim != 1:
        raise ValueError(
            f"arc_length_solve expects 1D u0 of shape (N,), got shape {u_curr.shape}."
        )
    dtype = u_curr.dtype
    lam_curr = jnp.asarray(lam0, dtype=dtype)
    ds = float(np.clip(ds_init, cfg.ds_min, cfg.ds_max))

    def _raw_step(u_p, lam_p, ds_val, du_p, dlam_p, has_prev_flag):
        # Wrap _arc_length_step_primal directly for fast repeated step execution
        has_tr = _accepts_transpose_kwarg(tangent_solve_fn)
        if load_tangent_fn is not None:
            q_fn = load_tangent_fn
        else:
            def q_fn(u_in: jax.Array, lam_in: jax.Array, p_in: Any) -> jax.Array:
                return jax.jvp(
                    lambda l_: residual_fn(u_in, l_, p_in),
                    (lam_in,),
                    (jnp.ones_like(lam_in),),
                )[1]
        return _arc_length_step_primal(
            residual_fn,
            q_fn,
            tangent_solve_fn,
            u_p,
            lam_p,
            ds_val,
            params,
            du_p,
            dlam_p,
            has_prev_flag,
            cfg,
            has_tr,
        )

    step_runner = jax.jit(_raw_step) if jit_step else _raw_step

    u_hist: list[jax.Array] = [u_curr]
    lam_hist: list[jax.Array] = [lam_curr]
    infos: list[ArcLengthStepInfo] = []

    du_prev = jnp.zeros_like(u_curr)
    dlam_prev = jnp.asarray(1.0 if initial_direction > 0.0 else -1.0, dtype=dtype)
    has_prev = jnp.asarray(False)

    stopped_reason = "max_steps"
    path_converged = True

    for _ in range(int(n_steps)):
        cutbacks = 0
        accepted = False
        while cutbacks <= cfg.max_cutbacks:
            u_next, lam_next, info = step_runner(
                u_curr,
                lam_curr,
                jnp.asarray(ds, dtype=dtype),
                du_prev,
                dlam_prev,
                has_prev,
            )
            if bool(info.converged):
                accepted = True
                break
            ds_next_cut = ds * cfg.cutback_factor
            cutbacks += 1
            if ds_next_cut < cfg.ds_min:
                break
            ds = ds_next_cut

        if not accepted:
            path_converged = False
            stopped_reason = "cutback_exhausted"
            break

        du_prev = u_next - u_curr
        dlam_prev = lam_next - lam_curr
        has_prev = jnp.asarray(True)
        u_curr = u_next
        lam_curr = lam_next

        u_hist.append(u_curr)
        lam_hist.append(lam_curr)
        infos.append(info)

        lam_val = float(lam_curr)
        if lam_target is not None and lam_val >= float(lam_target):
            stopped_reason = "lam_target"
            break
        if lam_min is not None and lam_val <= float(lam_min):
            stopped_reason = "lam_min"
            break

        # Adaptive Ramm/Crisfield step-size update
        n_it = max(int(info.iterations), 1)
        scale = min(cfg.ds_growth_max, float(np.sqrt(cfg.desired_iter / n_it)))
        ds = float(np.clip(ds * scale, cfg.ds_min, cfg.ds_max))

    return ArcLengthPath(
        u_history=jnp.stack(u_hist, axis=0),
        lam_history=jnp.stack(lam_hist, axis=0),
        step_infos=tuple(infos),
        converged=path_converged,
        stopped_reason=stopped_reason,
    )
