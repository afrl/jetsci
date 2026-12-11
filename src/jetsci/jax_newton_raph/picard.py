"""Picard (lagged-operator) fixed-point nonlinear solver with exact IFT autodiff.

Designed for problems whose discrete residual has the lagged-operator structure

    R_full(u, params) = R(u; phi(u, params), params) = 0

where freezing ``phi(u^{(k)})`` at outer iteration ``k`` produces a constant
linear operator ``K_frozen(u^{(k)}, params)`` throughout the inner Krylov or
direct solve, while preserving **exact** forward (``jax.jacfwd``) and reverse
(``jax.grad``) sensitivities via the Implicit Function Theorem at the converged
fixed point ``u*`` (capturing ``d(phi)/du*`` through matrix-free JVP/VJP
GMRES without unrolling Picard iterations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..jax_linear.krylov import (
    LinearSolveInfo,
    LinearSolverConfig,
    _as_apply_fn,
    _gmres_core,
    _is_traced,
)
from .newton import NonlinearSolveInfo, _accepts_transpose_kwarg, _call_tangent_solve


@dataclass(frozen=True)
class PicardSolverConfig:
    """Configuration for damped Picard (lagged-operator) nonlinear solves."""

    max_iter: int = 50
    rtol: float = 1e-9
    atol: float = 1e-10
    relaxation: float = 1.0
    backtracking: bool = True
    backtracking_max_steps: int = 8
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)

    def __post_init__(self) -> None:
        if not (0.0 < float(self.relaxation) <= 1.0):
            raise ValueError(
                f"Picard relaxation must lie in (0, 1], got {self.relaxation}."
            )
        if int(self.max_iter) < 1:
            raise ValueError(f"Picard max_iter must be >= 1, got {self.max_iter}.")


def _picard_primal_traced(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    lagged_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any,
    config: PicardSolverConfig,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """100% JAX-traceable Picard loop using ``jax.lax.while_loop``."""
    dtype = u0.dtype
    r0 = residual_fn(u0, params)
    init_norm = jnp.linalg.norm(r0)
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * init_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )
    omega0 = jnp.asarray(config.relaxation, dtype=dtype)
    max_bt = int(config.backtracking_max_steps)
    grow_tol = jnp.asarray(1.0 + 1e-12, dtype=dtype)

    init_state = (
        u0,
        r0,
        init_norm,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False),
    )

    def cond_fn(state):
        _, _, curr_norm, it, _, failed = state
        return (
            (it < config.max_iter)
            & (curr_norm > tol)
            & jnp.isfinite(curr_norm)
            & (~failed)
        )

    def body_fn(state):
        u, r, curr_norm, it, total_lin_it, _ = state
        # Freeze state u for the lagged operator so inner linear solver sees a constant matrix.
        u_lag = jax.lax.stop_gradient(u)
        du, lin_info = _call_tangent_solve(
            lagged_solve_fn,
            u_lag,
            params,
            -r,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        lin_it = jnp.asarray(lin_info.iterations, dtype=jnp.int32)

        u_tr0 = u + omega0 * du
        r_tr0 = residual_fn(u_tr0, params)
        n_tr0 = jnp.linalg.norm(r_tr0)

        if config.backtracking:
            def bt_cond(bt_state):
                _, _, _, trial_norm, bt_it = bt_state
                reject = (~jnp.isfinite(trial_norm)) | (
                    trial_norm > grow_tol * curr_norm
                )
                return reject & (bt_it < max_bt)

            def bt_body(bt_state):
                alpha, _, _, _, bt_it = bt_state
                alpha_next = jnp.asarray(0.5, dtype=dtype) * alpha
                u_next = u + alpha_next * du
                r_next = residual_fn(u_next, params)
                n_next = jnp.linalg.norm(r_next)
                return (
                    alpha_next,
                    u_next,
                    r_next,
                    n_next,
                    bt_it + jnp.asarray(1, dtype=jnp.int32),
                )

            _, u_tr, r_tr, n_tr, _ = jax.lax.while_loop(
                bt_cond,
                bt_body,
                (omega0, u_tr0, r_tr0, n_tr0, jnp.asarray(0, dtype=jnp.int32)),
            )
        else:
            u_tr, r_tr, n_tr = u_tr0, r_tr0, n_tr0

        step_ok = jnp.isfinite(n_tr) & jnp.all(jnp.isfinite(u_tr))
        u_next = jnp.where(step_ok, u_tr, u)
        r_next = jnp.where(step_ok, r_tr, r)
        norm_next = jnp.where(step_ok, n_tr, curr_norm)
        return (
            u_next,
            r_next,
            norm_next,
            it + jnp.asarray(1, dtype=jnp.int32),
            total_lin_it + lin_it,
            ~step_ok,
        )

    u_star, _, final_norm, iters, total_lin, failed = jax.lax.while_loop(
        cond_fn, body_fn, init_state
    )
    rel_res = final_norm / jnp.maximum(init_norm, jnp.asarray(1e-30, dtype=dtype))
    converged = (final_norm <= tol) & jnp.isfinite(final_norm) & (~failed)
    info = NonlinearSolveInfo(
        iterations=iters,
        residual_norm=final_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=total_lin,
    )
    return u_star, info


def _picard_primal_eager(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    lagged_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any,
    config: PicardSolverConfig,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Eager Picard loop supporting host-setup preconditioners per outer iteration."""
    dtype = u0.dtype
    u = u0
    r = residual_fn(u, params)
    init_norm = float(jnp.linalg.norm(r))
    curr_norm = init_norm
    tol = max(config.rtol * init_norm, config.atol)
    omega0 = float(config.relaxation)

    it = 0
    total_lin = 0
    failed = not np.isfinite(curr_norm)

    while (it < config.max_iter) and (curr_norm > tol) and (not failed):
        du, lin_info = _call_tangent_solve(
            lagged_solve_fn,
            u,
            params,
            -r,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        total_lin += int(lin_info.iterations)

        alpha = omega0
        u_tr = u + jnp.asarray(alpha, dtype=dtype) * du
        r_tr = residual_fn(u_tr, params)
        trial_norm = float(jnp.linalg.norm(r_tr))

        if config.backtracking:
            bt_it = 0
            while (
                (not np.isfinite(trial_norm))
                or (trial_norm > (1.0 + 1e-12) * curr_norm)
            ) and (bt_it < config.backtracking_max_steps):
                alpha *= 0.5
                bt_it += 1
                u_tr = u + jnp.asarray(alpha, dtype=dtype) * du
                r_tr = residual_fn(u_tr, params)
                trial_norm = float(jnp.linalg.norm(r_tr))

        if (not np.isfinite(trial_norm)) or (not bool(jnp.all(jnp.isfinite(u_tr)))):
            failed = True
            it += 1
            break

        u = u_tr
        r = r_tr
        curr_norm = trial_norm
        it += 1

    final_norm = jnp.asarray(curr_norm, dtype=dtype)
    rel_res = jnp.asarray(curr_norm / max(init_norm, 1e-30), dtype=dtype)
    converged = jnp.asarray((curr_norm <= tol) and np.isfinite(curr_norm) and (not failed))
    info = NonlinearSolveInfo(
        iterations=jnp.asarray(it, dtype=jnp.int32),
        residual_norm=final_norm,
        relative_residual=rel_res,
        converged=converged,
        total_linear_iterations=jnp.asarray(total_lin, dtype=jnp.int32),
    )
    return u, info


def picard_solve(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    lagged_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any = None,
    config: PicardSolverConfig | None = None,
    *,
    adjoint_preconditioner_fn: Callable[..., Any] | None = None,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Solve nonlinear system ``R_full(u, params) = 0`` via lagged-operator Picard iteration.

    During each outer Picard iteration ``k``, ``lagged_solve_fn(u_k, params, -r_k)``
    solves with a frozen operator ``K_frozen(u_k, params)`` (so the Jacobian never
    changes during inner Krylov iterations).

    Under ``jax.jacfwd`` and ``jax.grad``, differentiates via the **exact** Implicit
    Function Theorem at the converged fixed point ``u*``:

        J_exact(u*, p) du* = - (d R_full / d p) dp

    where ``J_exact(u*, p) v = jax.jvp(u -> R_full(u, p), (u*,), (v,))[1]``
    includes any solution-dependent basis sensitivity ``(dR/dphi)(dphi/du*)``.
    The IFT linear system (and its exact transpose under ``jax.grad``) is solved
    in ``O(1)`` memory using matrix-free restarted GMRES preconditioned by
    ``adjoint_preconditioner_fn`` (or by ``lagged_solve_fn`` when omitted).
    """
    cfg = PicardSolverConfig() if config is None else config
    u0 = jnp.asarray(u0)
    has_transpose_kwarg = _accepts_transpose_kwarg(lagged_solve_fn)

    @jax.custom_jvp
    def _solve_root(p_in, u0_in):
        if _is_traced(p_in, u0_in):
            return _picard_primal_traced(
                residual_fn, lagged_solve_fn, u0_in, p_in, cfg, has_transpose_kwarg
            )
        return _picard_primal_eager(
            residual_fn, lagged_solve_fn, u0_in, p_in, cfg, has_transpose_kwarg
        )

    @_solve_root.defjvp
    def _solve_root_jvp(primals, tangents):
        p_in, u0_in = primals
        p_dot, _ = tangents
        u_star, info = _solve_root(p_in, u0_in)

        # Exact Implicit Function Theorem: J_exact(u*, p) u_dot = - (dR_full/dp) p_dot.
        _, r_dot = jax.jvp(lambda p_: residual_fn(u_star, p_), (p_in,), (p_dot,))
        rhs_dot = -r_dot

        def J_matvec(v: jax.Array) -> jax.Array:
            return jax.jvp(lambda u_: residual_fn(u_, p_in), (u_star,), (v,))[1]

        if adjoint_preconditioner_fn is not None:
            M_fwd_obj = adjoint_preconditioner_fn(u_star, p_in, transpose=False)
            M_T_obj = adjoint_preconditioner_fn(u_star, p_in, transpose=True)
            apply_M_fwd = _as_apply_fn(M_fwd_obj)
            apply_M_T = _as_apply_fn(M_T_obj)
        else:
            def apply_M_fwd(v: jax.Array) -> jax.Array:
                du, _ = _call_tangent_solve(
                    lagged_solve_fn,
                    u_star,
                    p_in,
                    v,
                    transpose=False,
                    has_transpose_kwarg=has_transpose_kwarg,
                )
                return du

            if has_transpose_kwarg:
                def apply_M_T(v: jax.Array) -> jax.Array:
                    du, _ = _call_tangent_solve(
                        lagged_solve_fn,
                        u_star,
                        p_in,
                        v,
                        transpose=True,
                        has_transpose_kwarg=True,
                    )
                    return du
            else:
                apply_M_T = lambda v: v

        lin_cfg = cfg.linear

        def lin_solve(mv: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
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
            transpose_solve=trans_solve,
            symmetric=False,
        )

        info_dot = jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jax.dtypes.float0)
            if not jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact)
            else jnp.zeros_like(x),
            info,
        )
        return (u_star, info), (u_dot, info_dot)

    return _solve_root(params, u0)
