"""Picard (lagged-operator) fixed-point nonlinear solver with optional Anderson Acceleration
and exact IFT autodiff.

Designed for problems whose discrete residual has the lagged-operator structure

    R_full(u, params) = R(u; phi(u, params), params) = 0

where freezing ``phi(u^{(k)})`` at outer iteration ``k`` produces a constant
linear operator ``K_frozen(u^{(k)}, params)`` throughout the inner Krylov or
direct solve, while preserving **exact** forward (``jax.jacfwd``) and reverse
(``jax.grad``) sensitivities via the Implicit Function Theorem at the converged
fixed point ``u*`` (capturing ``d(phi)/du*`` through matrix-free JVP/VJP
GMRES without unrolling Picard iterations).

Setting ``anderson_depth > 0`` enables safeguarded Type-II Anderson Acceleration
(DIIS) on the Picard fixed-point map ``G(u) = u + du(u)``, typically reducing
outer iterations by 3-10x on non-symmetric and strongly coupled problems while
preserving exact IFT differentiation.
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
    _in_jax_trace,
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
    anderson_depth: int = 0
    anderson_reg: float = 1e-10
    anderson_safeguard_factor: float = 10.0
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)

    def __post_init__(self) -> None:
        if not (0.0 < float(self.relaxation) <= 1.0):
            raise ValueError(
                f"Picard relaxation must lie in (0, 1], got {self.relaxation}."
            )
        if int(self.max_iter) < 1:
            raise ValueError(f"Picard max_iter must be >= 1, got {self.max_iter}.")
        if int(self.anderson_depth) < 0:
            raise ValueError(
                f"Picard anderson_depth must be >= 0, got {self.anderson_depth}."
            )
        if float(self.anderson_reg) < 0.0:
            raise ValueError(
                f"Picard anderson_reg must be >= 0, got {self.anderson_reg}."
            )
        if float(self.anderson_safeguard_factor) < 1.0:
            raise ValueError(
                "Picard anderson_safeguard_factor must be >= 1.0, "
                f"got {self.anderson_safeguard_factor}."
            )


def _anderson_extrapolate(
    u: jax.Array,
    f: jax.Array,
    dU_buf: jax.Array,
    dF_buf: jax.Array,
    count: jax.Array,
    beta: jax.Array,
    reg: jax.Array,
) -> jax.Array:
    """Type-II Anderson Acceleration step using fixed-size ``(m, N)`` history buffers."""
    dtype = u.dtype
    m = dF_buf.shape[0]
    active = jnp.arange(m, dtype=jnp.int32) < count
    mask = active.astype(dtype)[:, None]
    dF_m = dF_buf * mask
    dU_m = dU_buf * mask

    gram = dF_m @ dF_m.T
    rhs = dF_m @ f
    denom = jnp.maximum(count.astype(dtype), jnp.asarray(1.0, dtype=dtype))
    avg_diag = jnp.trace(gram) / denom
    reg_diag = reg * jnp.maximum(avg_diag, jnp.asarray(1e-30, dtype=dtype))
    diag_add = jnp.where(active, reg_diag, jnp.asarray(1.0, dtype=dtype))
    A_ls = gram + jnp.diag(diag_add)

    gamma = jnp.linalg.solve(A_ls, rhs)
    gamma_ok = active & jnp.all(jnp.isfinite(gamma)) & (count > 0)
    gamma = jnp.where(gamma_ok, gamma, jnp.zeros_like(gamma))

    return u + beta * f - (gamma @ dU_m) - beta * (gamma @ dF_m)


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
    m_aa = int(config.anderson_depth)
    reg_aa = jnp.asarray(config.anderson_reg, dtype=dtype)
    safeguard = jnp.asarray(config.anderson_safeguard_factor, dtype=dtype)

    def _run_picard_step(
        u: jax.Array,
        du: jax.Array,
        curr_norm: jax.Array,
        u_tr0: jax.Array,
        r_tr0: jax.Array,
        n_tr0: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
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
            return u_tr, r_tr, n_tr
        return u_tr0, r_tr0, n_tr0

    if m_aa == 0:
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
            u_tr, r_tr, n_tr = _run_picard_step(u, du, curr_norm, u_tr0, r_tr0, n_tr0)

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
    else:
        n_dofs = u0.shape[0]
        zeros_buf = jnp.zeros((m_aa, n_dofs), dtype=dtype)
        init_state_aa = (
            u0,
            r0,
            init_norm,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False),
            zeros_buf,  # dU_buf
            zeros_buf,  # dF_buf
            jnp.zeros_like(u0),  # u_prev
            jnp.zeros_like(u0),  # f_prev
            jnp.asarray(0, dtype=jnp.int32),  # head
            jnp.asarray(0, dtype=jnp.int32),  # count
            jnp.asarray(False),  # has_prev
        )

        def cond_fn_aa(state):
            _, _, curr_norm, it, _, failed = state[:6]
            return (
                (it < config.max_iter)
                & (curr_norm > tol)
                & jnp.isfinite(curr_norm)
                & (~failed)
            )

        def body_fn_aa(state):
            (
                u,
                r,
                curr_norm,
                it,
                total_lin_it,
                _,
                dU_buf,
                dF_buf,
                u_prev,
                f_prev,
                head,
                count,
                has_prev,
            ) = state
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

            # Push new (du_hist, df_hist) pair if we have a previous iterate.
            dU_pushed = dU_buf.at[head].set(u - u_prev)
            dF_pushed = dF_buf.at[head].set(du - f_prev)
            dU_buf = jnp.where(has_prev, dU_pushed, dU_buf)
            dF_buf = jnp.where(has_prev, dF_pushed, dF_buf)
            head = jnp.where(
                has_prev,
                (head + jnp.asarray(1, dtype=jnp.int32)) % jnp.asarray(m_aa, dtype=jnp.int32),
                head,
            )
            count = jnp.where(
                has_prev,
                jnp.minimum(count + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(m_aa, dtype=jnp.int32)),
                count,
            )

            u_aa = _anderson_extrapolate(u, du, dU_buf, dF_buf, count, omega0, reg_aa)
            r_aa = residual_fn(u_aa, params)
            n_aa = jnp.linalg.norm(r_aa)

            aa_finite = jnp.isfinite(n_aa) & jnp.all(jnp.isfinite(u_aa))
            if config.backtracking:
                aa_accept = (count > 0) & aa_finite & (n_aa <= safeguard * curr_norm)
            else:
                aa_accept = (count > 0) & aa_finite

            def _take_aa(_):
                return u_aa, r_aa, n_aa, jnp.asarray(False)

            def _eval_picard_trial(__):
                u_p = u + omega0 * du
                r_p = residual_fn(u_p, params)
                return u_p, r_p, jnp.linalg.norm(r_p)

            def _take_fallback(_):
                # When count == 0, u_aa == u + omega0 * du, so reuse (u_aa, r_aa, n_aa).
                u_fb0, r_fb0, n_fb0 = jax.lax.cond(
                    count == 0,
                    lambda __: (u_aa, r_aa, n_aa),
                    _eval_picard_trial,
                    operand=None,
                )
                u_fb, r_fb, n_fb = _run_picard_step(u, du, curr_norm, u_fb0, r_fb0, n_fb0)
                reset_hist = count > 0
                return u_fb, r_fb, n_fb, reset_hist

            u_tr, r_tr, n_tr, reset_hist = jax.lax.cond(
                aa_accept, _take_aa, _take_fallback, operand=None
            )

            step_ok = jnp.isfinite(n_tr) & jnp.all(jnp.isfinite(u_tr))
            u_next = jnp.where(step_ok, u_tr, u)
            r_next = jnp.where(step_ok, r_tr, r)
            norm_next = jnp.where(step_ok, n_tr, curr_norm)

            # Reset history if AA candidate was rejected and fell back to Picard.
            dU_next = jnp.where(reset_hist, zeros_buf, dU_buf)
            dF_next = jnp.where(reset_hist, zeros_buf, dF_buf)
            head_next = jnp.where(reset_hist, jnp.asarray(0, dtype=jnp.int32), head)
            count_next = jnp.where(reset_hist, jnp.asarray(0, dtype=jnp.int32), count)

            return (
                u_next,
                r_next,
                norm_next,
                it + jnp.asarray(1, dtype=jnp.int32),
                total_lin_it + lin_it,
                ~step_ok,
                dU_next,
                dF_next,
                u,
                du,
                head_next,
                count_next,
                jnp.asarray(True),
            )

        res_aa = jax.lax.while_loop(cond_fn_aa, body_fn_aa, init_state_aa)
        u_star, _, final_norm, iters, total_lin, failed = res_aa[:6]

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
    m_aa = int(config.anderson_depth)
    reg_aa = jnp.asarray(config.anderson_reg, dtype=dtype)
    safeguard = float(config.anderson_safeguard_factor)

    dU_buf = jnp.zeros((m_aa, u0.shape[0]), dtype=dtype) if m_aa > 0 else None
    dF_buf = jnp.zeros((m_aa, u0.shape[0]), dtype=dtype) if m_aa > 0 else None
    u_prev: jax.Array | None = None
    f_prev: jax.Array | None = None
    aa_head = 0
    aa_count = 0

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

        used_aa = False
        if m_aa > 0:
            assert dU_buf is not None and dF_buf is not None
            if u_prev is not None and f_prev is not None:
                dU_buf = dU_buf.at[aa_head].set(u - u_prev)
                dF_buf = dF_buf.at[aa_head].set(du - f_prev)
                aa_head = (aa_head + 1) % m_aa
                aa_count = min(aa_count + 1, m_aa)

            if aa_count > 0:
                u_aa = _anderson_extrapolate(
                    u,
                    du,
                    dU_buf,
                    dF_buf,
                    jnp.asarray(aa_count, dtype=jnp.int32),
                    jnp.asarray(omega0, dtype=dtype),
                    reg_aa,
                )
                r_aa = residual_fn(u_aa, params)
                n_aa = float(jnp.linalg.norm(r_aa))
                aa_finite = np.isfinite(n_aa) and bool(jnp.all(jnp.isfinite(u_aa)))
                aa_ok = aa_finite and (
                    (not config.backtracking) or (n_aa <= safeguard * curr_norm)
                )
                if aa_ok:
                    u_tr, r_tr, trial_norm = u_aa, r_aa, n_aa
                    used_aa = True
                else:
                    # Reset history on safeguarded AA rejection
                    dU_buf = jnp.zeros((m_aa, u0.shape[0]), dtype=dtype)
                    dF_buf = jnp.zeros((m_aa, u0.shape[0]), dtype=dtype)
                    aa_head = 0
                    aa_count = 0

        if not used_aa:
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

        if m_aa > 0:
            u_prev = u
            f_prev = du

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
        if _in_jax_trace() or _is_traced(p_in, u0_in):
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
