"""Damped Newton-Raphson nonlinear solver with implicit differentiation.

Supports:
- Armijo backtracking line search with an explicit IEEE-754 ``NaN``/``Inf`` guard
  (essential for hyperelasticity where trial steps can produce $\\det F \\le 0$).
- Implicit Function Theorem differentiation via ``@jax.custom_jvp`` +
  ``jax.lax.custom_linear_solve``, giving exact sensitivities under BOTH
  ``jax.jacfwd`` and ``jax.grad`` without differentiating through Newton steps.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..jax_linear.krylov import (
    LinearSolveInfo,
    LinearSolverConfig,
    _in_jax_trace,
    _is_traced,
)


@dataclass(frozen=True)
class NonlinearSolverConfig:
    """Configuration for damped Newton-Raphson nonlinear solves."""

    max_iter: int = 25
    rtol: float = 1e-9
    atol: float = 1e-10
    line_search: bool = True
    line_search_c: float = 1e-4
    line_search_max_steps: int = 12
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class NonlinearSolveInfo:
    """Diagnostic metadata returned alongside a nonlinear solve solution."""

    iterations: int | jax.Array
    residual_norm: float | jax.Array
    relative_residual: float | jax.Array
    converged: bool | jax.Array
    total_linear_iterations: int | jax.Array

    def tree_flatten(self):
        children = (
            self.iterations,
            self.residual_norm,
            self.relative_residual,
            self.converged,
            self.total_linear_iterations,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


def _accepts_transpose_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "transpose":
            return True
    return False


def _call_tangent_solve(
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u: jax.Array,
    params: Any,
    rhs: jax.Array,
    *,
    transpose: bool,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, LinearSolveInfo]:
    if has_transpose_kwarg:
        return tangent_solve_fn(u, params, rhs, transpose=transpose)
    if transpose:
        raise TypeError(
            "Non-symmetric reverse-mode AD requires tangent_solve_fn to accept "
            "keyword argument `transpose: bool = False`."
        )
    return tangent_solve_fn(u, params, rhs)


def _newton_primal_traced(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any,
    config: NonlinearSolverConfig,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """100% JAX-traceable Newton loop using ``jax.lax.while_loop``."""
    dtype = u0.dtype
    r0 = residual_fn(u0, params)
    init_norm = jnp.linalg.norm(r0)
    tol = jnp.maximum(
        jnp.asarray(config.rtol, dtype=dtype) * init_norm,
        jnp.asarray(config.atol, dtype=dtype),
    )
    c_armijo = jnp.asarray(config.line_search_c, dtype=dtype)
    max_ls = int(config.line_search_max_steps)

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
        du, lin_info = _call_tangent_solve(
            tangent_solve_fn,
            u,
            params,
            -r,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        lin_it = jnp.asarray(lin_info.iterations, dtype=jnp.int32)

        alpha0 = jnp.asarray(1.0, dtype=dtype)
        u_tr0 = u + du
        r_tr0 = residual_fn(u_tr0, params)
        n_tr0 = jnp.linalg.norm(r_tr0)

        if config.line_search:
            def ls_cond(ls_state):
                alpha, _, _, trial_norm, ls_it = ls_state
                reject = (~jnp.isfinite(trial_norm)) | (
                    trial_norm > (1.0 - c_armijo * alpha) * curr_norm
                )
                return reject & (ls_it < max_ls)

            def ls_body(ls_state):
                alpha, _, _, _, ls_it = ls_state
                alpha_next = jnp.asarray(0.5, dtype=dtype) * alpha
                u_next = u + alpha_next * du
                r_next = residual_fn(u_next, params)
                n_next = jnp.linalg.norm(r_next)
                return (
                    alpha_next,
                    u_next,
                    r_next,
                    n_next,
                    ls_it + jnp.asarray(1, dtype=jnp.int32),
                )

            _, u_tr, r_tr, n_tr, _ = jax.lax.while_loop(
                ls_cond,
                ls_body,
                (alpha0, u_tr0, r_tr0, n_tr0, jnp.asarray(0, dtype=jnp.int32)),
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


def _newton_primal_eager(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any,
    config: NonlinearSolverConfig,
    has_transpose_kwarg: bool,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Eager Newton loop allowing host-setup preconditioners (e.g. AMG) per step."""
    dtype = u0.dtype
    u = u0
    r = residual_fn(u, params)
    init_norm = float(jnp.linalg.norm(r))
    curr_norm = init_norm
    tol = max(config.rtol * init_norm, config.atol)

    it = 0
    total_lin = 0
    failed = not np.isfinite(curr_norm)

    while (it < config.max_iter) and (curr_norm > tol) and (not failed):
        du, lin_info = _call_tangent_solve(
            tangent_solve_fn,
            u,
            params,
            -r,
            transpose=False,
            has_transpose_kwarg=has_transpose_kwarg,
        )
        total_lin += int(lin_info.iterations)

        alpha = 1.0
        u_tr = u + du
        r_tr = residual_fn(u_tr, params)
        trial_norm = float(jnp.linalg.norm(r_tr))

        if config.line_search:
            ls_it = 0
            while (
                (not np.isfinite(trial_norm))
                or (trial_norm > (1.0 - config.line_search_c * alpha) * curr_norm)
            ) and (ls_it < config.line_search_max_steps):
                alpha *= 0.5
                ls_it += 1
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


def newton_solve(
    residual_fn: Callable[[jax.Array, Any], jax.Array],
    tangent_solve_fn: Callable[..., tuple[jax.Array, LinearSolveInfo]],
    u0: jax.Array,
    params: Any = None,
    config: NonlinearSolverConfig | None = None,
    *,
    symmetric: bool = True,
) -> tuple[jax.Array, NonlinearSolveInfo]:
    """Solve nonlinear system ``R(u, params) = 0`` via damped Newton-Raphson.

    Differentiable with respect to ``params`` under BOTH ``jax.jacfwd`` and
    ``jax.grad`` via the Implicit Function Theorem (``@jax.custom_jvp`` +
    ``jax.lax.custom_linear_solve``) without differentiating through Newton
    iterations.

    Parameters
    ----------
    residual_fn : callable
        Residual map ``(u, params) -> R(u, params)`` of shape ``(n_dofs,)``.
    tangent_solve_fn : callable
        Linear tangent solver ``(u, params, rhs, *, transpose=False) -> (du, LinearSolveInfo)``
        solving $J(u, p) \\Delta u = \\text{rhs}$ (or $J(u, p)^T \\Delta u = \\text{rhs}$
        when ``transpose=True``).
    u0 : jax.Array
        Initial guess of shape ``(n_dofs,)``.
    params : Any, optional
        JAX pytree of model parameters (differentiable).
    config : NonlinearSolverConfig, optional
        Newton and line-search settings.
    symmetric : bool, default True
        Whether the tangent Jacobian $J = \\partial R / \\partial u$ is symmetric.

    Returns
    -------
    tuple[jax.Array, NonlinearSolveInfo]
        Converged root ``u_star`` and solve diagnostics.
    """
    cfg = NonlinearSolverConfig() if config is None else config
    u0 = jnp.asarray(u0)
    has_transpose_kwarg = _accepts_transpose_kwarg(tangent_solve_fn)

    @jax.custom_jvp
    def _solve_root(p_in, u0_in):
        if _in_jax_trace() or _is_traced(p_in, u0_in):
            return _newton_primal_traced(
                residual_fn, tangent_solve_fn, u0_in, p_in, cfg, has_transpose_kwarg
            )
        return _newton_primal_eager(
            residual_fn, tangent_solve_fn, u0_in, p_in, cfg, has_transpose_kwarg
        )

    @_solve_root.defjvp
    def _solve_root_jvp(primals, tangents):
        p_in, u0_in = primals
        p_dot, _ = tangents
        u_star, info = _solve_root(p_in, u0_in)

        # Implicit Function Theorem: J_u u_dot = - J_p p_dot.
        _, r_dot = jax.jvp(lambda p_: residual_fn(u_star, p_), (p_in,), (p_dot,))
        rhs_dot = -r_dot

        def J_matvec(v):
            return jax.jvp(lambda u_: residual_fn(u_, p_in), (u_star,), (v,))[1]

        def lin_solve(_mv, rhs):
            du, _ = _call_tangent_solve(
                tangent_solve_fn,
                u_star,
                p_in,
                rhs,
                transpose=False,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            return du

        def trans_solve(_mv_T, rhs):
            du, _ = _call_tangent_solve(
                tangent_solve_fn,
                u_star,
                p_in,
                rhs,
                transpose=not symmetric,
                has_transpose_kwarg=has_transpose_kwarg,
            )
            return du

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

    return _solve_root(params, u0)
