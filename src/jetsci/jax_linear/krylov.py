"""Pure-JAX GPU linear solvers with forward and reverse automatic differentiation.

Implements Preconditioned Conjugate Gradient (``solve_cg``), right-preconditioned
restarted GMRES (``solve_gmres``), GPU direct Cholesky/LU (``solve_direct``),
and the unified ``solve_linear`` dispatcher with AD-safe preconditioner selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as spla

from .csr import CSRMatrix
from .gpu_preconditioners import (
    AMGSymbolicHierarchy,
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    IdentityPreconditioner,
    JacobiPreconditioner,
    SmoothedAggregationAMG,
    build_jax_preconditioner,
)

LinearMethod = Literal["cg", "gmres", "direct", "auto"]
PreconditionerName = Literal[
    "none", "jacobi", "block_jacobi", "chebyshev", "amg", "auto"
]
OperatorType = Literal["csr", "matrix_free"]


@dataclass(frozen=True)
class LinearSolverConfig:
    """Configuration for JAX-native linear solvers."""

    method: LinearMethod = "auto"
    preconditioner: PreconditionerName = "auto"
    operator: OperatorType = "csr"
    rtol: float = 1e-10
    atol: float = 1e-12
    max_iter: int = 2000
    gmres_restart: int = 40


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LinearSolveInfo:
    """Diagnostic metadata returned alongside a linear solve solution."""

    iterations: int | jax.Array
    residual_norm: float | jax.Array
    relative_residual: float | jax.Array
    converged: bool | jax.Array
    method: str
    preconditioner: str

    def tree_flatten(self):
        children = (
            self.iterations,
            self.residual_norm,
            self.relative_residual,
            self.converged,
        )
        aux_data = (self.method, self.preconditioner)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        method, preconditioner = aux_data
        iterations, residual_norm, relative_residual, converged = children
        return cls(
            iterations=iterations,
            residual_norm=residual_norm,
            relative_residual=relative_residual,
            converged=converged,
            method=method,
            preconditioner=preconditioner,
        )


def _as_apply_fn(M: Any) -> Callable[[jax.Array], jax.Array]:
    if M is None:
        return lambda r: r
    if hasattr(M, "apply"):
        return M.apply
    return M


def _as_transpose_apply_fn(M: Any, prototype: jax.Array) -> Callable[[jax.Array], jax.Array]:
    if M is None or isinstance(M, IdentityPreconditioner):
        return lambda r: r
    if isinstance(M, (JacobiPreconditioner, ChebyshevPreconditioner, SmoothedAggregationAMG)):
        return M.apply
    if isinstance(M, BlockJacobiPreconditioner):
        inv_blocks_T = jnp.swapaxes(M.inv_blocks, -1, -2)
        return BlockJacobiPreconditioner(inv_blocks=inv_blocks_T).apply
    apply_fn = _as_apply_fn(M)
    zero_v = jnp.zeros_like(prototype)

    def apply_T(v: jax.Array) -> jax.Array:
        (out,) = jax.linear_transpose(apply_fn, zero_v)(v)
        return out

    return apply_T


def _in_jax_trace() -> bool:
    """Return True if currently inside an active JAX transformation/JIT trace."""
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _is_traced(*objs: Any) -> bool:
    if _in_jax_trace():
        return True
    for obj in objs:
        if obj is None:
            continue
        for leaf in jax.tree_util.tree_leaves(obj):
            if isinstance(leaf, jax.core.Tracer):
                return True
    return False


def _preconditioner_label(preconditioner: Any, *, default: str | None = None) -> str:
    """Map known JAX preconditioner classes to their canonical string labels."""
    if isinstance(preconditioner, SmoothedAggregationAMG):
        return "amg"
    if isinstance(preconditioner, JacobiPreconditioner):
        return "jacobi"
    if isinstance(preconditioner, BlockJacobiPreconditioner):
        return "block_jacobi"
    if isinstance(preconditioner, ChebyshevPreconditioner):
        return "chebyshev"
    if isinstance(preconditioner, IdentityPreconditioner):
        return "none"
    return type(preconditioner).__name__ if default is None else default


def _cg_core(
    matvec: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    apply_M: Callable[[jax.Array], jax.Array],
    rtol: float,
    atol: float,
    max_iter: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Pure-JAX Preconditioned Conjugate Gradient loop starting from ``x = 0``."""
    dtype = rhs.dtype
    b_norm = jnp.linalg.norm(rhs)
    tol = jnp.maximum(jnp.asarray(rtol, dtype=dtype) * b_norm, jnp.asarray(atol, dtype=dtype))

    x0 = jnp.zeros_like(rhs)
    r0 = rhs
    r0_norm = b_norm
    z0 = apply_M(r0)
    rz0 = jnp.dot(r0, z0)
    p0 = z0

    init_done = (r0_norm <= tol) | (~jnp.isfinite(r0_norm)) | (rz0 <= 0.0) | (~jnp.isfinite(rz0))
    init_state = (
        x0,
        r0,
        p0,
        rz0,
        r0_norm,
        jnp.asarray(0, dtype=jnp.int32),
        init_done & (r0_norm > tol),
    )

    def cond_fn(state):
        _, _, _, _, r_norm, it, breakdown = state
        return (it < max_iter) & (r_norm > tol) & (~breakdown) & jnp.isfinite(r_norm)

    def body_fn(state):
        x, r, p, rz, r_norm, it, _ = state
        Ap = matvec(p)
        pAp = jnp.dot(p, Ap)
        bad = (pAp <= 0.0) | (~jnp.isfinite(pAp)) | (rz <= 0.0) | (~jnp.isfinite(rz))
        safe_pAp = jnp.where(bad, jnp.asarray(1.0, dtype=dtype), pAp)
        alpha = jnp.where(bad, jnp.asarray(0.0, dtype=dtype), rz / safe_pAp)

        x_next = jnp.where(bad, x, x + alpha * p)
        r_next = jnp.where(bad, r, r - alpha * Ap)
        r_norm_next = jnp.linalg.norm(r_next)

        z_next = apply_M(r_next)
        rz_next = jnp.dot(r_next, z_next)
        safe_rz = jnp.where(rz > 0.0, rz, jnp.asarray(1.0, dtype=dtype))
        beta = jnp.where(bad | (rz <= 0.0), jnp.asarray(0.0, dtype=dtype), rz_next / safe_rz)
        p_next = z_next + beta * p

        return (
            x_next,
            r_next,
            p_next,
            rz_next,
            r_norm_next,
            it + jnp.asarray(1, dtype=jnp.int32),
            bad,
        )

    x_sol, _, _, _, _, iters, _ = jax.lax.while_loop(cond_fn, body_fn, init_state)
    true_res = jnp.linalg.norm(rhs - matvec(x_sol))
    converged = (true_res <= tol) & jnp.isfinite(true_res)
    return x_sol, (iters, true_res, converged)


def solve_cg(
    matvec: Callable[[jax.Array], jax.Array],
    b: jax.Array,
    x0: jax.Array | None = None,
    M: Any = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_iter: int = 2000,
    *,
    preconditioner_name: str = "custom",
) -> tuple[jax.Array, LinearSolveInfo]:
    """Solve SPD system ``A x = b`` via pure-JAX GPU Preconditioned Conjugate Gradient.

    Wrapped in ``jax.lax.custom_linear_solve(..., symmetric=True, has_aux=True)``
    so both forward-mode (``jax.jacfwd``) and reverse-mode (``jax.grad``)
    automatic differentiation differentiate through the exact linear system
    without unrolling CG iterations.
    """
    b = jnp.asarray(b)
    apply_M = _as_apply_fn(M)
    if M is None:
        prec_label = "none"
    elif preconditioner_name == "custom":
        prec_label = _preconditioner_label(M, default="custom")
    else:
        prec_label = preconditioner_name

    def _cg_solve(mv, rhs):
        return _cg_core(mv, rhs, apply_M, rtol=rtol, atol=atol, max_iter=max_iter)

    b_norm = jnp.linalg.norm(b)
    if x0 is not None:
        x0 = jnp.asarray(x0, dtype=b.dtype)
        r0 = b - matvec(x0)
        r0_norm = jnp.linalg.norm(r0)
        one = jnp.asarray(1.0, dtype=b.dtype)
        rtol_scale = jax.lax.stop_gradient(
            jnp.minimum(b_norm / jnp.maximum(r0_norm, jnp.asarray(1e-30, dtype=b.dtype)), one)
        )
        rtol_eff = jnp.asarray(rtol, dtype=b.dtype) * rtol_scale

        def _cg_solve_x0(mv, rhs):
            return _cg_core(mv, rhs, apply_M, rtol=rtol_eff, atol=atol, max_iter=max_iter)

        dx, (iters, res_norm, _) = jax.lax.custom_linear_solve(
            matvec, r0, solve=_cg_solve_x0, symmetric=True, has_aux=True
        )
        x = x0 + dx
        tol = jnp.maximum(
            jnp.asarray(rtol, dtype=b.dtype) * b_norm,
            jnp.asarray(atol, dtype=b.dtype),
        )
        converged = (res_norm <= tol) & jnp.isfinite(res_norm)
    else:
        x, (iters, res_norm, converged) = jax.lax.custom_linear_solve(
            matvec, b, solve=_cg_solve, symmetric=True, has_aux=True
        )

    rel_res = res_norm / jnp.maximum(b_norm, jnp.asarray(1e-30, dtype=b.dtype))
    info = LinearSolveInfo(
        iterations=iters,
        residual_norm=res_norm,
        relative_residual=rel_res,
        converged=converged,
        method="cg",
        preconditioner=prec_label,
    )
    return x, info


def _gmres_core(
    matvec: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    apply_M: Callable[[jax.Array], jax.Array],
    rtol: float,
    atol: float,
    restart: int,
    max_iter: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Pure-JAX right-preconditioned restarted Arnoldi GMRES starting from ``x = 0``.

    Uses twice-orthogonalized Gram-Schmidt (CGS2, fused BLAS-2 on GPU for
    machine-precision orthogonality) + Givens rotations, and verifies convergence
    against the true unpreconditioned residual ``||b - A x||_2``.
    """
    n = rhs.shape[0]
    dtype = rhs.dtype
    m = max(1, min(int(restart), int(max_iter), max(int(n), 1)))
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    b_norm = jnp.linalg.norm(rhs)
    tol = jnp.maximum(jnp.asarray(rtol, dtype=dtype) * b_norm, jnp.asarray(atol, dtype=dtype))

    x_init = jnp.zeros_like(rhs)
    r_init = rhs
    r_norm_init = b_norm
    idx_m1 = jnp.arange(m + 1, dtype=jnp.int32)
    idx_m = jnp.arange(m, dtype=jnp.int32)

    def outer_cond(state):
        _, _, r_norm, total_it, stalled = state
        return (total_it < max_iter) & (r_norm > tol) & (~stalled) & jnp.isfinite(r_norm)

    def outer_body(state):
        x, r, beta, total_it, _ = state
        V = jnp.zeros((m + 1, n), dtype=dtype).at[0].set(r / beta)
        H = jnp.zeros((m + 1, m), dtype=dtype)
        cs = jnp.zeros((m,), dtype=dtype)
        sn = jnp.zeros((m,), dtype=dtype)
        g = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)

        def inner_cond(istate):
            _, _, _, _, g_cur, j, happy = istate
            return (
                (j < m)
                & (total_it + j < max_iter)
                & (jnp.abs(g_cur[j]) > tol)
                & (~happy)
                & jnp.isfinite(g_cur[j])
            )

        def inner_body(istate):
            V_cur, H_cur, cs_cur, sn_cur, g_cur, j, _ = istate
            z_j = apply_M(V_cur[j])
            w = matvec(z_j)

            # Twice-orthogonalized Gram-Schmidt (CGS2) for machine-precision orthogonality.
            active_v = idx_m1 <= j
            h1 = jnp.where(active_v, V_cur @ w, zero)
            w = w - h1 @ V_cur
            h2 = jnp.where(active_v, V_cur @ w, zero)
            w = w - h2 @ V_cur
            h_col = h1 + h2

            h_next = jnp.linalg.norm(w)
            happy_next = h_next <= jnp.asarray(1e-15, dtype=dtype) * jnp.maximum(beta, one)
            safe_h_next = jnp.where(happy_next, one, h_next)
            v_next = jnp.where(happy_next, jnp.zeros_like(w), w / safe_h_next)
            V_next = V_cur.at[j + 1].set(v_next)
            h_col = h_col.at[j + 1].set(h_next)

            # Apply previous Givens rotations 0..j-1 to column j.
            def apply_givens(i, col):
                hi = col[i]
                hi1 = col[i + 1]
                ci = cs_cur[i]
                si = sn_cur[i]
                col = col.at[i].set(ci * hi + si * hi1)
                col = col.at[i + 1].set(-si * hi + ci * hi1)
                return col

            h_col = jax.lax.fori_loop(0, j, apply_givens, h_col)

            # Compute new Givens rotation eliminating h_col[j + 1].
            a = h_col[j]
            b_g = h_col[j + 1]
            denom = jnp.hypot(a, b_g)
            nz = denom > zero
            safe_denom = jnp.where(nz, denom, one)
            c_j = jnp.where(nz, a / safe_denom, one)
            s_j = jnp.where(nz, b_g / safe_denom, zero)

            h_col = h_col.at[j].set(denom).at[j + 1].set(zero)
            g_j = g_cur[j]
            g_next = g_cur.at[j].set(c_j * g_j).at[j + 1].set(-s_j * g_j)

            H_next = H_cur.at[:, j].set(h_col)
            cs_next = cs_cur.at[j].set(c_j)
            sn_next = sn_cur.at[j].set(s_j)

            return (
                V_next,
                H_next,
                cs_next,
                sn_next,
                g_next,
                j + jnp.asarray(1, dtype=jnp.int32),
                happy_next,
            )

        V_fin, H_fin, _, _, g_fin, k, _ = jax.lax.while_loop(
            inner_cond,
            inner_body,
            (V, H, cs, sn, g, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False)),
        )

        # Solve upper-triangular R[:k, :k] y = g[:k] via fixed-shape padded triangular solve.
        in_k_row = idx_m[:, None] < k
        in_k_col = idx_m[None, :] < k
        R_raw = jnp.where(in_k_row & in_k_col, H_fin[:m, :m], zero)
        diag_R = jnp.diag(R_raw)
        valid_diag = (idx_m < k) & (jnp.abs(diag_R) > jnp.asarray(1e-30, dtype=dtype))
        eye_m = jnp.eye(m, dtype=dtype)
        R_mat = jnp.where(
            eye_m.astype(jnp.bool_),
            jnp.where(valid_diag, diag_R, one)[:, None] * eye_m,
            R_raw,
        )
        rhs_g = jnp.where(valid_diag, g_fin[:m], zero)
        y = jax.scipy.linalg.solve_triangular(R_mat, rhs_g, lower=False)
        y = jnp.where(idx_m < k, y, zero)

        # Right-preconditioned solution update: x <- x + M (V[:k]^T y).
        dx_pre = y @ V_fin[:m]
        x_next = x + apply_M(dx_pre)

        # Recompute true unpreconditioned residual.
        r_next = rhs - matvec(x_next)
        r_norm_next = jnp.linalg.norm(r_next)
        stalled_next = (k == 0) | (~jnp.isfinite(r_norm_next))
        return (x_next, r_next, r_norm_next, total_it + k, stalled_next)

    x_sol, _, res_norm, iters, _ = jax.lax.while_loop(
        outer_cond,
        outer_body,
        (x_init, r_init, r_norm_init, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False)),
    )
    converged = (res_norm <= tol) & jnp.isfinite(res_norm)
    return x_sol, (iters, res_norm, converged)


def solve_gmres(
    matvec: Callable[[jax.Array], jax.Array],
    b: jax.Array,
    x0: jax.Array | None = None,
    M: Any = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    restart: int = 40,
    max_iter: int = 2000,
    transpose_matvec: Callable[[jax.Array], jax.Array] | None = None,
    *,
    preconditioner_name: str = "custom",
) -> tuple[jax.Array, LinearSolveInfo]:
    """Solve general (possibly non-symmetric) system ``A x = b`` via restarted GMRES.

    Runs right-preconditioned restarted Arnoldi GMRES completely on GPU, checks
    the true unpreconditioned residual ``||b - A x||_2``, and wraps the solve in
    ``jax.lax.custom_linear_solve(..., symmetric=False, transpose_solve=..., has_aux=True)``
    so BOTH ``jax.jacfwd`` and ``jax.grad`` work accurately on non-symmetric systems.
    """
    b = jnp.asarray(b)
    apply_M = _as_apply_fn(M)
    apply_M_T = _as_transpose_apply_fn(M, b)
    if M is None:
        prec_label = "none"
    elif preconditioner_name == "custom":
        prec_label = _preconditioner_label(M, default="custom")
    else:
        prec_label = preconditioner_name

    def _primal_solve(mv, rhs):
        return _gmres_core(
            mv, rhs, apply_M, rtol=rtol, atol=atol, restart=restart, max_iter=max_iter
        )

    def _transpose_solve(mv_T, rhs_T):
        op_T = mv_T if transpose_matvec is None or _is_traced(rhs_T) else transpose_matvec
        return _gmres_core(
            op_T,
            rhs_T,
            apply_M_T,
            rtol=rtol,
            atol=atol,
            restart=restart,
            max_iter=max_iter,
        )

    b_norm = jnp.linalg.norm(b)
    if x0 is not None:
        x0 = jnp.asarray(x0, dtype=b.dtype)
        r0 = b - matvec(x0)
        r0_norm = jnp.linalg.norm(r0)
        one = jnp.asarray(1.0, dtype=b.dtype)
        rtol_scale = jax.lax.stop_gradient(
            jnp.minimum(b_norm / jnp.maximum(r0_norm, jnp.asarray(1e-30, dtype=b.dtype)), one)
        )
        rtol_eff = jnp.asarray(rtol, dtype=b.dtype) * rtol_scale

        def _primal_solve_x0(mv, rhs):
            return _gmres_core(
                mv, rhs, apply_M, rtol=rtol_eff, atol=atol, restart=restart, max_iter=max_iter
            )

        def _transpose_solve_x0(mv_T, rhs_T):
            op_T = mv_T if transpose_matvec is None or _is_traced(rhs_T) else transpose_matvec
            return _gmres_core(
                op_T,
                rhs_T,
                apply_M_T,
                rtol=rtol_eff,
                atol=atol,
                restart=restart,
                max_iter=max_iter,
            )

        dx, (iters, res_norm, _) = jax.lax.custom_linear_solve(
            matvec,
            r0,
            solve=_primal_solve_x0,
            transpose_solve=_transpose_solve_x0,
            symmetric=False,
            has_aux=True,
        )
        x = x0 + dx
        tol = jnp.maximum(
            jnp.asarray(rtol, dtype=b.dtype) * b_norm,
            jnp.asarray(atol, dtype=b.dtype),
        )
        converged = (res_norm <= tol) & jnp.isfinite(res_norm)
    else:
        x, (iters, res_norm, converged) = jax.lax.custom_linear_solve(
            matvec,
            b,
            solve=_primal_solve,
            transpose_solve=_transpose_solve,
            symmetric=False,
            has_aux=True,
        )

    rel_res = res_norm / jnp.maximum(b_norm, jnp.asarray(1e-30, dtype=b.dtype))
    info = LinearSolveInfo(
        iterations=iters,
        residual_norm=res_norm,
        relative_residual=rel_res,
        converged=converged,
        method="gmres",
        preconditioner=prec_label,
    )
    return x, info


def solve_direct(
    A: CSRMatrix | jax.Array,
    b: jax.Array,
    symmetric: bool = True,
    *,
    backend: Literal["jax", "scipy"] = "jax",
) -> tuple[jax.Array, LinearSolveInfo]:
    """Direct linear solve using GPU Cholesky (with LU fallback) or optional SciPy ``spsolve``.

    The default ``backend="jax"`` runs entirely on GPU and supports ``jax.jit``,
    ``jax.jacfwd``, and ``jax.grad``.
    """
    b = jnp.asarray(b)
    b_norm = jnp.linalg.norm(b)

    if backend == "scipy":
        if not isinstance(A, CSRMatrix):
            raise TypeError("backend='scipy' requires a CSRMatrix input")
        x_np = spla.spsolve(A.to_scipy_csr(), np.asarray(b, dtype=np.float64))
        x = jnp.asarray(x_np, dtype=b.dtype)
        res_norm = jnp.linalg.norm(b - A.matvec(x))
        rel_res = res_norm / jnp.maximum(b_norm, jnp.asarray(1e-30, dtype=b.dtype))
        info = LinearSolveInfo(
            iterations=jnp.asarray(1, dtype=jnp.int32),
            residual_norm=res_norm,
            relative_residual=rel_res,
            converged=jnp.isfinite(res_norm),
            method="direct",
            preconditioner="none",
        )
        return x, info

    A_dense = A.todense() if isinstance(A, CSRMatrix) else jnp.asarray(A, dtype=b.dtype)

    if symmetric:
        cho_c, lower = jax.scipy.linalg.cho_factor(A_dense, lower=True)
        cho_ok = jnp.all(jnp.isfinite(cho_c))
        x = jax.lax.cond(
            cho_ok,
            lambda _: jax.scipy.linalg.cho_solve((cho_c, lower), b),
            lambda _: jnp.linalg.solve(A_dense, b),
            operand=None,
        )
    else:
        x = jnp.linalg.solve(A_dense, b)

    res_norm = jnp.linalg.norm(b - A_dense @ x)
    rel_res = res_norm / jnp.maximum(b_norm, jnp.asarray(1e-30, dtype=b.dtype))
    info = LinearSolveInfo(
        iterations=jnp.asarray(1, dtype=jnp.int32),
        residual_norm=res_norm,
        relative_residual=rel_res,
        converged=jnp.isfinite(res_norm),
        method="direct",
        preconditioner="none",
    )
    return x, info


def solve_batched_direct(A: jax.Array, b: jax.Array) -> jax.Array:
    """Solve batched dense linear systems ``A[e] @ x[e] = b[e]`` on GPU/CPU.

    Supports ``A`` of shape ``(..., m, m)`` and ``b`` of shape ``(..., m)``
    or ``(..., m, k)``, returning ``x`` with the exact same shape as ``b``.
    Fully differentiable under ``jax.jacfwd`` and ``jax.grad``.
    """
    A_arr = jnp.asarray(A)
    b_arr = jnp.asarray(b)
    if b_arr.ndim == A_arr.ndim - 1:
        return jnp.linalg.solve(A_arr, b_arr[..., None])[..., 0]
    return jnp.linalg.solve(A_arr, b_arr)


def resolve_solver_choices(
    n_dofs: int,
    config: LinearSolverConfig,
    *,
    is_csr: bool,
    symmetric: bool,
    block_size: int,
    has_diag: bool,
    has_nodal_blocks: bool,
    reuse_operator: bool,
    traced: bool,
) -> tuple[str, str]:
    """Resolve ``method="auto"`` and ``preconditioner="auto"`` for GPU linear solves."""
    if config.method == "auto":
        if is_csr and n_dofs <= 512:
            method = "direct"
        elif symmetric:
            method = "cg"
        else:
            method = "gmres"
    else:
        method = config.method

    if method == "direct":
        return "direct", "none"

    prec = config.preconditioner
    if prec == "auto":
        if is_csr:
            if not symmetric:
                prec = "block_jacobi" if block_size > 1 else "jacobi"
            elif traced:
                prec = "chebyshev"
            elif reuse_operator or n_dofs > 100_000:
                prec = "amg"
            else:
                prec = "chebyshev"
        else:
            if block_size > 1 and has_nodal_blocks:
                prec = "block_jacobi"
            elif has_diag:
                prec = "jacobi"
            else:
                prec = "none"

    return method, prec


def solve_linear(
    A_or_matvec: CSRMatrix | Callable[[jax.Array], jax.Array],
    b: jax.Array,
    config: LinearSolverConfig | None = None,
    *,
    x0: jax.Array | None = None,
    preconditioner: Any = None,
    symmetric: bool = True,
    block_size: int = 1,
    diag: jax.Array | None = None,
    diag_idx: jax.Array | None = None,
    rows: jax.Array | None = None,
    nodal_blocks: jax.Array | None = None,
    constrained_mask: jax.Array | None = None,
    near_nullspace: np.ndarray | None = None,
    reuse_operator: bool = False,
    transpose_matvec: Callable[[jax.Array], jax.Array] | None = None,
    amg_hierarchy: AMGSymbolicHierarchy | None = None,
) -> tuple[jax.Array, LinearSolveInfo]:
    """Unified entry point dispatching to CG, GMRES, or Direct GPU solvers."""
    cfg = LinearSolverConfig() if config is None else config
    b = jnp.asarray(b)
    n_dofs = int(b.shape[0])
    is_csr = isinstance(A_or_matvec, CSRMatrix)
    traced = _is_traced(b, A_or_matvec if is_csr else None)

    method, prec_name = resolve_solver_choices(
        n_dofs=n_dofs,
        config=cfg,
        is_csr=is_csr,
        symmetric=symmetric,
        block_size=block_size,
        has_diag=(diag is not None),
        has_nodal_blocks=(nodal_blocks is not None),
        reuse_operator=reuse_operator,
        traced=traced,
    )

    if method == "direct":
        if not is_csr:
            raise ValueError("Direct solver requires a CSRMatrix operator.")
        return solve_direct(A_or_matvec, b, symmetric=symmetric)

    matvec = A_or_matvec.matvec if is_csr else A_or_matvec

    if preconditioner is not None:
        M = preconditioner
        prec_label = _preconditioner_label(preconditioner)
    else:
        M = build_jax_preconditioner(
            prec_name,
            A_or_matvec,
            block_size=block_size,
            diag=diag,
            diag_idx=diag_idx,
            rows=rows,
            nodal_blocks=nodal_blocks,
            constrained_mask=constrained_mask,
            near_nullspace=near_nullspace,
            amg_hierarchy=amg_hierarchy,
        )
        prec_label = prec_name

    if method == "cg":
        return solve_cg(
            matvec,
            b,
            x0=x0,
            M=M,
            rtol=cfg.rtol,
            atol=cfg.atol,
            max_iter=cfg.max_iter,
            preconditioner_name=prec_label,
        )
    if method == "gmres":
        return solve_gmres(
            matvec,
            b,
            x0=x0,
            M=M,
            rtol=cfg.rtol,
            atol=cfg.atol,
            restart=cfg.gmres_restart,
            max_iter=cfg.max_iter,
            transpose_matvec=transpose_matvec,
            preconditioner_name=prec_label,
        )
    raise ValueError(f"Unknown linear solver method: {method!r}")
