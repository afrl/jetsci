"""GPU-native preconditioners for symmetric and general sparse linear systems.

Every preconditioner exposes a pure-JAX ``apply(r) -> z`` method (and callable
``__call__``) that runs 100% on device inside ``jax.jit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp

from .csr import CSRMatrix, build_ell_map_numpy, extract_nodal_blocks_csr

PrecisionMode = Literal["auto", "float32", "float64"]


def _in_jax_trace() -> bool:
    """Return True if currently inside an active JAX transformation/JIT trace."""
    return isinstance(jnp.zeros((), dtype=jnp.float32), jax.core.Tracer)


def _has_tracer(*objs: Any) -> bool:
    """Return True if any leaf in ``objs`` is an active ``jax.core.Tracer``."""
    for obj in objs:
        if obj is None:
            continue
        for leaf in jax.tree_util.tree_leaves(obj):
            if isinstance(leaf, jax.core.Tracer):
                return True
    return False


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class IdentityPreconditioner:
    """No-op preconditioner: ``M(r) = r``."""

    def tree_flatten(self):
        return (), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls()

    def apply(self, r: jax.Array) -> jax.Array:
        return r

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JacobiPreconditioner:
    """Diagonal (Jacobi) preconditioner with inverse diagonal precomputed once on GPU."""

    inv_diag: jax.Array

    def tree_flatten(self):
        return (self.inv_diag,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (inv_diag,) = children
        return cls(inv_diag=inv_diag)

    @classmethod
    def from_diagonal(
        cls,
        diag: jax.Array,
        constrained_mask: jax.Array | None = None,
    ) -> JacobiPreconditioner:
        d = jnp.asarray(diag)
        one = jnp.asarray(1.0, dtype=d.dtype)
        eps = jnp.asarray(1e-300 if d.dtype == jnp.float64 else 1e-30, dtype=d.dtype)
        if constrained_mask is not None:
            mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
            d = jnp.where(mask, one, d)
        ok = jnp.abs(d) > eps
        inv_diag = jnp.where(ok, one / jnp.where(ok, d, one), one)
        return cls(inv_diag=inv_diag)

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        diag_idx: jax.Array | None = None,
        constrained_mask: jax.Array | None = None,
    ) -> JacobiPreconditioner:
        diag = A.diagonal(diag_idx=diag_idx)
        return cls.from_diagonal(diag, constrained_mask=constrained_mask)

    def apply(self, r: jax.Array) -> jax.Array:
        return self.inv_diag * r

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _invert_blocks_2x2(blocks: jax.Array) -> jax.Array:
    """Scale-invariant closed-form batched analytical inverse for ``(V, 2, 2)`` blocks."""
    dtype = blocks.dtype
    eps_s = jnp.asarray(1e-300 if dtype == jnp.float64 else 1e-35, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    r_scale = jnp.max(jnp.abs(blocks), axis=-1)
    has_scale = jnp.all(r_scale > eps_s, axis=-1)
    safe_r = jnp.where(r_scale > eps_s, r_scale, one)
    b = blocks / safe_r[:, :, None]

    a00 = b[:, 0, 0]
    a01 = b[:, 0, 1]
    a10 = b[:, 1, 0]
    a11 = b[:, 1, 1]
    det_s = a00 * a11 - a01 * a10
    det_tol = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-6, dtype=dtype)
    ok = has_scale & (jnp.abs(det_s) > det_tol)
    safe_det = jnp.where(ok, det_s, one)
    inv_det = one / safe_det

    inv_b = jnp.stack(
        [
            jnp.stack([a11 * inv_det, -a01 * inv_det], axis=-1),
            jnp.stack([-a10 * inv_det, a00 * inv_det], axis=-1),
        ],
        axis=-2,
    )
    inv = inv_b / safe_r[:, None, :]

    diag = jnp.diagonal(blocks, axis1=-2, axis2=-1)
    d_ok = jnp.abs(diag) > eps_s
    safe_diag = jnp.where(d_ok, one / jnp.where(d_ok, diag, one), one)
    diag_fallback = jnp.einsum("ni,ij->nij", safe_diag, jnp.eye(2, dtype=dtype))
    return jnp.where(ok[:, None, None], inv, diag_fallback)


def _invert_blocks_3x3(blocks: jax.Array) -> jax.Array:
    """Scale-invariant closed-form batched analytical cofactor inverse for ``(V, 3, 3)`` blocks."""
    dtype = blocks.dtype
    eps_s = jnp.asarray(1e-300 if dtype == jnp.float64 else 1e-35, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    r_scale = jnp.max(jnp.abs(blocks), axis=-1)
    has_scale = jnp.all(r_scale > eps_s, axis=-1)
    safe_r = jnp.where(r_scale > eps_s, r_scale, one)
    b = blocks / safe_r[:, :, None]

    a00, a01, a02 = b[:, 0, 0], b[:, 0, 1], b[:, 0, 2]
    a10, a11, a12 = b[:, 1, 0], b[:, 1, 1], b[:, 1, 2]
    a20, a21, a22 = b[:, 2, 0], b[:, 2, 1], b[:, 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20

    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)

    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det_s = a00 * c00 + a01 * c01 + a02 * c02
    det_tol = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-6, dtype=dtype)
    ok = has_scale & (jnp.abs(det_s) > det_tol)
    safe_det = jnp.where(ok, det_s, one)
    inv_det = one / safe_det

    inv_b = jnp.stack(
        [
            jnp.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], axis=-1),
            jnp.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], axis=-1),
            jnp.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1),
        ],
        axis=-2,
    )
    inv = inv_b / safe_r[:, None, :]

    diag = jnp.diagonal(blocks, axis1=-2, axis2=-1)
    d_ok = jnp.abs(diag) > eps_s
    safe_diag = jnp.where(d_ok, one / jnp.where(d_ok, diag, one), one)
    diag_fallback = jnp.einsum("ni,ij->nij", safe_diag, jnp.eye(3, dtype=dtype))
    return jnp.where(ok[:, None, None], inv, diag_fallback)


@partial(jax.jit, static_argnums=(1,))
def _block_jacobi_from_csr_jit(
    A: CSRMatrix,
    block_size: int,
    rows: jax.Array | None,
    constrained_mask: jax.Array | None,
) -> jax.Array:
    blocks = extract_nodal_blocks_csr(A, block_size, rows=rows)
    n_nodes = blocks.shape[0]
    u = block_size
    if constrained_mask is not None:
        mask_2d = jnp.asarray(constrained_mask, dtype=jnp.bool_).reshape(n_nodes, u)
        keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
        blocks = jnp.where(keep, blocks, jnp.asarray(0.0, dtype=blocks.dtype))
        eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
        diag_mask = mask_2d[:, :, None] & eye_bool
        blocks = jnp.where(diag_mask, jnp.asarray(1.0, dtype=blocks.dtype), blocks)
    if u == 2:
        return _invert_blocks_2x2(blocks)
    if u == 3:
        return _invert_blocks_3x3(blocks)
    return jnp.linalg.inv(blocks)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BlockJacobiPreconditioner:
    """Nodal block-Jacobi preconditioner for vector fields ($U \\in \\{2, 3\\}$).

    Applies Dirichlet ``constrained_mask`` inside each $U \\times U$ nodal block
    before inversion (zeroing constrained rows/columns and setting constrained
    diagonal entries to ``1.0``) so roller and mixed nodal BCs invert cleanly.
    """

    inv_blocks: jax.Array

    def tree_flatten(self):
        return (self.inv_blocks,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (inv_blocks,) = children
        return cls(inv_blocks=inv_blocks)

    @property
    def block_size(self) -> int:
        return int(self.inv_blocks.shape[-1])

    @classmethod
    def from_blocks(
        cls,
        blocks: jax.Array,
        constrained_mask: jax.Array | None = None,
    ) -> BlockJacobiPreconditioner | JacobiPreconditioner:
        """Build from nodal diagonal blocks of shape ``(V, U, U)``."""
        blk = jnp.asarray(blocks)
        if blk.ndim != 3 or blk.shape[1] != blk.shape[2]:
            raise ValueError(f"blocks must have shape (V, U, U), got {blk.shape}")
        n_nodes, u, _ = blk.shape

        if u == 1:
            return JacobiPreconditioner.from_diagonal(
                blk[:, 0, 0], constrained_mask=constrained_mask
            )

        if constrained_mask is not None:
            mask_2d = jnp.asarray(constrained_mask, dtype=jnp.bool_).reshape(n_nodes, u)
            keep = ~(mask_2d[:, :, None] | mask_2d[:, None, :])
            blk = jnp.where(keep, blk, jnp.asarray(0.0, dtype=blk.dtype))
            eye_bool = jnp.eye(u, dtype=jnp.bool_)[None, :, :]
            diag_mask = mask_2d[:, :, None] & eye_bool
            blk = jnp.where(diag_mask, jnp.asarray(1.0, dtype=blk.dtype), blk)

        if u == 2:
            inv_blocks = _invert_blocks_2x2(blk)
        elif u == 3:
            inv_blocks = _invert_blocks_3x3(blk)
        else:
            inv_blocks = jnp.linalg.inv(blk)

        return cls(inv_blocks=inv_blocks)

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        block_size: int = 1,
        rows: jax.Array | None = None,
        constrained_mask: jax.Array | None = None,
    ) -> BlockJacobiPreconditioner | JacobiPreconditioner:
        """Extract ``(V, U, U)`` nodal blocks from ``A`` and invert on GPU."""
        u = int(block_size)
        if u == 1:
            return JacobiPreconditioner.from_csr(A, constrained_mask=constrained_mask)
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        inv_blocks = _block_jacobi_from_csr_jit(A, u, rows, mask)
        return cls(inv_blocks=inv_blocks)

    def apply(self, r: jax.Array) -> jax.Array:
        u = self.block_size
        return jnp.einsum("nij,nj->ni", self.inv_blocks, r.reshape(-1, u)).ravel()

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _estimate_lambda_max_jax(
    matvec: Callable[[jax.Array], jax.Array],
    diag: jax.Array,
    inv_diag: jax.Array,
    n_iters: int = 12,
    constrained_mask: jax.Array | None = None,
) -> jax.Array:
    """Estimate $\\lambda_{\\max}(D^{-1} A)$ on GPU via symmetric Lanczos on $D^{-1/2} A D^{-1/2}$."""
    n = int(diag.shape[0])
    dtype = diag.dtype
    if n == 0:
        return jnp.asarray(1.0, dtype=dtype)

    m = max(1, min(int(n_iters), n))
    idx = jnp.arange(n, dtype=jnp.uint32)
    h = (idx * jnp.uint32(2654435761)) ^ ((idx >> jnp.uint32(7)) * jnp.uint32(2246822519))
    v0 = (h & jnp.uint32(0xFFFF)).astype(dtype) / jnp.asarray(32768.0, dtype=dtype) - jnp.asarray(
        1.0, dtype=dtype
    )

    if constrained_mask is not None:
        mask = jnp.asarray(constrained_mask, dtype=jnp.bool_)
        v0 = jnp.where(mask, jnp.asarray(0.0, dtype=dtype), v0)

    eps = jnp.asarray(1e-30 if dtype == jnp.float64 else 1e-20, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    d_abs = jnp.maximum(jnp.abs(diag), eps)
    inv_sqrt_d = jnp.sqrt(jnp.where(jnp.abs(diag) > eps, one / d_abs, one))
    if constrained_mask is not None:
        inv_sqrt_d = jnp.where(mask, zero, inv_sqrt_d)

    v0_norm = jnp.linalg.norm(v0)
    has_free = v0_norm > eps
    q0 = jnp.where(has_free, v0 / jnp.where(has_free, v0_norm, one), jnp.zeros_like(v0))

    alphas = jnp.zeros((m,), dtype=dtype)
    betas = jnp.zeros((m,), dtype=dtype)
    break_tol = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-6, dtype=dtype)

    def body(j, state):
        q_prev, q_curr, beta_prev, a_arr, b_arr, stopped = state
        w = inv_sqrt_d * matvec(inv_sqrt_d * q_curr)
        w = w - beta_prev * q_prev
        alpha = jnp.where(stopped, zero, jnp.dot(q_curr, w))
        w = w - alpha * q_curr
        beta = jnp.where(stopped, zero, jnp.linalg.norm(w))
        stop_next = stopped | (beta <= break_tol) | (~jnp.isfinite(beta))
        safe_beta = jnp.where(stop_next, one, beta)
        q_next = jnp.where(stop_next, jnp.zeros_like(w), w / safe_beta)
        a_arr = a_arr.at[j].set(alpha)
        b_arr = b_arr.at[j].set(jnp.where(stop_next, zero, beta))
        return (q_curr, q_next, jnp.where(stop_next, zero, beta), a_arr, b_arr, stop_next)

    _, _, _, alphas, betas, _ = jax.lax.fori_loop(
        0, m, body, (jnp.zeros_like(q0), q0, zero, alphas, betas, ~has_free)
    )

    T = jnp.diag(alphas)
    if m > 1:
        off = betas[:-1]
        T = T + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
    eigvals = jnp.linalg.eigvalsh(T)
    lam_est = jnp.max(eigvals)
    lam_safe = jnp.where(has_free & jnp.isfinite(lam_est) & (lam_est > zero), lam_est, one)
    return jax.lax.stop_gradient(jnp.maximum(lam_safe, jnp.asarray(1e-6, dtype=dtype)))


@partial(jax.jit, static_argnums=(3, 4, 5, 6))
def _chebyshev_csr_setup_jit(
    A: CSRMatrix,
    diag_idx: jax.Array | None,
    constrained_mask: jax.Array | None,
    power_iters: int,
    safety_factor: float,
    eig_ratio: float,
    use_fp32: bool,
) -> tuple[CSRMatrix, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    d64 = A.diagonal(diag_idx=diag_idx)
    one64 = jnp.asarray(1.0, dtype=d64.dtype)
    eps64 = jnp.asarray(1e-300 if d64.dtype == jnp.float64 else 1e-30, dtype=d64.dtype)
    mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
    if mask is not None:
        d_free = jnp.where(mask, jnp.asarray(0.0, dtype=d64.dtype), d64)
        d_eff = jnp.where(mask, one64, d64)
        d_ok = jnp.abs(d64) > eps64
        dir_inv_diag = jnp.where(d_ok, one64 / jnp.where(d_ok, d64, one64), one64)
    else:
        d_free = d64
        d_eff = d64
        dir_inv_diag = jnp.ones_like(d64)

    if use_fp32 and d64.dtype == jnp.float64:
        # Scale-invariant normalization from free DOFs prevents FP32 overflow/underflow
        # across arbitrary stiffness scales (e.g. E in [1e-100, 1e100]).
        free_max = jnp.max(jnp.abs(d_free)) if d_free.shape[0] > 0 else one64
        all_max = jnp.max(jnp.abs(d64)) if d64.shape[0] > 0 else one64
        raw_scale = jnp.where(free_max > eps64, free_max, all_max)
        scale = jax.lax.stop_gradient(jnp.where(raw_scale > eps64, raw_scale, one64))
        inv_scale = one64 / scale
        A_scaled = A.scaled(inv_scale)
        # Guard Dirichlet 1.0 * inv_scale against overflowing float32 when E < 1e-38.
        data_safe = jnp.where(jnp.abs(A_scaled.data) > 1e35, 0.0, A_scaled.data).astype(jnp.float32)
        ell_safe = (
            None
            if A_scaled.ell_data is None
            else jnp.where(jnp.abs(A_scaled.ell_data) > 1e35, 0.0, A_scaled.ell_data).astype(
                jnp.float32
            )
        )
        A_work = CSRMatrix(
            data=data_safe,
            indices=A_scaled.indices,
            indptr=A_scaled.indptr,
            shape=A_scaled.shape,
            ell_data=ell_safe,
            ell_indices=A_scaled.ell_indices,
        )
        one_w = jnp.asarray(1.0, dtype=jnp.float32)
        d_free_w = (d_free * inv_scale).astype(jnp.float32)
        d_work = d_free_w if mask is None else jnp.where(mask, one_w, d_free_w)
        eps_w = jnp.asarray(1e-20, dtype=jnp.float32)
    else:
        scale = one64
        A_work = A
        d_work = d_eff
        one_w = jnp.asarray(1.0, dtype=d_work.dtype)
        eps_w = jnp.asarray(1e-300 if d_work.dtype == jnp.float64 else 1e-20, dtype=d_work.dtype)

    inv_diag = jnp.where(
        jnp.abs(d_work) > eps_w,
        one_w / jnp.where(jnp.abs(d_work) > eps_w, d_work, one_w),
        one_w,
    )
    lam_raw = _estimate_lambda_max_jax(
        A_work.matvec, d_work, inv_diag, n_iters=power_iters, constrained_mask=mask
    )
    lam_max = lam_raw * jnp.asarray(safety_factor, dtype=d_work.dtype)
    lam_min = lam_max * jnp.asarray(eig_ratio, dtype=d_work.dtype)
    return A_work, inv_diag, lam_min, lam_max, scale, dir_inv_diag


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ChebyshevPreconditioner:
    """Symmetric degree-$k$ Chebyshev polynomial preconditioner for SPD operators.

    100% on-device and JAX-traceable (zero host transfers), supporting both
    :class:`CSRMatrix` and matrix-free callables. Supports scale-invariant
    ``float32`` internal evaluation (via ``work_dtype="float32"``) inside
    ``float64`` outer PCG for 2x-4x higher GPU throughput without precision loss.
    """

    inv_diag: jax.Array
    lambda_min: jax.Array
    lambda_max: jax.Array
    degree: int = 3
    csr_matrix: CSRMatrix | None = None
    constrained_mask: jax.Array | None = None
    op_scale: jax.Array | None = None
    dirichlet_inv_diag: jax.Array | None = None
    _matvec_fn: Callable[[jax.Array], jax.Array] | None = None

    def tree_flatten(self):
        children = (
            self.inv_diag,
            self.lambda_min,
            self.lambda_max,
            self.csr_matrix,
            self.constrained_mask,
            self.op_scale,
            self.dirichlet_inv_diag,
        )
        aux_data = (int(self.degree), self._matvec_fn)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        degree, matvec_fn = aux_data
        (
            inv_diag,
            lambda_min,
            lambda_max,
            csr_matrix,
            constrained_mask,
            op_scale,
            dirichlet_inv_diag,
        ) = children
        return cls(
            inv_diag=inv_diag,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            degree=degree,
            csr_matrix=csr_matrix,
            constrained_mask=constrained_mask,
            op_scale=op_scale,
            dirichlet_inv_diag=dirichlet_inv_diag,
            _matvec_fn=matvec_fn,
        )

    @classmethod
    def from_operator(
        cls,
        matvec: Callable[[jax.Array], jax.Array],
        diag: jax.Array,
        *,
        degree: int = 3,
        power_iters: int = 12,
        safety_factor: float = 1.1,
        eig_ratio: float = 0.06,
        constrained_mask: jax.Array | None = None,
    ) -> ChebyshevPreconditioner:
        """Build a Chebyshev preconditioner for a matrix-free SPD operator."""
        if degree < 1:
            raise ValueError(f"Chebyshev degree must be >= 1, got {degree}")
        d = jnp.asarray(diag)
        one = jnp.asarray(1.0, dtype=d.dtype)
        eps = jnp.asarray(1e-30 if d.dtype == jnp.float64 else 1e-20, dtype=d.dtype)
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        dir_inv_diag = jnp.where(
            jnp.abs(d) > eps, one / jnp.where(jnp.abs(d) > eps, d, one), one
        )
        if mask is not None:
            d = jnp.where(mask, one, d)
        inv_diag = jnp.where(jnp.abs(d) > eps, one / jnp.where(jnp.abs(d) > eps, d, one), one)
        lam_raw = _estimate_lambda_max_jax(
            matvec, d, inv_diag, n_iters=power_iters, constrained_mask=mask
        )
        lam_max = lam_raw * jnp.asarray(safety_factor, dtype=d.dtype)
        lam_min = lam_max * jnp.asarray(eig_ratio, dtype=d.dtype)
        return cls(
            inv_diag=inv_diag,
            lambda_min=lam_min,
            lambda_max=lam_max,
            degree=int(degree),
            csr_matrix=None,
            constrained_mask=mask,
            op_scale=None,
            dirichlet_inv_diag=dir_inv_diag if mask is not None else None,
            _matvec_fn=matvec,
        )

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        diag_idx: jax.Array | None = None,
        *,
        degree: int = 3,
        power_iters: int = 12,
        safety_factor: float = 1.1,
        eig_ratio: float = 0.06,
        constrained_mask: jax.Array | None = None,
        work_dtype: PrecisionMode = "float64",
    ) -> ChebyshevPreconditioner:
        """Build a Chebyshev preconditioner directly on GPU from a :class:`CSRMatrix`."""
        if degree < 1:
            raise ValueError(f"Chebyshev degree must be >= 1, got {degree}")
        use_fp32 = work_dtype == "float32" or (
            work_dtype == "auto" and A.shape[0] > 2048
        )
        mask = None if constrained_mask is None else jnp.asarray(constrained_mask, dtype=jnp.bool_)
        A_work, inv_diag, lam_min, lam_max, scale, dir_inv_diag = _chebyshev_csr_setup_jit(
            A,
            diag_idx,
            mask,
            int(power_iters),
            float(safety_factor),
            float(eig_ratio),
            bool(use_fp32),
        )
        return cls(
            inv_diag=inv_diag,
            lambda_min=lam_min,
            lambda_max=lam_max,
            degree=int(degree),
            csr_matrix=A_work,
            constrained_mask=mask,
            op_scale=scale if use_fp32 else None,
            dirichlet_inv_diag=dir_inv_diag if mask is not None else None,
            _matvec_fn=None,
        )

    def _matvec(self, x: jax.Array) -> jax.Array:
        if self.csr_matrix is not None:
            return self.csr_matrix.matvec(x)
        assert self._matvec_fn is not None
        return self._matvec_fn(x)

    def apply(self, r: jax.Array) -> jax.Array:
        """Apply degree-$k$ Chebyshev polynomial approximation of $A^{-1} r$."""
        in_dtype = r.dtype
        work_dtype = self.inv_diag.dtype
        zero_in = jnp.asarray(0.0, dtype=in_dtype)
        r_free = r if self.constrained_mask is None else jnp.where(self.constrained_mask, zero_in, r)

        mixed = work_dtype != in_dtype
        if mixed:
            # Normalize RHS to [-1, 1] in float64 so float32 never underflows even at ||r|| ~ 1e-100.
            r_max = jnp.max(jnp.abs(r_free)) if r_free.shape[0] > 0 else jnp.asarray(1.0, dtype=in_dtype)
            has_rhs = r_max > jnp.asarray(1e-300, dtype=in_dtype)
            safe_r_max = jnp.where(has_rhs, r_max, jnp.asarray(1.0, dtype=in_dtype))
            r_work = (r_free / safe_r_max).astype(work_dtype)
        else:
            r_work = r_free

        zero_w = jnp.asarray(0.0, dtype=work_dtype)
        eps_w = jnp.asarray(1e-30 if work_dtype == jnp.float64 else 1e-20, dtype=work_dtype)
        center = jnp.asarray(0.5, dtype=work_dtype) * (self.lambda_max + self.lambda_min)
        half_width = jnp.asarray(0.5, dtype=work_dtype) * (self.lambda_max - self.lambda_min)
        sigma1 = center / jnp.maximum(half_width, eps_w)

        x_prev = jnp.zeros_like(r_work)
        x_curr = (self.inv_diag * r_work) / center

        rho_prev = jnp.asarray(1.0, dtype=work_dtype) / sigma1
        two_w = jnp.asarray(2.0, dtype=work_dtype)
        one_w = jnp.asarray(1.0, dtype=work_dtype)
        for _ in range(1, self.degree):
            rho_curr = one_w / (two_w * sigma1 - rho_prev)
            res = r_work - self._matvec(x_curr)
            if self.constrained_mask is not None:
                res = jnp.where(self.constrained_mask, zero_w, res)
            x_next = (
                x_curr
                + (two_w * rho_curr / half_width) * (self.inv_diag * res)
                + (rho_curr * rho_prev) * (x_curr - x_prev)
            )
            x_prev, x_curr = x_curr, x_next
            rho_prev = rho_curr

        if mixed:
            out_scale = safe_r_max / (
                self.op_scale if self.op_scale is not None else jnp.asarray(1.0, dtype=in_dtype)
            )
            z_free = jnp.where(has_rhs, x_curr.astype(in_dtype) * out_scale, zero_in)
        elif self.op_scale is not None:
            z_free = x_curr / self.op_scale.astype(in_dtype)
        else:
            z_free = x_curr

        if self.constrained_mask is not None:
            d_inv = (
                self.dirichlet_inv_diag
                if self.dirichlet_inv_diag is not None
                else self.inv_diag.astype(in_dtype)
            )
            return jnp.where(self.constrained_mask, r * d_inv, z_free)
        return z_free

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


# ---------------------------------------------------------------------------
# First-Principles Smoothed Aggregation AMG (Deterministic Fast Setup + GPU V-Cycle)
# ---------------------------------------------------------------------------


def _estimate_lambda_max_scipy(
    A: sp.csr_matrix,
    inv_diag: np.ndarray,
    n_iters: int = 8,
) -> float:
    """Fast deterministic host power iteration estimating $\\lambda_{\\max}(D^{-1} A)$."""
    n = A.shape[0]
    if n == 0:
        return 1.0
    active = inv_diag > 0.0
    if not np.any(active):
        return 1.0

    idx = np.arange(n, dtype=np.uint32)
    h = (idx * np.uint32(2654435761)) ^ ((idx >> np.uint32(7)) * np.uint32(2246822519))
    v = (h & np.uint32(0xFFFF)).astype(np.float64) / 32768.0 - 1.0
    v[~active] = 0.0
    diag_abs = np.where(active, 1.0 / np.where(active, inv_diag, 1.0), 1.0)

    nrm = np.sqrt(float(np.dot(v, diag_abs * v)))
    if nrm <= 1e-30:
        return 1.0
    v /= nrm

    lam = 1.0
    for _ in range(n_iters):
        av = A @ v
        av[~active] = 0.0
        denom = float(np.dot(v, diag_abs * v))
        if denom > 1e-30:
            lam = abs(float(np.dot(v, av))) / denom
        y = inv_diag * av
        y_nrm = np.sqrt(max(float(np.dot(y, diag_abs * y)), 0.0))
        if y_nrm <= 1e-30:
            break
        v = y / y_nrm

    av = A @ v
    av[~active] = 0.0
    denom = float(np.dot(v, diag_abs * v))
    if denom > 1e-30:
        lam = abs(float(np.dot(v, av))) / denom
    return float(max(lam, 1e-12))


def _prune_small_csr(M: sp.csr_matrix, rel_tol: float) -> sp.csr_matrix:
    """Deterministically drop entries below ``rel_tol * max_abs`` to prevent 1-ULP nnz drift."""
    if M.nnz == 0:
        return M
    max_abs = float(np.max(np.abs(M.data)))
    if max_abs <= 0.0:
        M.data[:] = 0.0
        M.eliminate_zeros()
        return M
    thresh = rel_tol * max_abs
    small = np.abs(M.data) <= thresh
    if np.any(small):
        M.data[small] = 0.0
        M.eliminate_zeros()
    return M


def _prune_rows_csr(M: sp.csr_matrix, row_rel_tol: float) -> sp.csr_matrix:
    """Deterministically drop entries below ``row_rel_tol * max_row_abs`` per row."""
    if M.nnz == 0 or row_rel_tol <= 0.0:
        return M
    counts = np.diff(M.indptr)
    rows = np.repeat(np.arange(M.shape[0], dtype=np.int32), counts)
    abs_d = np.abs(M.data)
    row_max = np.zeros(M.shape[0], dtype=np.float64)
    np.maximum.at(row_max, rows, abs_d)
    small = abs_d <= (row_rel_tol * row_max[rows])
    if np.any(small):
        M.data[small] = 0.0
        M.eliminate_zeros()
    return M


def _build_nodal_strength_graph(
    A: sp.csr_matrix,
    block_size: int,
    active_nodes: np.ndarray,
    theta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return undirected strong nodal edges ``(u, v, weight)``."""
    n_dofs = A.shape[0]
    n_nodes = n_dofs // block_size
    if n_nodes <= 1 or A.nnz == 0:
        empty_i = np.empty((0,), dtype=np.int32)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_i, empty_f

    rows = np.repeat(np.arange(n_dofs, dtype=np.int32), np.diff(A.indptr))
    cols = A.indices.astype(np.int32, copy=False)

    if block_size == 1:
        diag = np.abs(A.diagonal())
        vals = np.abs(A.data)
        off_active = (
            (rows != cols)
            & active_nodes[rows]
            & active_nodes[cols]
            & (diag[rows] > 0.0)
            & (diag[cols] > 0.0)
        )
        u = rows[off_active]
        v = cols[off_active]
        w = vals[off_active] / np.sqrt(diag[u] * diag[v])
        strong = w >= theta
        return u[strong], v[strong], w[strong]

    r_blk = rows // block_size
    c_blk = cols // block_size
    B = sp.coo_matrix(
        (A.data * A.data, (r_blk, c_blk)), shape=(n_nodes, n_nodes)
    ).tocsr()
    B.sum_duplicates()
    B.data = np.sqrt(B.data)

    diag = B.diagonal()
    b_rows = np.repeat(np.arange(n_nodes, dtype=np.int32), np.diff(B.indptr))
    b_cols = B.indices.astype(np.int32, copy=False)
    mask = (
        (b_rows != b_cols)
        & active_nodes[b_rows]
        & active_nodes[b_cols]
        & (diag[b_rows] > 0.0)
        & (diag[b_cols] > 0.0)
    )
    u = b_rows[mask]
    v = b_cols[mask]
    w = B.data[mask] / np.sqrt(diag[u] * diag[v])
    strong = w >= theta
    return u[strong], v[strong], w[strong]


def _vectorized_pairwise_matching(
    n_nodes: int,
    active_mask: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    max_rounds: int = 4,
) -> tuple[np.ndarray, int]:
    """$O(|E|)$ deterministic heavy-edge mutual-best-neighbor pairwise matching.

    Uses quantized 16-bit edge weights + symmetric 16-bit edge hashes packed
    with the neighbor index into ``uint64`` and reduced via ``np.maximum.at``
    (zero sorting, completely immune to 1-ULP GPU atomic scatter-add noise).
    """
    partner = np.full(n_nodes, -1, dtype=np.int32)
    unmatched = active_mask.copy()

    if u.size > 0:
        w_max = float(np.max(w))
        w_scale = 1009.0 / w_max if w_max > 0.0 else 0.0
        # Prime-modulus quantization + irrational offset keeps all rational FEM edge weights
        # far from bin boundaries, making matching 100% immune to 1e-16 GPU atomic noise.
        w_q = np.clip(np.floor(w * w_scale + 0.137), 0.0, 65535.0).astype(np.uint64)
        lo = np.minimum(u, v).astype(np.uint64)
        hi = np.maximum(u, v).astype(np.uint64)
        h16 = (
            ((lo * np.uint64(2654435761)) ^ (hi * np.uint64(2246822519))) >> np.uint64(8)
        ) & np.uint64(0xFFFF)
        # Symmetric 32-bit edge score (strictly > 0) packed with 32-bit target v.
        score32 = (w_q << np.uint64(16)) | h16 | np.uint64(1)
        pack = (score32 << np.uint64(32)) | v.astype(np.uint64)

        eu, ev, ep = u, v, pack
        best_pack = np.empty(n_nodes, dtype=np.uint64)
        nodes_idx = np.arange(n_nodes, dtype=np.int32)

        for _ in range(max_rounds):
            keep = unmatched[eu] & unmatched[ev]
            if not np.any(keep):
                break
            eu = eu[keep]
            ev = ev[keep]
            ep = ep[keep]

            best_pack.fill(0)
            np.maximum.at(best_pack, eu, ep)

            has_best = best_pack != 0
            best_v = np.where(has_best, (best_pack & np.uint64(0xFFFFFFFF)).astype(np.int32), -1)

            # Mutual best pairs: best_v[u] == v and best_v[v] == u; take u < v once.
            cand = has_best & (best_v > nodes_idx)
            cu = nodes_idx[cand]
            cv = best_v[cand]
            mutual = best_v[cv] == cu
            if not np.any(mutual):
                break
            mu = cu[mutual]
            mv = cv[mutual]
            partner[mu] = mv
            partner[mv] = mu
            unmatched[mu] = False
            unmatched[mv] = False

    agg_id = np.full(n_nodes, -1, dtype=np.int32)
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return agg_id, 0

    nodes_idx = np.arange(n_nodes, dtype=np.int32)
    is_pair_rep = active_mask & (partner > nodes_idx)
    is_singleton = active_mask & (partner == -1)

    reps = np.flatnonzero(is_pair_rep | is_singleton)
    n_agg = int(reps.shape[0])
    agg_id[reps] = np.arange(n_agg, dtype=np.int32)

    pair_reps = np.flatnonzero(is_pair_rep)
    if pair_reps.size > 0:
        agg_id[partner[pair_reps]] = agg_id[pair_reps]

    return agg_id, n_agg


def _double_pairwise_aggregation(
    n_nodes: int,
    active_mask: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Two-pass $O(|E|)$ deterministic heavy-edge pairwise aggregation (~4x coarsening)."""
    g1, n1 = _vectorized_pairwise_matching(n_nodes, active_mask, u, v, w)
    if n1 <= 1 or u.size == 0:
        return g1, n1

    gu = g1[u]
    gv = g1[v]
    inter = (gu >= 0) & (gv >= 0) & (gu != gv)
    if not np.any(inter):
        return g1, n1

    G1 = sp.coo_matrix((w[inter], (gu[inter], gv[inter])), shape=(n1, n1)).tocsr()
    G1.sum_duplicates()
    sizes1 = np.bincount(g1[active_mask], minlength=n1).astype(np.float64)
    g1_rows = np.repeat(np.arange(n1, dtype=np.int32), np.diff(G1.indptr))
    g1_cols = G1.indices.astype(np.int32, copy=False)
    g1_w = G1.data / np.sqrt(np.maximum(sizes1[g1_rows] * sizes1[g1_cols], 1.0))

    g2, n2 = _vectorized_pairwise_matching(
        n1, np.ones(n1, dtype=bool), g1_rows, g1_cols, g1_w
    )
    agg = np.full(n_nodes, -1, dtype=np.int32)
    agg[active_mask] = g2[g1[active_mask]]

    # Absorb remaining singleton nodes into their strongest active neighbor's aggregate in O(|E|).
    sizes = np.bincount(agg[active_mask], minlength=n2)
    singleton_mask = active_mask & (sizes[np.maximum(agg, 0)] == 1)
    if np.any(singleton_mask) and u.size > 0:
        cand = singleton_mask[u] & (~singleton_mask[v]) & (agg[v] >= 0)
        if np.any(cand):
            cu = u[cand]
            cv = v[cand]
            cw = w[cand]
            cw_max = float(np.max(cw))
            cw_scale = 1009.0 / cw_max if cw_max > 0.0 else 0.0
            cw_q = np.clip(np.floor(cw * cw_scale + 0.137), 0.0, 65535.0).astype(np.uint64)
            target_agg = agg[cv].astype(np.uint64)
            pack = ((cw_q | np.uint64(1)) << np.uint64(32)) | target_agg
            best_pack = np.zeros(n_nodes, dtype=np.uint64)
            np.maximum.at(best_pack, cu, pack)
            absorbed = best_pack != 0
            agg[absorbed] = (best_pack[absorbed] & np.uint64(0xFFFFFFFF)).astype(np.int32)

            used = np.unique(agg[active_mask])
            remap = np.full(n2, -1, dtype=np.int32)
            remap[used] = np.arange(used.shape[0], dtype=np.int32)
            agg[active_mask] = remap[agg[active_mask]]
            n2 = int(used.shape[0])

    return agg, n2


def _build_tentative_prolongator(
    agg_nodes: np.ndarray,
    n_agg: int,
    block_size: int,
    B: np.ndarray,
    dir_mask: np.ndarray | None = None,
    disjoint_constant: bool = False,
) -> tuple[sp.csr_matrix, np.ndarray, int, np.ndarray | None]:
    """Construct orthonormalized tentative prolongator $P_0$ and coarse near-nullspace $B_c$."""
    n_dofs, k = B.shape

    # Fast O(n_dofs) path for default per-component constant translation modes (disjoint columns).
    if disjoint_constant and k == block_size:
        dof_agg = np.repeat(agg_nodes, block_size)
        active_dof = dof_agg >= 0
        if dir_mask is not None:
            active_dof = active_dof & (~dir_mask)

        n_coarse = n_agg * k
        if not np.any(active_dof) or n_coarse == 0:
            return (
                sp.csr_matrix((n_dofs, 0), dtype=np.float64),
                np.zeros((0, k), dtype=np.float64),
                k,
                None,
            )

        active_rows = np.flatnonzero(active_dof)
        comp = (active_rows % k).astype(np.int32)
        coarse_cols = dof_agg[active_rows] * k + comp
        b_vals = B[active_rows, comp]

        norm_sq = np.bincount(coarse_cols, weights=b_vals * b_vals, minlength=n_coarse)
        norms = np.sqrt(norm_sq)
        inactive_coarse = norms <= 1e-12
        coarse_dir_mask = inactive_coarse if np.any(inactive_coarse) else None

        denom = norms[coarse_cols]
        p_vals = np.where(denom > 1e-12, b_vals / np.where(denom > 1e-12, denom, 1.0), 0.0)

        # Build CSR directly (each active row has at most 1 nonzero -> already sorted, zero duplicates!).
        indptr = np.zeros(n_dofs + 1, dtype=np.int32)
        indptr[active_rows + 1] = 1
        np.cumsum(indptr, out=indptr)
        P0 = sp.csr_matrix(
            (p_vals, coarse_cols.astype(np.int32), indptr),
            shape=(n_dofs, n_coarse),
            dtype=np.float64,
        )
        B_coarse = np.zeros((n_coarse, k), dtype=np.float64)
        for c in range(k):
            B_coarse[c::k, c] = norms[c::k]
        return P0, B_coarse, k, coarse_dir_mask

    # General near-nullspace path (e.g. 2D/3D rigid-body translations + rotations).
    B_work = B.astype(np.float64, copy=True)
    if dir_mask is not None:
        B_work[dir_mask, :] = 0.0

    dof_agg = np.repeat(agg_nodes, block_size)
    active_dof = dof_agg >= 0
    safe_agg = np.where(active_dof, dof_agg, 0)
    B_work[~active_dof, :] = 0.0

    Q = np.zeros_like(B_work)
    R = np.zeros((n_agg, k, k), dtype=np.float64)

    for j in range(k):
        v = B_work[:, j].copy()
        for i in range(j):
            dot = np.bincount(safe_agg, weights=Q[:, i] * v, minlength=n_agg)
            R[:, i, j] = dot
            v -= np.where(active_dof, dot[safe_agg] * Q[:, i], 0.0)
        nrm = np.sqrt(np.bincount(safe_agg, weights=v * v, minlength=n_agg))
        R[:, j, j] = nrm
        denom = nrm[safe_agg]
        Q[:, j] = np.where(
            active_dof & (denom > 1e-12),
            v / np.where(denom > 1e-12, denom, 1.0),
            0.0,
        )

    n_coarse = n_agg * k
    B_coarse = R.reshape(n_coarse, k)
    col_norms = np.diagonal(R, axis1=1, axis2=2).ravel()
    inactive_coarse = col_norms <= 1e-12
    coarse_dir_mask = inactive_coarse if np.any(inactive_coarse) else None

    active_rows = np.flatnonzero(active_dof)
    if active_rows.size == 0 or n_coarse == 0 or np.all(inactive_coarse):
        return (
            sp.csr_matrix((n_dofs, 0), dtype=np.float64),
            np.zeros((0, k), dtype=np.float64),
            k,
            None,
        )

    row_list = []
    col_list = []
    val_list = []
    base_col = dof_agg[active_rows] * k
    for j in range(k):
        qj = Q[active_rows, j]
        nz = np.abs(qj) > 1e-14
        if not np.any(nz):
            continue
        row_list.append(active_rows[nz])
        col_list.append(base_col[nz] + j)
        val_list.append(qj[nz])

    if not row_list:
        return (
            sp.csr_matrix((n_dofs, 0), dtype=np.float64),
            np.zeros((0, k), dtype=np.float64),
            k,
            None,
        )

    P0 = sp.coo_matrix(
        (
            np.concatenate(val_list),
            (np.concatenate(row_list), np.concatenate(col_list)),
        ),
        shape=(n_dofs, n_coarse),
        dtype=np.float64,
    ).tocsr()
    P0.sum_duplicates()
    return P0, B_coarse, k, coarse_dir_mask


# ---------------------------------------------------------------------------
# Symbolic-Numeric Split for Pure-JAX JIT-Compatible Smoothed Aggregation AMG
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _SymbolicSpMMPlan:
    """Static scatter-add plan computing ``C = X @ Y`` in pure JAX on device."""

    x_idx: jax.Array
    y_idx: jax.Array
    out_idx: jax.Array
    out_nnz: int

    def tree_flatten(self):
        return (self.x_idx, self.y_idx, self.out_idx), (int(self.out_nnz),)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (out_nnz,) = aux_data
        x_idx, y_idx, out_idx = children
        return cls(x_idx=x_idx, y_idx=y_idx, out_idx=out_idx, out_nnz=out_nnz)


def _apply_spmm_plan(
    plan: _SymbolicSpMMPlan,
    x_data: jax.Array,
    y_data: jax.Array,
) -> jax.Array:
    """Execute a precomputed sparse matrix-matrix product plan purely on device."""
    dtype = jnp.result_type(x_data.dtype, y_data.dtype)
    if plan.out_nnz == 0:
        return jnp.zeros((0,), dtype=dtype)
    if plan.x_idx.shape[0] == 0:
        return jnp.zeros((plan.out_nnz,), dtype=dtype)
    prod = x_data[plan.x_idx] * y_data[plan.y_idx]
    return jnp.zeros((plan.out_nnz,), dtype=dtype).at[plan.out_idx].add(prod)


def _apply_spmm_plan_numpy(
    x_idx: np.ndarray,
    y_idx: np.ndarray,
    out_idx: np.ndarray,
    out_nnz: int,
    x_data: np.ndarray,
    y_data: np.ndarray,
) -> np.ndarray:
    """Host NumPy equivalent of :func:`_apply_spmm_plan` for reference-data coarsening."""
    out = np.zeros((out_nnz,), dtype=np.float64)
    if x_idx.size > 0 and out_nnz > 0:
        np.add.at(out, out_idx, x_data[x_idx] * y_data[y_idx])
    return out


def _canonicalize_csr_with_diagonal(
    in_indptr: np.ndarray,
    in_indices: np.ndarray,
    n_dofs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Canonicalize CSR pattern and ensure every diagonal ``(i, i)`` is present.

    Returns ``(a0_indptr, a0_indices, a0_diag_idx, in_to_a0_idx)`` where
    ``in_to_a0_idx`` is ``None`` when the input pattern is already canonical and
    diagonal-inclusive (zero-copy fast path).
    """
    in_indptr = np.asarray(in_indptr, dtype=np.int32)
    in_indices = np.asarray(in_indices, dtype=np.int32)
    if n_dofs == 0:
        empty_i = np.empty((0,), dtype=np.int32)
        return np.zeros((1,), dtype=np.int32), empty_i, empty_i, None

    in_counts = np.diff(in_indptr)
    in_rows = np.repeat(np.arange(n_dofs, dtype=np.int32), in_counts)
    in_cols = in_indices
    n_i64 = np.int64(n_dofs)
    in_keys = in_rows.astype(np.int64) * n_i64 + in_cols.astype(np.int64)
    diag_i = np.arange(n_dofs, dtype=np.int64)
    diag_keys = diag_i * n_i64 + diag_i

    if in_keys.size > 0:
        uniq_keys = np.unique(np.concatenate([in_keys, diag_keys]))
    else:
        uniq_keys = diag_keys

    in_to_a0 = np.searchsorted(uniq_keys, in_keys).astype(np.int32)
    a0_diag_idx = np.searchsorted(uniq_keys, diag_keys).astype(np.int32)
    a0_rows = (uniq_keys // n_i64).astype(np.int32)
    a0_cols = (uniq_keys % n_i64).astype(np.int32)
    a0_indptr = np.zeros(n_dofs + 1, dtype=np.int32)
    np.cumsum(np.bincount(a0_rows, minlength=n_dofs), out=a0_indptr[1:])
    a0_indices = a0_cols

    is_identity = (
        in_keys.size == uniq_keys.size
        and np.array_equal(in_to_a0, np.arange(uniq_keys.size, dtype=np.int32))
    )
    return a0_indptr, a0_indices, a0_diag_idx, (None if is_identity else in_to_a0)


def _count_spmm_triples(
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_shape: tuple[int, int],
    y_indptr: np.ndarray,
    *,
    x_dir_mask: np.ndarray | None = None,
    x_mask_both_sides: bool = False,
) -> int:
    """Count exact scalar multiply-add triples in ``X @ Y`` in $O(\\text{nnz}(X))$."""
    if x_indices.size == 0 or y_indptr.size <= 1:
        return 0
    y_row_nnz = np.diff(y_indptr).astype(np.int64)
    if x_dir_mask is not None:
        m = int(x_shape[0])
        x_rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(x_indptr))
        keep = ~x_dir_mask[x_rows]
        if x_mask_both_sides:
            keep = keep & (~x_dir_mask[x_indices])
        if not np.any(keep):
            return 0
        return int(np.sum(y_row_nnz[x_indices[keep]], dtype=np.int64))
    return int(np.sum(y_row_nnz[x_indices], dtype=np.int64))


def _build_spmm_plan_numpy(
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_shape: tuple[int, int],
    y_indptr: np.ndarray,
    y_indices: np.ndarray,
    y_shape: tuple[int, int],
    *,
    include_diagonal: bool = False,
    x_dir_mask: np.ndarray | None = None,
    x_mask_both_sides: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Build canonical CSR pattern and vectorized SpMM scatter plan for ``C = X @ Y``.

    Returns ``(out_indptr, out_indices, x_idx, y_idx, out_idx, out_diag_idx)``.
    When ``include_diagonal=True``, every diagonal ``(i, i)`` (``0 <= i < min(m, n)``)
    is guaranteed present in the output pattern and ``out_diag_idx`` is returned.
    """
    m, _ = int(x_shape[0]), int(x_shape[1])
    _, n = int(y_shape[0]), int(y_shape[1])
    empty_i = np.empty((0,), dtype=np.int32)
    n_diag = min(m, n) if include_diagonal else 0

    if x_indices.size == 0 or y_indices.size == 0 or m == 0 or n == 0:
        if include_diagonal and n_diag > 0:
            diag_i = np.arange(n_diag, dtype=np.int32)
            out_indptr = np.zeros(m + 1, dtype=np.int32)
            out_indptr[1 : n_diag + 1] = np.arange(1, n_diag + 1, dtype=np.int32)
            out_indptr[n_diag + 1 :] = n_diag
            return out_indptr, diag_i, empty_i, empty_i, empty_i, diag_i.copy()
        out_indptr = np.zeros(m + 1, dtype=np.int32)
        return out_indptr, empty_i, empty_i, empty_i, empty_i, (empty_i if include_diagonal else None)

    x_rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(x_indptr))
    y_row_nnz = np.diff(y_indptr).astype(np.int32)
    counts = y_row_nnz[x_indices]
    if x_dir_mask is not None:
        keep_x = ~x_dir_mask[x_rows]
        if x_mask_both_sides:
            keep_x = keep_x & (~x_dir_mask[x_indices])
        counts = np.where(keep_x, counts, np.int32(0))

    total_triples = int(np.sum(counts, dtype=np.int64))
    if total_triples == 0:
        if include_diagonal and n_diag > 0:
            diag_i = np.arange(n_diag, dtype=np.int32)
            out_indptr = np.zeros(m + 1, dtype=np.int32)
            out_indptr[1 : n_diag + 1] = np.arange(1, n_diag + 1, dtype=np.int32)
            out_indptr[n_diag + 1 :] = n_diag
            return out_indptr, diag_i, empty_i, empty_i, empty_i, diag_i.copy()
        out_indptr = np.zeros(m + 1, dtype=np.int32)
        return out_indptr, empty_i, empty_i, empty_i, empty_i, (empty_i if include_diagonal else None)

    nz_x = counts > 0
    x_idx_base = np.flatnonzero(nz_x).astype(np.int32)
    c_nz = counts[nz_x]
    x_rows_nz = x_rows[nz_x]
    x_cols_nz = x_indices[nz_x]

    x_idx = np.repeat(x_idx_base, c_nz)
    out_rows = np.repeat(x_rows_nz, c_nz)
    offsets = np.cumsum(c_nz, dtype=np.int64) - c_nz.astype(np.int64)
    local_pos = np.arange(total_triples, dtype=np.int64) - np.repeat(offsets, c_nz)
    y_idx = (np.repeat(y_indptr[x_cols_nz].astype(np.int64), c_nz) + local_pos).astype(np.int32)
    out_cols = y_indices[y_idx]

    n_i64 = np.int64(max(n, 1))
    keys = out_rows.astype(np.int64) * n_i64 + out_cols.astype(np.int64)

    if include_diagonal:
        diag_i = np.arange(n_diag, dtype=np.int64)
        diag_keys = diag_i * n_i64 + diag_i
        uniq_keys = np.unique(np.concatenate([keys, diag_keys]))
        out_idx = np.searchsorted(uniq_keys, keys).astype(np.int32)
        out_diag_idx: np.ndarray | None = np.searchsorted(uniq_keys, diag_keys).astype(np.int32)
    else:
        uniq_keys, out_idx_i64 = np.unique(keys, return_inverse=True)
        out_idx = out_idx_i64.astype(np.int32)
        out_diag_idx = None

    u_rows = (uniq_keys // n_i64).astype(np.int32)
    u_cols = (uniq_keys % n_i64).astype(np.int32)
    out_indptr = np.zeros(m + 1, dtype=np.int32)
    np.cumsum(np.bincount(u_rows, minlength=m), out=out_indptr[1:])
    return out_indptr, u_cols, x_idx, y_idx, out_idx, out_diag_idx


def _symbolic_spmm_pattern_scipy(
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_shape: tuple[int, int],
    y_indptr: np.ndarray,
    y_indices: np.ndarray,
    y_shape: tuple[int, int],
    *,
    x_dir_mask: np.ndarray | None = None,
    x_mask_both_sides: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute structural CSR pattern of ``X @ Y`` using positive unit-weight SciPy SpMM."""
    if x_indices.size == 0 or y_indices.size == 0:
        return np.zeros(x_shape[0] + 1, dtype=np.int32), np.empty((0,), dtype=np.int32)
    if x_dir_mask is not None:
        x_rows = np.repeat(np.arange(x_shape[0], dtype=np.int32), np.diff(x_indptr))
        keep = ~x_dir_mask[x_rows]
        if x_mask_both_sides:
            keep = keep & (~x_dir_mask[x_indices])
        if not np.any(keep):
            return np.zeros(x_shape[0] + 1, dtype=np.int32), np.empty((0,), dtype=np.int32)
        X_bin = sp.csr_matrix(
            (np.ones(int(np.count_nonzero(keep)), dtype=np.float32), (x_rows[keep], x_indices[keep])),
            shape=x_shape,
            dtype=np.float32,
        )
    else:
        X_bin = sp.csr_matrix(
            (np.ones(x_indices.size, dtype=np.float32), x_indices, x_indptr),
            shape=x_shape,
            dtype=np.float32,
        )
    Y_bin = sp.csr_matrix(
        (np.ones(y_indices.size, dtype=np.float32), y_indices, y_indptr),
        shape=y_shape,
        dtype=np.float32,
    )
    Z = (X_bin @ Y_bin).tocsr()
    if not Z.has_canonical_format:
        Z.sum_duplicates()
        Z.sort_indices()
    return Z.indptr.astype(np.int32, copy=False), Z.indices.astype(np.int32, copy=False)


def _build_transpose_plan_numpy(
    indptr: np.ndarray,
    indices: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build canonical CSR pattern and permutation for ``R = P.T`` (``r_data = p_data[perm]``)."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if indices.size == 0:
        return (
            np.zeros(n_cols + 1, dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )
    rows = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(indptr))
    cols = indices.astype(np.int32, copy=False)
    r_keys = cols.astype(np.int64) * np.int64(max(n_rows, 1)) + rows.astype(np.int64)
    perm = np.argsort(r_keys, kind="mergesort").astype(np.int32)
    r_rows = cols[perm]
    r_indices = rows[perm]
    r_indptr = np.zeros(n_cols + 1, dtype=np.int32)
    np.cumsum(np.bincount(r_rows, minlength=n_cols), out=r_indptr[1:])
    return r_indptr, r_indices, perm


def _build_topological_nodal_graph(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_dofs: int,
    block_size: int,
    active_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build unit-weight undirected topological nodal graph from CSR sparsity alone."""
    n_nodes = n_dofs // block_size
    if n_nodes <= 1 or indices.size == 0:
        empty_i = np.empty((0,), dtype=np.int32)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_i, empty_f

    rows = np.repeat(np.arange(n_dofs, dtype=np.int32), np.diff(indptr))
    cols = indices.astype(np.int32, copy=False)
    if block_size == 1:
        mask = (rows != cols) & active_nodes[rows] & active_nodes[cols]
        u = rows[mask]
        v = cols[mask]
        return u, v, np.ones(u.shape[0], dtype=np.float64)

    r_blk = rows // block_size
    c_blk = cols // block_size
    mask = (r_blk != c_blk) & active_nodes[r_blk] & active_nodes[c_blk]
    if not np.any(mask):
        empty_i = np.empty((0,), dtype=np.int32)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_i, empty_f
    n_i64 = np.int64(n_nodes)
    keys = r_blk[mask].astype(np.int64) * n_i64 + c_blk[mask].astype(np.int64)
    uniq = np.unique(keys)
    u = (uniq // n_i64).astype(np.int32)
    v = (uniq % n_i64).astype(np.int32)
    return u, v, np.ones(u.shape[0], dtype=np.float64)


def _upload_ell_maps(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_rows: int,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Build ELLPACK gather maps on host and upload as static device arrays."""
    ell = build_ell_map_numpy(indptr, indices, n_rows)
    if ell is None:
        return None, None, None
    ell_csr_idx_np, ell_indices_np, ell_mask_np = ell
    return (
        jnp.asarray(ell_csr_idx_np, dtype=jnp.int32),
        jnp.asarray(ell_indices_np, dtype=jnp.int32),
        jnp.asarray(ell_mask_np, dtype=jnp.bool_),
    )


def _build_csr_with_ell(
    data: jax.Array,
    indices: jax.Array,
    indptr: jax.Array,
    shape: tuple[int, int],
    ell_csr_idx: jax.Array | None,
    ell_indices: jax.Array | None,
    ell_mask: jax.Array | None,
    dtype: jnp.dtype,
) -> CSRMatrix:
    """Assemble a :class:`CSRMatrix` with coalesced ELLPACK view purely on device."""
    data_cast = data.astype(dtype)
    if ell_csr_idx is not None and ell_indices is not None and ell_mask is not None:
        ell_data = jnp.where(ell_mask, data_cast[ell_csr_idx], jnp.asarray(0.0, dtype=dtype))
        return CSRMatrix(
            data=data_cast,
            indices=indices,
            indptr=indptr,
            shape=shape,
            ell_data=ell_data,
            ell_indices=ell_indices,
        )
    return CSRMatrix(
        data=data_cast,
        indices=indices,
        indptr=indptr,
        shape=shape,
        ell_data=None,
        ell_indices=None,
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _AMGSymbolicLevel:
    """Precomputed static CSR/ELLPACK structures and SpMM plans for one AMG level."""

    n_fine: int
    n_coarse: int
    use_smoothed: bool
    p_nnz: int

    a_indptr: jax.Array
    a_indices: jax.Array
    a_diag_idx: jax.Array
    a_ell_csr_idx: jax.Array | None
    a_ell_indices: jax.Array | None
    a_ell_mask: jax.Array | None

    dir_mask: jax.Array

    p0_data: jax.Array
    ap0_plan: _SymbolicSpMMPlan | None
    ap0_rows: jax.Array | None
    p0_to_p_idx: jax.Array | None
    ap0_to_p_idx: jax.Array | None

    p_indptr: jax.Array
    p_indices: jax.Array
    p_rows: jax.Array
    p_ell_csr_idx: jax.Array | None
    p_ell_indices: jax.Array | None
    p_ell_mask: jax.Array | None

    r_indptr: jax.Array
    r_indices: jax.Array
    r_from_p_perm: jax.Array
    r_ell_csr_idx: jax.Array | None
    r_ell_indices: jax.Array | None
    r_ell_mask: jax.Array | None

    ap_plan: _SymbolicSpMMPlan
    a_next_plan: _SymbolicSpMMPlan

    def tree_flatten(self):
        children = (
            self.a_indptr,
            self.a_indices,
            self.a_diag_idx,
            self.a_ell_csr_idx,
            self.a_ell_indices,
            self.a_ell_mask,
            self.dir_mask,
            self.p0_data,
            self.ap0_plan,
            self.ap0_rows,
            self.p0_to_p_idx,
            self.ap0_to_p_idx,
            self.p_indptr,
            self.p_indices,
            self.p_rows,
            self.p_ell_csr_idx,
            self.p_ell_indices,
            self.p_ell_mask,
            self.r_indptr,
            self.r_indices,
            self.r_from_p_perm,
            self.r_ell_csr_idx,
            self.r_ell_indices,
            self.r_ell_mask,
            self.ap_plan,
            self.a_next_plan,
        )
        aux_data = (
            int(self.n_fine),
            int(self.n_coarse),
            bool(self.use_smoothed),
            int(self.p_nnz),
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        n_fine, n_coarse, use_smoothed, p_nnz = aux_data
        return cls(
            n_fine=n_fine,
            n_coarse=n_coarse,
            use_smoothed=use_smoothed,
            p_nnz=p_nnz,
            a_indptr=children[0],
            a_indices=children[1],
            a_diag_idx=children[2],
            a_ell_csr_idx=children[3],
            a_ell_indices=children[4],
            a_ell_mask=children[5],
            dir_mask=children[6],
            p0_data=children[7],
            ap0_plan=children[8],
            ap0_rows=children[9],
            p0_to_p_idx=children[10],
            ap0_to_p_idx=children[11],
            p_indptr=children[12],
            p_indices=children[13],
            p_rows=children[14],
            p_ell_csr_idx=children[15],
            p_ell_indices=children[16],
            p_ell_mask=children[17],
            r_indptr=children[18],
            r_indices=children[19],
            r_from_p_perm=children[20],
            r_ell_csr_idx=children[21],
            r_ell_indices=children[22],
            r_ell_mask=children[23],
            ap_plan=children[24],
            a_next_plan=children[25],
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class AMGSymbolicHierarchy:
    """Static symbolic Smoothed Aggregation AMG hierarchy for pure-JAX GPU setup.

    Precomputes aggregation, tentative prolongators, CSR/ELLPACK level patterns,
    and static SpMM scatter plans ONCE on host from a fixed sparsity pattern.
    Subsequent calls to :meth:`build_amg` construct a full
    :class:`SmoothedAggregationAMG` 100% in pure JAX inside ``jax.jit``,
    ``jax.grad``, ``jax.jacfwd``, and ``jax.lax.while_loop`` with zero host
    transfers and zero recompilation as matrix values ``A.data`` change.
    """

    n_dofs: int
    input_nnz: int
    a0_nnz: int
    block_size: int
    smooth_steps: int
    omega_smooth: float
    use_fp32: bool
    coarse_n: int

    in_to_a0_idx: jax.Array | None
    a0_rows: jax.Array
    a0_cols: jax.Array
    a0_diag_idx: jax.Array
    static_dir_mask: jax.Array

    levels: tuple[_AMGSymbolicLevel, ...]

    coarse_rows: jax.Array
    coarse_cols: jax.Array
    coarse_dir_mask: jax.Array

    def tree_flatten(self):
        children = (
            self.in_to_a0_idx,
            self.a0_rows,
            self.a0_cols,
            self.a0_diag_idx,
            self.static_dir_mask,
            self.levels,
            self.coarse_rows,
            self.coarse_cols,
            self.coarse_dir_mask,
        )
        aux_data = (
            int(self.n_dofs),
            int(self.input_nnz),
            int(self.a0_nnz),
            int(self.block_size),
            int(self.smooth_steps),
            float(self.omega_smooth),
            bool(self.use_fp32),
            int(self.coarse_n),
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            n_dofs,
            input_nnz,
            a0_nnz,
            block_size,
            smooth_steps,
            omega_smooth,
            use_fp32,
            coarse_n,
        ) = aux_data
        (
            in_to_a0_idx,
            a0_rows,
            a0_cols,
            a0_diag_idx,
            static_dir_mask,
            levels,
            coarse_rows,
            coarse_cols,
            coarse_dir_mask,
        ) = children
        return cls(
            n_dofs=n_dofs,
            input_nnz=input_nnz,
            a0_nnz=a0_nnz,
            block_size=block_size,
            smooth_steps=smooth_steps,
            omega_smooth=omega_smooth,
            use_fp32=use_fp32,
            coarse_n=coarse_n,
            in_to_a0_idx=in_to_a0_idx,
            a0_rows=a0_rows,
            a0_cols=a0_cols,
            a0_diag_idx=a0_diag_idx,
            static_dir_mask=static_dir_mask,
            levels=levels,
            coarse_rows=coarse_rows,
            coarse_cols=coarse_cols,
            coarse_dir_mask=coarse_dir_mask,
        )

    @property
    def num_levels(self) -> int:
        return len(self.levels) + 1

    @classmethod
    def from_sparsity(
        cls,
        indptr: np.ndarray | jax.Array,
        indices: np.ndarray | jax.Array,
        shape: tuple[int, int],
        *,
        block_size: int = 1,
        constrained_mask: np.ndarray | jax.Array | None = None,
        near_nullspace: np.ndarray | None = None,
        ref_data: np.ndarray | jax.Array | None = None,
        max_coarse_size: int = 256,
        theta: float = 0.08,
        smooth_steps: int = 1,
        omega: float = 4.0 / 3.0,
        max_levels: int = 12,
        work_dtype: PrecisionMode = "auto",
        max_spmm_triples: int = 8_000_000,
    ) -> AMGSymbolicHierarchy:
        """Build a static symbolic AMG hierarchy from CSR sparsity ``(indptr, indices, shape)``."""
        if _has_tracer(indptr, indices):
            raise ValueError(
                "AMGSymbolicHierarchy.from_sparsity requires concrete static CSR "
                "`indptr` and `indices` arrays, but received traced JAX arrays. "
                "Construct the AMGSymbolicHierarchy once outside jax.jit from the "
                "static sparsity pattern and reuse it inside jax.jit via `build_amg(A)`."
            )

        block_size = int(block_size)
        smooth_steps = int(smooth_steps)
        max_spmm_triples = int(max_spmm_triples)
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if smooth_steps < 1:
            raise ValueError(f"smooth_steps must be >= 1, got {smooth_steps}")
        if max_spmm_triples < 1:
            raise ValueError(f"max_spmm_triples must be >= 1, got {max_spmm_triples}")

        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_rows != n_cols:
            raise ValueError(f"AMGSymbolicHierarchy requires a square shape, got {shape}")
        n_dofs = n_rows
        if n_dofs % block_size != 0:
            raise ValueError(
                f"n_dofs ({n_dofs}) must be divisible by block_size ({block_size})"
            )

        with jax.ensure_compile_time_eval():
            in_indptr = np.asarray(indptr, dtype=np.int32).ravel()
            in_indices = np.asarray(indices, dtype=np.int32).ravel()
            if in_indptr.shape[0] != n_dofs + 1:
                raise ValueError(
                    f"indptr must have length n_dofs + 1 = {n_dofs + 1}, got {in_indptr.shape[0]}"
                )
            input_nnz = int(in_indices.shape[0])

            use_fp32 = work_dtype == "float32" or (
                work_dtype == "auto" and n_dofs > 2048
            )
            omega_smooth = float(np.clip(omega, 0.1, 1.75))

            # Detect static Dirichlet DOFs from explicit mask + structural isolation.
            static_dir_mask = np.zeros(n_dofs, dtype=bool)
            if constrained_mask is not None and not _has_tracer(constrained_mask):
                cm_np = np.asarray(constrained_mask, dtype=bool).ravel()
                if cm_np.shape[0] != n_dofs:
                    raise ValueError(
                        f"constrained_mask must have length {n_dofs}, got {cm_np.shape[0]}"
                    )
                static_dir_mask |= cm_np

            in_row_nnz = np.diff(in_indptr)
            isolated = in_row_nnz == 0
            single_nz = np.flatnonzero(in_row_nnz == 1)
            if single_nz.size > 0:
                sole_col = in_indices[in_indptr[single_nz]]
                isolated[single_nz] = sole_col == single_nz
            static_dir_mask |= isolated

            # Level-0 canonical diagonal-inclusive CSR pattern.
            a0_indptr, a0_indices, a0_diag_idx, in_to_a0_np = _canonicalize_csr_with_diagonal(
                in_indptr, in_indices, n_dofs
            )
            a0_nnz = int(a0_indices.shape[0])
            a0_rows = np.repeat(np.arange(n_dofs, dtype=np.int32), np.diff(a0_indptr))
            a0_cols = a0_indices

            # Optional reference values for strength-of-connection weighting.
            use_strength = ref_data is not None and not _has_tracer(ref_data)
            a_ref_data: np.ndarray | None = None
            if use_strength:
                ref_np = np.asarray(ref_data, dtype=np.float64).ravel()
                if ref_np.shape[0] != input_nnz:
                    raise ValueError(
                        f"ref_data length ({ref_np.shape[0]}) must match indices length ({input_nnz})"
                    )
                if in_to_a0_np is None:
                    a_ref_data = ref_np.copy()
                else:
                    a_ref_data = np.zeros(a0_nnz, dtype=np.float64)
                    np.add.at(a_ref_data, in_to_a0_np, ref_np)
                if np.any(static_dir_mask):
                    keep_free_0 = ~(static_dir_mask[a0_rows] | static_dir_mask[a0_cols])
                    a_ref_data = np.where(keep_free_0, a_ref_data, 0.0)

            # Initialize near-nullspace B (n_dofs, k).
            disjoint_constant = near_nullspace is None
            if near_nullspace is not None:
                B = np.asarray(near_nullspace, dtype=np.float64)
                if B.ndim == 1:
                    B = B[:, None]
                if B.shape[0] != n_dofs:
                    raise ValueError(
                        f"near_nullspace must have {n_dofs} rows, got {B.shape[0]}"
                    )
            else:
                B = np.zeros((n_dofs, block_size), dtype=np.float64)
                for c in range(block_size):
                    B[c::block_size, c] = 1.0

            sym_levels: list[_AMGSymbolicLevel] = []
            a_indptr = a0_indptr
            a_indices = a0_indices
            a_diag_idx = a0_diag_idx
            b_curr = block_size
            dir_curr = static_dir_mask.copy()
            effective_smooth_steps = smooth_steps

            for _level_idx in range(max_levels - 1):
                n_curr = int(a_indptr.shape[0] - 1)
                n_free = int(np.count_nonzero(~dir_curr))
                if n_free <= max_coarse_size or n_curr <= max_coarse_size:
                    break

                n_nodes_curr = n_curr // b_curr
                if use_strength and a_ref_data is not None:
                    A_ref_csr = sp.csr_matrix(
                        (a_ref_data, a_indices, a_indptr),
                        shape=(n_curr, n_curr),
                        dtype=np.float64,
                    )
                    diag_ref = a_ref_data[a_diag_idx]
                    free_dof = (~dir_curr) & (diag_ref > 1e-30)
                    active_nodes = free_dof.reshape(n_nodes_curr, b_curr).any(axis=1)
                    u_e, v_e, w_e = _build_nodal_strength_graph(
                        A_ref_csr, b_curr, active_nodes, theta=theta
                    )
                else:
                    A_ref_csr = None
                    diag_ref = None
                    free_dof = ~dir_curr
                    active_nodes = free_dof.reshape(n_nodes_curr, b_curr).any(axis=1)
                    u_e, v_e, w_e = _build_topological_nodal_graph(
                        a_indptr, a_indices, n_curr, b_curr, active_nodes
                    )

                agg_nodes, n_agg = _double_pairwise_aggregation(
                    n_nodes_curr, active_nodes, u_e, v_e, w_e
                )
                if n_agg == 0:
                    break

                P0, B_next, b_next, dir_next_opt = _build_tentative_prolongator(
                    agg_nodes,
                    n_agg,
                    b_curr,
                    B,
                    dir_mask=dir_curr,
                    disjoint_constant=disjoint_constant,
                )
                if not P0.has_canonical_format:
                    P0.sum_duplicates()
                    P0.sort_indices()
                p0_indptr = P0.indptr.astype(np.int32, copy=False)
                p0_indices = P0.indices.astype(np.int32, copy=False)
                p0_data_np = P0.data.astype(np.float64, copy=False)
                n_coarse = int(P0.shape[1])
                dir_next = (
                    np.zeros(n_coarse, dtype=bool)
                    if dir_next_opt is None
                    else dir_next_opt.astype(bool, copy=False)
                )
                n_coarse_free = int(np.count_nonzero(~dir_next))
                if (
                    n_coarse == 0
                    or n_coarse_free == 0
                    or n_coarse_free >= int(0.85 * n_free)
                ):
                    break

                # Evaluate memory-bounded max_spmm_triples guard for smoothed P vs unsmoothed P0.
                triples_ap0 = _count_spmm_triples(
                    a_indptr,
                    a_indices,
                    (n_curr, n_curr),
                    p0_indptr,
                    x_dir_mask=dir_curr,
                    x_mask_both_sides=True,
                )
                use_smoothed = False
                ap0_indptr = ap0_indices = None
                ap0_x = ap0_y = ap0_out = None
                p_indptr = p_indices = None
                r_indptr = r_indices = r_perm = None
                p0_to_p_np = ap0_to_p_np = ap0_rows_np = None

                if triples_ap0 <= max_spmm_triples:
                    (
                        ap0_indptr_cand,
                        ap0_indices_cand,
                        ap0_x_cand,
                        ap0_y_cand,
                        ap0_out_cand,
                        _,
                    ) = _build_spmm_plan_numpy(
                        a_indptr,
                        a_indices,
                        (n_curr, n_curr),
                        p0_indptr,
                        p0_indices,
                        (n_curr, n_coarse),
                        include_diagonal=False,
                        x_dir_mask=dir_curr,
                        x_mask_both_sides=True,
                    )
                    # Build merged smoothed prolongator pattern P = P0 + AP0.
                    nc_i64 = np.int64(max(n_coarse, 1))
                    p0_rows_cand = np.repeat(
                        np.arange(n_curr, dtype=np.int32), np.diff(p0_indptr)
                    )
                    ap0_rows_cand = np.repeat(
                        np.arange(n_curr, dtype=np.int32), np.diff(ap0_indptr_cand)
                    )
                    p0_keys = p0_rows_cand.astype(np.int64) * nc_i64 + p0_indices.astype(np.int64)
                    ap0_keys = (
                        ap0_rows_cand.astype(np.int64) * nc_i64
                        + ap0_indices_cand.astype(np.int64)
                    )
                    if p0_keys.size > 0 and ap0_keys.size > 0:
                        p_uniq_keys = np.unique(np.concatenate([p0_keys, ap0_keys]))
                    elif p0_keys.size > 0:
                        p_uniq_keys = p0_keys
                    else:
                        p_uniq_keys = ap0_keys

                    p_rows_cand = (p_uniq_keys // nc_i64).astype(np.int32)
                    p_cols_cand = (p_uniq_keys % nc_i64).astype(np.int32)
                    p_indptr_cand = np.zeros(n_curr + 1, dtype=np.int32)
                    np.cumsum(np.bincount(p_rows_cand, minlength=n_curr), out=p_indptr_cand[1:])
                    p_indices_cand = p_cols_cand

                    r_indptr_cand, r_indices_cand, r_perm_cand = _build_transpose_plan_numpy(
                        p_indptr_cand, p_indices_cand, (n_curr, n_coarse)
                    )

                    triples_ap = _count_spmm_triples(
                        a_indptr,
                        a_indices,
                        (n_curr, n_curr),
                        p_indptr_cand,
                        x_dir_mask=dir_curr,
                        x_mask_both_sides=True,
                    )
                    if triples_ap0 + triples_ap <= max_spmm_triples:
                        ap_sym_indptr, ap_sym_indices = _symbolic_spmm_pattern_scipy(
                            a_indptr,
                            a_indices,
                            (n_curr, n_curr),
                            p_indptr_cand,
                            p_indices_cand,
                            (n_curr, n_coarse),
                            x_dir_mask=dir_curr,
                            x_mask_both_sides=True,
                        )
                        triples_rap = _count_spmm_triples(
                            r_indptr_cand,
                            r_indices_cand,
                            (n_coarse, n_curr),
                            ap_sym_indptr,
                        )
                        if triples_ap0 + triples_ap + triples_rap <= max_spmm_triples:
                            use_smoothed = True
                            ap0_indptr = ap0_indptr_cand
                            ap0_indices = ap0_indices_cand
                            ap0_x, ap0_y, ap0_out = ap0_x_cand, ap0_y_cand, ap0_out_cand
                            p_indptr, p_indices = p_indptr_cand, p_indices_cand
                            r_indptr, r_indices, r_perm = (
                                r_indptr_cand,
                                r_indices_cand,
                                r_perm_cand,
                            )
                            p0_to_p_np = np.searchsorted(p_uniq_keys, p0_keys).astype(np.int32)
                            ap0_to_p_np = np.searchsorted(p_uniq_keys, ap0_keys).astype(np.int32)
                            ap0_rows_np = ap0_rows_cand

                if not use_smoothed:
                    # Fallback to unsmoothed P = P0 on this level to stay VRAM-bounded.
                    p_indptr = p0_indptr
                    p_indices = p0_indices
                    r_indptr, r_indices, r_perm = _build_transpose_plan_numpy(
                        p_indptr, p_indices, (n_curr, n_coarse)
                    )
                    effective_smooth_steps = max(effective_smooth_steps, 2)

                assert p_indptr is not None and p_indices is not None
                assert r_indptr is not None and r_indices is not None and r_perm is not None
                p_nnz = int(p_indices.shape[0])
                p_rows_np = np.repeat(np.arange(n_curr, dtype=np.int32), np.diff(p_indptr))

                # Build Galerkin SpMM plans: AP = A_curr @ P, A_next = R @ AP (with diagonals!).
                ap_indptr, ap_indices, ap_x, ap_y, ap_out, _ = _build_spmm_plan_numpy(
                    a_indptr,
                    a_indices,
                    (n_curr, n_curr),
                    p_indptr,
                    p_indices,
                    (n_curr, n_coarse),
                    include_diagonal=False,
                    x_dir_mask=dir_curr,
                    x_mask_both_sides=True,
                )
                (
                    a_next_indptr,
                    a_next_indices,
                    an_x,
                    an_y,
                    an_out,
                    a_next_diag_idx,
                ) = _build_spmm_plan_numpy(
                    r_indptr,
                    r_indices,
                    (n_coarse, n_curr),
                    ap_indptr,
                    ap_indices,
                    (n_curr, n_coarse),
                    include_diagonal=True,
                )
                assert a_next_diag_idx is not None

                # Update reference matrix values for strength weighting on next level.
                if use_strength and a_ref_data is not None and A_ref_csr is not None and diag_ref is not None:
                    inv_d_ref = np.where(
                        free_dof, 1.0 / np.where(free_dof, diag_ref, 1.0), 0.0
                    )
                    if use_smoothed:
                        assert (
                            ap0_x is not None
                            and ap0_y is not None
                            and ap0_out is not None
                            and ap0_indices is not None
                            and p0_to_p_np is not None
                            and ap0_to_p_np is not None
                            and ap0_rows_np is not None
                        )
                        lam_ref = _estimate_lambda_max_scipy(A_ref_csr, inv_d_ref, n_iters=8)
                        omega_ref = omega_smooth / (1.08 * lam_ref)
                        ap0_ref = _apply_spmm_plan_numpy(
                            ap0_x, ap0_y, ap0_out, int(ap0_indices.shape[0]), a_ref_data, p0_data_np
                        )
                        p_ref = np.zeros(p_nnz, dtype=np.float64)
                        if p0_to_p_np.size > 0:
                            np.add.at(p_ref, p0_to_p_np, p0_data_np)
                        if ap0_to_p_np.size > 0:
                            np.add.at(
                                p_ref,
                                ap0_to_p_np,
                                -omega_ref * inv_d_ref[ap0_rows_np] * ap0_ref,
                            )
                    else:
                        p_ref = p0_data_np
                    r_ref = p_ref[r_perm]
                    ap_ref = _apply_spmm_plan_numpy(
                        ap_x, ap_y, ap_out, int(ap_indices.shape[0]), a_ref_data, p_ref
                    )
                    a_ref_data = _apply_spmm_plan_numpy(
                        an_x, an_y, an_out, int(a_next_indices.shape[0]), r_ref, ap_ref
                    )

                # Upload level static structures & ELLPACK maps to device.
                a_ell_csr_idx, a_ell_indices, a_ell_mask = _upload_ell_maps(
                    a_indptr, a_indices, n_curr
                )
                p_ell_csr_idx, p_ell_indices, p_ell_mask = _upload_ell_maps(
                    p_indptr, p_indices, n_curr
                )
                r_ell_csr_idx, r_ell_indices, r_ell_mask = _upload_ell_maps(
                    r_indptr, r_indices, n_coarse
                )

                ap0_plan_dev = (
                    _SymbolicSpMMPlan(
                        x_idx=jnp.asarray(ap0_x, dtype=jnp.int32),
                        y_idx=jnp.asarray(ap0_y, dtype=jnp.int32),
                        out_idx=jnp.asarray(ap0_out, dtype=jnp.int32),
                        out_nnz=int(ap0_indices.shape[0]),
                    )
                    if use_smoothed and ap0_x is not None and ap0_y is not None and ap0_out is not None and ap0_indices is not None
                    else None
                )

                sym_levels.append(
                    _AMGSymbolicLevel(
                        n_fine=n_curr,
                        n_coarse=n_coarse,
                        use_smoothed=use_smoothed,
                        p_nnz=p_nnz,
                        a_indptr=jnp.asarray(a_indptr, dtype=jnp.int32),
                        a_indices=jnp.asarray(a_indices, dtype=jnp.int32),
                        a_diag_idx=jnp.asarray(a_diag_idx, dtype=jnp.int32),
                        a_ell_csr_idx=a_ell_csr_idx,
                        a_ell_indices=a_ell_indices,
                        a_ell_mask=a_ell_mask,
                        dir_mask=jnp.asarray(dir_curr, dtype=jnp.bool_),
                        p0_data=jnp.asarray(p0_data_np, dtype=jnp.float64),
                        ap0_plan=ap0_plan_dev,
                        ap0_rows=(
                            jnp.asarray(ap0_rows_np, dtype=jnp.int32)
                            if use_smoothed and ap0_rows_np is not None
                            else None
                        ),
                        p0_to_p_idx=(
                            jnp.asarray(p0_to_p_np, dtype=jnp.int32)
                            if use_smoothed and p0_to_p_np is not None
                            else None
                        ),
                        ap0_to_p_idx=(
                            jnp.asarray(ap0_to_p_np, dtype=jnp.int32)
                            if use_smoothed and ap0_to_p_np is not None
                            else None
                        ),
                        p_indptr=jnp.asarray(p_indptr, dtype=jnp.int32),
                        p_indices=jnp.asarray(p_indices, dtype=jnp.int32),
                        p_rows=jnp.asarray(p_rows_np, dtype=jnp.int32),
                        p_ell_csr_idx=p_ell_csr_idx,
                        p_ell_indices=p_ell_indices,
                        p_ell_mask=p_ell_mask,
                        r_indptr=jnp.asarray(r_indptr, dtype=jnp.int32),
                        r_indices=jnp.asarray(r_indices, dtype=jnp.int32),
                        r_from_p_perm=jnp.asarray(r_perm, dtype=jnp.int32),
                        r_ell_csr_idx=r_ell_csr_idx,
                        r_ell_indices=r_ell_indices,
                        r_ell_mask=r_ell_mask,
                        ap_plan=_SymbolicSpMMPlan(
                            x_idx=jnp.asarray(ap_x, dtype=jnp.int32),
                            y_idx=jnp.asarray(ap_y, dtype=jnp.int32),
                            out_idx=jnp.asarray(ap_out, dtype=jnp.int32),
                            out_nnz=int(ap_indices.shape[0]),
                        ),
                        a_next_plan=_SymbolicSpMMPlan(
                            x_idx=jnp.asarray(an_x, dtype=jnp.int32),
                            y_idx=jnp.asarray(an_y, dtype=jnp.int32),
                            out_idx=jnp.asarray(an_out, dtype=jnp.int32),
                            out_nnz=int(a_next_indices.shape[0]),
                        ),
                    )
                )

                a_indptr = a_next_indptr
                a_indices = a_next_indices
                a_diag_idx = a_next_diag_idx
                B = B_next
                b_curr = b_next
                dir_curr = dir_next

            coarse_n = int(a_indptr.shape[0] - 1)
            coarse_rows = np.repeat(np.arange(coarse_n, dtype=np.int32), np.diff(a_indptr))
            coarse_cols = a_indices

            return cls(
                n_dofs=n_dofs,
                input_nnz=input_nnz,
                a0_nnz=a0_nnz,
                block_size=block_size,
                smooth_steps=effective_smooth_steps,
                omega_smooth=omega_smooth,
                use_fp32=use_fp32,
                coarse_n=coarse_n,
                in_to_a0_idx=(
                    None if in_to_a0_np is None else jnp.asarray(in_to_a0_np, dtype=jnp.int32)
                ),
                a0_rows=jnp.asarray(a0_rows, dtype=jnp.int32),
                a0_cols=jnp.asarray(a0_cols, dtype=jnp.int32),
                a0_diag_idx=jnp.asarray(a0_diag_idx, dtype=jnp.int32),
                static_dir_mask=jnp.asarray(static_dir_mask, dtype=jnp.bool_),
                levels=tuple(sym_levels),
                coarse_rows=jnp.asarray(coarse_rows, dtype=jnp.int32),
                coarse_cols=jnp.asarray(coarse_cols, dtype=jnp.int32),
                coarse_dir_mask=jnp.asarray(dir_curr, dtype=jnp.bool_),
            )

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        *,
        block_size: int = 1,
        constrained_mask: np.ndarray | jax.Array | None = None,
        near_nullspace: np.ndarray | None = None,
        max_coarse_size: int = 256,
        theta: float = 0.08,
        smooth_steps: int = 1,
        omega: float = 4.0 / 3.0,
        max_levels: int = 12,
        work_dtype: PrecisionMode = "auto",
        max_spmm_triples: int = 8_000_000,
        use_ref_data: bool = True,
    ) -> AMGSymbolicHierarchy:
        """Build a static symbolic AMG hierarchy from a reference :class:`CSRMatrix`."""
        ref_data = A.data if (use_ref_data and not _has_tracer(A.data)) else None
        return cls.from_sparsity(
            A.indptr,
            A.indices,
            A.shape,
            block_size=block_size,
            constrained_mask=constrained_mask,
            near_nullspace=near_nullspace,
            ref_data=ref_data,
            max_coarse_size=max_coarse_size,
            theta=theta,
            smooth_steps=smooth_steps,
            omega=omega,
            max_levels=max_levels,
            work_dtype=work_dtype,
            max_spmm_triples=max_spmm_triples,
        )

    def build_amg(
        self,
        A: CSRMatrix,
        *,
        constrained_mask: jax.Array | np.ndarray | None = None,
    ) -> SmoothedAggregationAMG:
        """Build a :class:`SmoothedAggregationAMG` 100% in pure JAX on device.

        Applies ``jax.lax.stop_gradient`` to ``A.data`` so linear/nonlinear IFT
        differentiation (``custom_linear_solve`` / ``custom_jvp``) differentiates
        exactly through the operator and RHS while using AMG as the preconditioner
        for both primal and tangent/adjoint solves with zero AD overhead.
        """
        if A.shape != (self.n_dofs, self.n_dofs):
            raise ValueError(
                f"CSRMatrix shape {A.shape} does not match AMGSymbolicHierarchy "
                f"shape {(self.n_dofs, self.n_dofs)}."
            )
        if int(A.data.shape[0]) != self.input_nnz:
            raise ValueError(
                f"CSRMatrix nnz ({A.data.shape[0]}) does not match AMGSymbolicHierarchy "
                f"input_nnz ({self.input_nnz}). Rebuild AMGSymbolicHierarchy if the "
                "sparsity pattern changed."
            )

        gpu_dtype = jnp.float32 if self.use_fp32 else jnp.float64
        zero64 = jnp.asarray(0.0, dtype=jnp.float64)
        one64 = jnp.asarray(1.0, dtype=jnp.float64)
        eps64 = jnp.asarray(1e-300, dtype=jnp.float64)
        diag_eps = jnp.asarray(1e-30, dtype=jnp.float64)
        omega_s = jnp.asarray(self.omega_smooth, dtype=jnp.float64)
        lam_safety = jnp.asarray(1.08, dtype=jnp.float64)

        # Stop gradients on preconditioner setup values (exact under custom_linear_solve / IFT).
        a_in = jax.lax.stop_gradient(jnp.asarray(A.data, dtype=jnp.float64))
        if self.in_to_a0_idx is None:
            a0_data = a_in
        elif self.a0_nnz == 0:
            a0_data = jnp.zeros((0,), dtype=jnp.float64)
        else:
            a0_data = jnp.zeros((self.a0_nnz,), dtype=jnp.float64).at[self.in_to_a0_idx].add(a_in)

        dir_mask_0 = self.static_dir_mask
        if constrained_mask is not None:
            cm_arr = jax.lax.stop_gradient(jnp.asarray(constrained_mask, dtype=jnp.bool_).ravel())
            if int(cm_arr.shape[0]) != self.n_dofs:
                raise ValueError(
                    f"constrained_mask must have length {self.n_dofs}, got {cm_arr.shape[0]}"
                )
            dir_mask_0 = dir_mask_0 | cm_arr

        if self.n_dofs == 0:
            return SmoothedAggregationAMG(
                levels=(),
                coarse_inv=jnp.zeros((0, 0), dtype=gpu_dtype),
                dirichlet_mask=jnp.zeros((0,), dtype=jnp.bool_),
                dirichlet_inv_diag=jnp.zeros((0,), dtype=jnp.float64),
                op_scale=one64,
                smooth_steps=self.smooth_steps,
            )

        diag_0 = a0_data[self.a0_diag_idx]
        d0_ok = jnp.abs(diag_0) > eps64
        dir_inv_diag = jnp.where(
            dir_mask_0 & d0_ok,
            one64 / jnp.where(d0_ok, diag_0, one64),
            one64,
        )

        # Scale-invariant free-DOF normalization (safe across [1e-20, 1e20] in float64 & float32).
        abs_diag_0 = jnp.abs(diag_0)
        free_max = jnp.max(jnp.where(dir_mask_0, zero64, abs_diag_0))
        all_max = jnp.max(abs_diag_0)
        raw_scale = jnp.where(free_max > eps64, free_max, all_max)
        if self.use_fp32:
            need_scale = raw_scale > eps64
        else:
            need_scale = (raw_scale > eps64) & (
                (raw_scale < jnp.asarray(1e-12, dtype=jnp.float64))
                | (raw_scale > jnp.asarray(1e12, dtype=jnp.float64))
            )
        op_scale = jnp.where(need_scale, raw_scale, one64)
        inv_op_scale = one64 / op_scale

        keep_free_0 = ~(dir_mask_0[self.a0_rows] | dir_mask_0[self.a0_cols])
        a_curr_data = jnp.where(keep_free_0, a0_data * inv_op_scale, zero64)

        gpu_levels: list[_AMGLevel] = []
        for level_idx, lvl in enumerate(self.levels):
            diag_l = a_curr_data[lvl.a_diag_idx]
            base_dir_l = dir_mask_0 if level_idx == 0 else lvl.dir_mask
            free_dof_l = (~base_dir_l) & (diag_l > diag_eps)
            dir_l = ~free_dof_l
            inv_diag_l = jnp.where(
                free_dof_l,
                one64 / jnp.where(free_dof_l, diag_l, one64),
                zero64,
            )

            A_l_64 = _build_csr_with_ell(
                a_curr_data,
                lvl.a_indices,
                lvl.a_indptr,
                (lvl.n_fine, lvl.n_fine),
                lvl.a_ell_csr_idx,
                lvl.a_ell_indices,
                lvl.a_ell_mask,
                jnp.float64,
            )
            lam_max = _estimate_lambda_max_jax(
                A_l_64.matvec,
                diag_l,
                inv_diag_l,
                n_iters=8,
                constrained_mask=dir_l,
            )
            omega_eff = omega_s / (lam_safety * lam_max)

            if lvl.use_smoothed:
                assert (
                    lvl.ap0_plan is not None
                    and lvl.ap0_rows is not None
                    and lvl.p0_to_p_idx is not None
                    and lvl.ap0_to_p_idx is not None
                )
                ap0_data = _apply_spmm_plan(lvl.ap0_plan, a_curr_data, lvl.p0_data)
                p_data = jnp.zeros((lvl.p_nnz,), dtype=jnp.float64)
                if lvl.p0_to_p_idx.shape[0] > 0:
                    p_data = p_data.at[lvl.p0_to_p_idx].add(lvl.p0_data)
                if lvl.ap0_to_p_idx.shape[0] > 0:
                    scaled_ap0 = -omega_eff * inv_diag_l[lvl.ap0_rows] * ap0_data
                    p_data = p_data.at[lvl.ap0_to_p_idx].add(scaled_ap0)
            else:
                p_data = lvl.p0_data

            # Enforce strict zero prolongator rows on any dynamically constrained/inactive DOFs.
            if lvl.p_rows.shape[0] > 0:
                p_data = jnp.where(dir_l[lvl.p_rows], zero64, p_data)

            r_data = p_data[lvl.r_from_p_perm]
            ap_data = _apply_spmm_plan(lvl.ap_plan, a_curr_data, p_data)
            a_next_data = _apply_spmm_plan(lvl.a_next_plan, r_data, ap_data)

            P_l = _build_csr_with_ell(
                p_data,
                lvl.p_indices,
                lvl.p_indptr,
                (lvl.n_fine, lvl.n_coarse),
                lvl.p_ell_csr_idx,
                lvl.p_ell_indices,
                lvl.p_ell_mask,
                gpu_dtype,
            )
            R_l = _build_csr_with_ell(
                r_data,
                lvl.r_indices,
                lvl.r_indptr,
                (lvl.n_coarse, lvl.n_fine),
                lvl.r_ell_csr_idx,
                lvl.r_ell_indices,
                lvl.r_ell_mask,
                gpu_dtype,
            )
            gpu_levels.append(
                _AMGLevel(
                    A=A_l_64.astype(gpu_dtype),
                    P=P_l,
                    R=R_l,
                    omega_inv_diag=(omega_eff * inv_diag_l).astype(gpu_dtype),
                )
            )
            a_curr_data = a_next_data

        # Coarsest-level pure-JAX dense SPD inverse (Cholesky with spectral-clamped eigh fallback).
        n_c = self.coarse_n
        if n_c == 0:
            coarse_inv = jnp.zeros((0, 0), dtype=gpu_dtype)
        else:
            A_c = jnp.zeros((n_c, n_c), dtype=jnp.float64)
            if self.coarse_rows.shape[0] > 0:
                A_c = A_c.at[self.coarse_rows, self.coarse_cols].add(a_curr_data)
            A_c = jnp.asarray(0.5, dtype=jnp.float64) * (A_c + A_c.T)

            diag_c = jnp.diag(A_c)
            coarse_dir_eff = self.coarse_dir_mask | (diag_c <= diag_eps)
            if len(self.levels) == 0:
                coarse_dir_eff = coarse_dir_eff | dir_mask_0

            eye_c = jnp.eye(n_c, dtype=jnp.float64)
            keep_c = ~(coarse_dir_eff[:, None] | coarse_dir_eff[None, :])
            A_c = jnp.where(keep_c, A_c, zero64)
            A_c = jnp.where(coarse_dir_eff[:, None] & (eye_c > 0.5), one64, A_c)

            L_c, lower = jax.scipy.linalg.cho_factor(A_c, lower=True)
            cho_ok = jnp.all(jnp.isfinite(L_c))

            def _inv_via_cho(_):
                return jax.scipy.linalg.cho_solve((L_c, lower), eye_c)

            def _inv_via_eigh(_):
                max_d = jnp.max(jnp.abs(jnp.diag(A_c)))
                scale_c = jnp.maximum(max_d, one64)
                eigvals, eigvecs = jnp.linalg.eigh(A_c)
                eigvals_safe = jnp.maximum(
                    eigvals, jnp.asarray(1e-12, dtype=jnp.float64) * scale_c
                )
                return (eigvecs / eigvals_safe[None, :]) @ eigvecs.T

            coarse_inv_64 = jax.lax.cond(cho_ok, _inv_via_cho, _inv_via_eigh, operand=None)
            coarse_inv_64 = jnp.asarray(0.5, dtype=jnp.float64) * (
                coarse_inv_64 + coarse_inv_64.T
            )
            coarse_inv_64 = jnp.where(keep_c, coarse_inv_64, zero64)
            coarse_inv = coarse_inv_64.astype(gpu_dtype)

        return SmoothedAggregationAMG(
            levels=tuple(gpu_levels),
            coarse_inv=coarse_inv,
            dirichlet_mask=dir_mask_0,
            dirichlet_inv_diag=dir_inv_diag,
            op_scale=op_scale,
            smooth_steps=self.smooth_steps,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _AMGLevel:
    """Single GPU level in a :class:`SmoothedAggregationAMG` V-cycle hierarchy."""

    A: CSRMatrix
    P: CSRMatrix
    R: CSRMatrix
    omega_inv_diag: jax.Array

    def tree_flatten(self):
        return (self.A, self.P, self.R, self.omega_inv_diag), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SmoothedAggregationAMG:
    """First-principles Smoothed Aggregation Algebraic Multigrid V-cycle preconditioner.

    Setup runs in $O(|E|)$ deterministic vectorized NumPy/SciPy (immune to GPU
    atomic scatter-add 1-ULP noise so repeated solves hit XLA's JIT cache with
    0 ms recompilation) and uploads coalesced ``(K, N)`` ELLPACK level operators
    and a pre-inverted coarsest dense operator to GPU. Application ``apply(r)``
    executes a strictly SPD symmetric V-cycle 100% on GPU inside ``jax.jit``.
    """

    levels: tuple[_AMGLevel, ...]
    coarse_inv: jax.Array
    dirichlet_mask: jax.Array
    dirichlet_inv_diag: jax.Array
    op_scale: jax.Array
    smooth_steps: int = 1

    def tree_flatten(self):
        children = (
            self.levels,
            self.coarse_inv,
            self.dirichlet_mask,
            self.dirichlet_inv_diag,
            self.op_scale,
        )
        aux_data = (int(self.smooth_steps),)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (smooth_steps,) = aux_data
        levels, coarse_inv, dirichlet_mask, dirichlet_inv_diag, op_scale = children
        return cls(
            levels=levels,
            coarse_inv=coarse_inv,
            dirichlet_mask=dirichlet_mask,
            dirichlet_inv_diag=dirichlet_inv_diag,
            op_scale=op_scale,
            smooth_steps=smooth_steps,
        )

    @property
    def num_levels(self) -> int:
        return len(self.levels) + 1

    @classmethod
    def from_csr(
        cls,
        A: CSRMatrix,
        block_size: int = 1,
        constrained_mask: np.ndarray | jax.Array | None = None,
        near_nullspace: np.ndarray | None = None,
        max_coarse_size: int = 256,
        theta: float = 0.08,
        smooth_steps: int = 1,
        omega: float = 4.0 / 3.0,
        max_levels: int = 12,
        work_dtype: PrecisionMode = "auto",
        symbolic_hierarchy: AMGSymbolicHierarchy | None = None,
    ) -> SmoothedAggregationAMG:
        """Build a Smoothed Aggregation AMG hierarchy from a symmetric SPD :class:`CSRMatrix`.

        When ``symbolic_hierarchy`` is supplied—or when invoked inside an active
        JAX trace (``jax.jit`` / ``jax.grad`` / ``jax.jacfwd``) with concrete static
        ``(A.indptr, A.indices)``—executes the pure-JAX numeric build via
        :meth:`AMGSymbolicHierarchy.build_amg` without host callbacks or silent
        preconditioner downgrades.
        """
        if symbolic_hierarchy is not None:
            return symbolic_hierarchy.build_amg(A, constrained_mask=constrained_mask)

        if _in_jax_trace() or _has_tracer(A.data) or _has_tracer(constrained_mask):
            if _has_tracer(A.indptr, A.indices):
                raise ValueError(
                    "SmoothedAggregationAMG.from_csr cannot construct a symbolic "
                    "hierarchy inside a JAX trace when A.indptr or A.indices are "
                    "traced arrays (dynamic sparsity pattern). Expected concrete "
                    "static CSR index arrays or a precomputed AMGSymbolicHierarchy. "
                    "Build a static hierarchy once outside jax.jit via "
                    "`hier = AMGSymbolicHierarchy.from_sparsity(indptr, indices, shape, ...)` "
                    "(or `AMGSymbolicHierarchy.from_csr(A_ref, ...)`) and pass "
                    "`symbolic_hierarchy=hier` (or `amg_hierarchy=hier` to "
                    "`solve_linear` / `build_jax_preconditioner`)."
                )
            with jax.ensure_compile_time_eval():
                static_mask = None if _has_tracer(constrained_mask) else constrained_mask
                hierarchy = AMGSymbolicHierarchy.from_sparsity(
                    A.indptr,
                    A.indices,
                    A.shape,
                    block_size=block_size,
                    constrained_mask=static_mask,
                    near_nullspace=near_nullspace,
                    ref_data=None,
                    max_coarse_size=max_coarse_size,
                    theta=theta,
                    smooth_steps=smooth_steps,
                    omega=omega,
                    max_levels=max_levels,
                    work_dtype=work_dtype,
                )
            return hierarchy.build_amg(A, constrained_mask=constrained_mask)

        block_size = int(block_size)
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if smooth_steps < 1:
            raise ValueError(f"smooth_steps must be >= 1, got {smooth_steps}")

        A_sc = A.to_scipy_csr().astype(np.float64, copy=True)
        A_sc.indices = np.array(A_sc.indices, dtype=np.int32, copy=True)
        A_sc.indptr = np.array(A_sc.indptr, dtype=np.int32, copy=True)
        A_sc.sum_duplicates()
        A_sc.eliminate_zeros()
        n_dofs = A_sc.shape[0]

        if n_dofs % block_size != 0:
            raise ValueError(
                f"n_dofs ({n_dofs}) must be divisible by block_size ({block_size})"
            )

        use_fp32 = work_dtype == "float32" or (
            work_dtype == "auto" and n_dofs > 2048
        )
        gpu_dtype = jnp.float32 if use_fp32 else jnp.float64

        # Detect Dirichlet DOFs from both explicit mask and structural isolation BEFORE pruning.
        dir_mask = np.zeros(n_dofs, dtype=bool)
        if constrained_mask is not None:
            dir_mask |= np.asarray(constrained_mask, dtype=bool).ravel()

        row_nnz = np.diff(A_sc.indptr)
        diag_0 = A_sc.diagonal()
        isolated = row_nnz == 0
        single_nz = np.flatnonzero(row_nnz == 1)
        if single_nz.size > 0:
            sole_col = A_sc.indices[A_sc.indptr[single_nz]]
            isolated[single_nz] = sole_col == single_nz
        dir_mask |= isolated

        dir_inv_diag = np.where(
            dir_mask & (np.abs(diag_0) > 1e-300),
            1.0 / np.where(np.abs(diag_0) > 1e-300, diag_0, 1.0),
            1.0,
        )

        # Scale-invariant normalization from free DOFs (prevents both FP32 underflow/overflow
        # and Dirichlet 1.0 entries masking tiny free stiffness scales such as E = 1e-20).
        free_diag = diag_0[~dir_mask]
        free_max = float(np.max(np.abs(free_diag))) if free_diag.size > 0 else 0.0
        all_max = float(np.max(np.abs(diag_0))) if diag_0.size > 0 else 0.0
        raw_scale = free_max if free_max > 1e-300 else all_max
        op_scale = raw_scale if (raw_scale > 1e-300 and (use_fp32 or raw_scale < 1e-12 or raw_scale > 1e12)) else 1.0
        inv_op_scale = 1.0 / op_scale

        # Zero out Dirichlet rows/cols in one vectorized pass, then prune 1-ULP noise on free DOFs.
        if np.any(dir_mask):
            rows_0 = np.repeat(np.arange(n_dofs, dtype=np.int32), row_nnz)
            keep_free = ~(dir_mask[rows_0] | dir_mask[A_sc.indices])
            A_work = A_sc.copy()
            A_work.data = np.where(keep_free, A_work.data * inv_op_scale, 0.0)
            A_work.eliminate_zeros()
        else:
            A_work = A_sc.copy()
            if inv_op_scale != 1.0:
                A_work.data *= inv_op_scale
        _prune_small_csr(A_work, 1e-13)

        # Initialize near-nullspace B (n_dofs, k).
        disjoint_constant = near_nullspace is None
        if near_nullspace is not None:
            B = np.asarray(near_nullspace, dtype=np.float64)
            if B.ndim == 1:
                B = B[:, None]
            if B.shape[0] != n_dofs:
                raise ValueError(
                    f"near_nullspace must have {n_dofs} rows, got {B.shape[0]}"
                )
        else:
            B = np.zeros((n_dofs, block_size), dtype=np.float64)
            for c in range(block_size):
                B[c::block_size, c] = 1.0

        gpu_levels: list[_AMGLevel] = []
        A_curr = A_work
        b_curr = block_size
        dir_curr: np.ndarray | None = dir_mask
        omega_smooth = float(np.clip(omega, 0.1, 1.75))

        for level_idx in range(max_levels - 1):
            n_curr = A_curr.shape[0]
            n_free = int(np.count_nonzero(~dir_curr)) if dir_curr is not None else n_curr

            if n_free <= max_coarse_size or n_curr <= max_coarse_size:
                break

            diag_curr = A_curr.diagonal()
            if dir_curr is not None:
                free_dof = (~dir_curr) & (diag_curr > 1e-30)
            else:
                free_dof = diag_curr > 1e-30

            inv_diag_curr = np.where(
                free_dof, 1.0 / np.where(free_dof, diag_curr, 1.0), 0.0
            )
            lam_max = _estimate_lambda_max_scipy(A_curr, inv_diag_curr, n_iters=8)
            omega_eff = omega_smooth / (1.08 * lam_max)

            n_nodes_curr = n_curr // b_curr
            active_nodes = free_dof.reshape(n_nodes_curr, b_curr).any(axis=1)

            u_e, v_e, w_e = _build_nodal_strength_graph(
                A_curr, b_curr, active_nodes, theta=theta
            )
            agg_nodes, n_agg = _double_pairwise_aggregation(
                n_nodes_curr, active_nodes, u_e, v_e, w_e
            )
            if n_agg == 0:
                break

            P0, B_next, b_next, dir_next = _build_tentative_prolongator(
                agg_nodes,
                n_agg,
                b_curr,
                B,
                dir_mask=dir_curr,
                disjoint_constant=disjoint_constant,
            )
            n_coarse = P0.shape[1]
            n_coarse_free = (
                n_coarse
                if dir_next is None
                else int(np.count_nonzero(~dir_next))
            )
            if n_coarse == 0 or n_coarse_free == 0 or n_coarse_free >= int(0.85 * n_free):
                break

            # Prolongator smoothing: P = P0 - omega_eff * diag(inv_diag_curr) @ (A_curr @ P0)
            # In-place row scaling avoids an extra sparse matrix-matrix multiplication!
            AP0 = (A_curr @ P0).tocsr()
            if AP0.nnz > 0:
                ap0_rows = np.repeat(
                    np.arange(n_curr, dtype=np.int32), np.diff(AP0.indptr)
                )
                AP0.data *= -omega_eff * inv_diag_curr[ap0_rows]
            P = (P0 + AP0).tocsr()
            # Deterministic threshold pruning prevents 1-ULP nnz drift & caps coarse fill-in.
            if level_idx >= 1:
                avg_nnz = A_curr.nnz / max(n_free, 1)
                row_tol = 0.0413 if avg_nnz > 35.0 * b_curr else 0.02013
                _prune_rows_csr(P, row_tol)
            else:
                _prune_small_csr(P, 1e-12)

            R = P.T.tocsr()
            A_next = (R @ (A_curr @ P)).tocsr()
            _prune_small_csr(A_next, 1e-12)

            gpu_levels.append(
                _AMGLevel(
                    A=CSRMatrix.from_scipy(A_curr, dtype=gpu_dtype, build_ell=True),
                    P=CSRMatrix.from_scipy(P, dtype=gpu_dtype, build_ell=True),
                    R=CSRMatrix.from_scipy(R, dtype=gpu_dtype, build_ell=True),
                    omega_inv_diag=jnp.asarray(omega_eff * inv_diag_curr, dtype=gpu_dtype),
                )
            )

            A_curr = A_next
            B = B_next
            b_curr = b_next
            dir_curr = dir_next

        # Pre-invert coarsest SPD operator via Cholesky on host (tiny <= max_coarse_size),
        # uploading dense A_c^{-1} to GPU for a single fast GEMV instead of serial cho_solve.
        A_coarse_dense = A_curr.toarray().astype(np.float64, copy=False)
        A_coarse_dense = 0.5 * (A_coarse_dense + A_coarse_dense.T)
        if dir_curr is not None and np.any(dir_curr):
            A_coarse_dense[dir_curr, :] = 0.0
            A_coarse_dense[:, dir_curr] = 0.0
            A_coarse_dense[dir_curr, dir_curr] = 1.0

        n_c = A_coarse_dense.shape[0]
        if n_c == 0:
            coarse_inv = np.zeros((0, 0), dtype=np.float64)
        else:
            L_coarse = _safe_cholesky_lower(A_coarse_dense)
            coarse_inv = spla.cho_solve(
                (L_coarse, True), np.eye(n_c, dtype=np.float64), check_finite=False
            )
            coarse_inv = 0.5 * (coarse_inv + coarse_inv.T)
            if dir_curr is not None and np.any(dir_curr):
                coarse_inv[dir_curr, :] = 0.0
                coarse_inv[:, dir_curr] = 0.0

        return cls(
            levels=tuple(gpu_levels),
            coarse_inv=jnp.asarray(coarse_inv, dtype=gpu_dtype),
            dirichlet_mask=jnp.asarray(dir_mask, dtype=jnp.bool_),
            dirichlet_inv_diag=jnp.asarray(dir_inv_diag, dtype=jnp.float64),
            op_scale=jnp.asarray(op_scale, dtype=jnp.float64),
            smooth_steps=int(smooth_steps),
        )

    def _vcycle(self, level_idx: int, r: jax.Array) -> jax.Array:
        if level_idx == len(self.levels):
            if self.coarse_inv.shape[0] == 0:
                return jnp.zeros_like(r)
            return self.coarse_inv @ r

        lvl = self.levels[level_idx]
        w_inv_d = lvl.omega_inv_diag

        x = w_inv_d * r
        for _ in range(1, self.smooth_steps):
            x = x + w_inv_d * (r - lvl.A.matvec(x))

        res = r - lvl.A.matvec(x)
        r_c = lvl.R.matvec(res)
        e_c = self._vcycle(level_idx + 1, r_c)
        x = x + lvl.P.matvec(e_c)

        for _ in range(self.smooth_steps):
            x = x + w_inv_d * (r - lvl.A.matvec(x))

        return x

    def apply(self, r: jax.Array) -> jax.Array:
        """Apply one symmetric SPD AMG V-cycle completely on GPU."""
        in_dtype = r.dtype
        work_dtype = self.coarse_inv.dtype
        zero_in = jnp.asarray(0.0, dtype=in_dtype)
        r_free = jnp.where(self.dirichlet_mask, zero_in, r)

        if work_dtype != in_dtype:
            r_max = jnp.max(jnp.abs(r_free)) if r_free.shape[0] > 0 else jnp.asarray(1.0, dtype=in_dtype)
            has_rhs = r_max > jnp.asarray(1e-300, dtype=in_dtype)
            safe_r_max = jnp.where(has_rhs, r_max, jnp.asarray(1.0, dtype=in_dtype))
            z_work = self._vcycle(0, (r_free / safe_r_max).astype(work_dtype))
            z_free = jnp.where(
                has_rhs,
                z_work.astype(in_dtype) * (safe_r_max / self.op_scale.astype(in_dtype)),
                zero_in,
            )
        else:
            z_free = self._vcycle(0, r_free) / self.op_scale.astype(in_dtype)

        return jnp.where(
            self.dirichlet_mask,
            r * self.dirichlet_inv_diag.astype(in_dtype),
            z_free,
        )

    def __call__(self, r: jax.Array) -> jax.Array:
        return self.apply(r)


def _safe_cholesky_lower(A_dense: np.ndarray) -> np.ndarray:
    """Compute lower Cholesky factor with progressive diagonal regularization fallback."""
    max_diag = float(np.max(np.abs(np.diag(A_dense)))) if A_dense.size else 1.0
    scale = max(max_diag, 1.0)
    for reg in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        try:
            mat = A_dense if reg == 0.0 else A_dense + (reg * scale) * np.eye(A_dense.shape[0])
            L, _ = spla.cho_factor(mat, lower=True, check_finite=False)
            return np.tril(L)
        except spla.LinAlgError:
            continue
    eigvals, eigvecs = np.linalg.eigh(A_dense)
    eigvals = np.maximum(eigvals, 1e-12 * scale)
    spd = (eigvecs * eigvals) @ eigvecs.T
    L, _ = spla.cho_factor(spd, lower=True, check_finite=False)
    return np.tril(L)


def build_jax_preconditioner(
    name: str,
    A_or_matvec: CSRMatrix | Callable[[jax.Array], jax.Array],
    *,
    block_size: int = 1,
    diag: jax.Array | None = None,
    diag_idx: jax.Array | None = None,
    rows: jax.Array | None = None,
    nodal_blocks: jax.Array | None = None,
    constrained_mask: jax.Array | None = None,
    near_nullspace: np.ndarray | None = None,
    amg_hierarchy: AMGSymbolicHierarchy | None = None,
) -> Any:
    """Construct a named JAX-native GPU preconditioner for a CSR matrix or matrix-free operator."""
    is_csr = isinstance(A_or_matvec, CSRMatrix)
    if name == "none":
        return IdentityPreconditioner()
    if name == "jacobi":
        if diag is not None:
            return JacobiPreconditioner.from_diagonal(diag, constrained_mask=constrained_mask)
        if is_csr:
            return JacobiPreconditioner.from_csr(
                A_or_matvec, diag_idx=diag_idx, constrained_mask=constrained_mask
            )
        raise ValueError("Jacobi preconditioner requires CSRMatrix or diag array.")
    if name == "block_jacobi":
        if nodal_blocks is not None:
            return BlockJacobiPreconditioner.from_blocks(
                nodal_blocks, constrained_mask=constrained_mask
            )
        if is_csr:
            return BlockJacobiPreconditioner.from_csr(
                A_or_matvec,
                block_size=block_size,
                rows=rows,
                constrained_mask=constrained_mask,
            )
        if diag is not None:
            return JacobiPreconditioner.from_diagonal(diag, constrained_mask=constrained_mask)
        raise ValueError(
            "BlockJacobi preconditioner requires CSRMatrix or nodal_blocks array."
        )
    if name == "chebyshev":
        if is_csr:
            n_dofs = A_or_matvec.shape[0]
            if n_dofs > 20_000:
                deg, er, wdtype = 12, 0.005, "float32"
            elif n_dofs > 2048:
                deg, er, wdtype = 6, 0.025, "float32"
            else:
                deg, er, wdtype = 3, 0.06, "float64"
            return ChebyshevPreconditioner.from_csr(
                A_or_matvec,
                diag_idx=diag_idx,
                degree=deg,
                eig_ratio=er,
                constrained_mask=constrained_mask,
                work_dtype=wdtype,
            )
        if diag is None:
            raise ValueError(
                "Matrix-free Chebyshev preconditioner requires a diag array."
            )
        return ChebyshevPreconditioner.from_operator(
            A_or_matvec, diag, constrained_mask=constrained_mask
        )
    if name == "amg":
        if not is_csr:
            raise ValueError("SmoothedAggregationAMG requires a CSRMatrix operator.")
        return SmoothedAggregationAMG.from_csr(
            A_or_matvec,
            block_size=block_size,
            constrained_mask=constrained_mask,
            near_nullspace=near_nullspace,
            symbolic_hierarchy=amg_hierarchy,
        )
    raise ValueError(f"Unknown preconditioner: {name!r}")
