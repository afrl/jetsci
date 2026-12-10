"""GPU-native Compressed Sparse Row (CSR) matrix container and utilities.

All sparse connectivity and index arrays use ``int32`` for optimal GPU memory
bandwidth, while matrix values default to ``float64`` (respecting input dtype).
For bounded-degree graphs (``max_nnz_per_row <= 96``), matrices can carry a
coalesced column-major ``(K, N)`` ELLPACK view so GPU SpMV compiles to a single
warp-coalesced XLA kernel with zero cuSPARSE FFI dispatch overhead and
automatic JAX differentiation/transposition.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse

# Maximum nonzeros per row for building the coalesced (K, N) ELLPACK view.
_DEFAULT_MAX_ELL_WIDTH = 96


def build_ell_map_numpy(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_rows: int,
    max_ell_width: int = _DEFAULT_MAX_ELL_WIDTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build transposed ``(K, N)`` ELLPACK gather maps from CSR ``(indptr, indices)``.

    Returns ``(ell_csr_idx, ell_indices, ell_mask)`` with shapes ``(K, n_rows)``
    when ``1 <= max_nnz_per_row <= max_ell_width`` and padding overhead is
    reasonable; otherwise returns ``None`` (caller falls back to ``BCSR``).
    """
    if n_rows == 0:
        return None
    counts = np.diff(indptr)
    if counts.size == 0:
        return None
    max_k = int(counts.max())
    if max_k == 0 or max_k > max_ell_width:
        return None
    nnz = int(indices.shape[0])
    # Avoid excessive memory blow-up on highly skewed graphs (e.g. star/dense row).
    if max_k * n_rows > max(6 * max(nnz, 1), 4096):
        return None

    rows = np.repeat(np.arange(n_rows, dtype=np.int32), counts)
    pos = np.arange(nnz, dtype=np.int32) - np.repeat(indptr[:-1].astype(np.int32), counts)

    ell_csr_idx = np.zeros((max_k, n_rows), dtype=np.int32)
    ell_indices = np.zeros((max_k, n_rows), dtype=np.int32)
    ell_mask = np.zeros((max_k, n_rows), dtype=bool)

    ell_csr_idx[pos, rows] = np.arange(nnz, dtype=np.int32)
    ell_indices[pos, rows] = indices.astype(np.int32, copy=False)
    ell_mask[pos, rows] = True
    return ell_csr_idx, ell_indices, ell_mask


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CSRMatrix:
    """JAX-pytree Compressed Sparse Row matrix with optional coalesced ELLPACK SpMV.

    When ``ell_data`` and ``ell_indices`` are present (populated automatically by
    sparse assembly routines or :meth:`CSRMatrix.from_scipy` with
    ``build_ell=True`` for bounded-degree graphs), :meth:`matvec` executes a
    warp-coalesced ``(K, N)`` XLA reduction kernel that avoids cuSPARSE FFI
    dispatch overhead and fuses cleanly inside ``jax.lax.while_loop``.
    """

    data: jax.Array
    indices: jax.Array
    indptr: jax.Array
    shape: tuple[int, int]
    ell_data: jax.Array | None = None
    ell_indices: jax.Array | None = None

    def tree_flatten(self):
        children = (
            self.data,
            self.indices,
            self.indptr,
            self.ell_data,
            self.ell_indices,
        )
        aux_data = (int(self.shape[0]), int(self.shape[1]))
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        data, indices, indptr, ell_data, ell_indices = children
        return cls(
            data=data,
            indices=indices,
            indptr=indptr,
            shape=aux_data,
            ell_data=ell_data,
            ell_indices=ell_indices,
        )

    @property
    def nnz(self) -> int:
        return int(self.data.shape[0])

    @property
    def dtype(self):
        return self.data.dtype

    def to_bcsr(self) -> jsparse.BCSR:
        """Zero-copy view as a JAX ``BCSR`` sparse matrix."""
        return jsparse.BCSR(
            (self.data, self.indices, self.indptr),
            shape=self.shape,
            indices_sorted=True,
            unique_indices=True,
        )

    def astype(self, dtype) -> CSRMatrix:
        """Return a view/copy with ``data`` (and ``ell_data`` if present) cast to ``dtype``."""
        if self.data.dtype == dtype:
            return self
        return CSRMatrix(
            data=self.data.astype(dtype),
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            ell_data=None if self.ell_data is None else self.ell_data.astype(dtype),
            ell_indices=self.ell_indices,
        )

    def scaled(self, factor: jax.Array) -> CSRMatrix:
        """Return ``factor * self`` preserving the coalesced ELLPACK view."""
        f = jnp.asarray(factor, dtype=self.data.dtype)
        return CSRMatrix(
            data=self.data * f,
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            ell_data=None if self.ell_data is None else self.ell_data * f,
            ell_indices=self.ell_indices,
        )

    def matvec(self, x: jax.Array) -> jax.Array:
        """Compute matrix-vector product ``A @ x`` on device."""
        if self.ell_data is not None and self.ell_indices is not None:
            return jnp.sum(self.ell_data * x[self.ell_indices], axis=0)
        return self.to_bcsr() @ x

    def rmatvec(self, x: jax.Array) -> jax.Array:
        """Compute transposed matrix-vector product ``A.T @ x`` on device."""
        zero_x = jnp.zeros((self.shape[1],), dtype=x.dtype)
        (y,) = jax.linear_transpose(self.matvec, zero_x)(x)
        return y

    def __matmul__(self, x: jax.Array) -> jax.Array:
        return self.matvec(x)

    def row_indices(self) -> jax.Array:
        """Return expanded row indices of shape ``(nnz,)``, ``int32``."""
        n_rows = self.shape[0]
        nnz = int(self.indices.shape[0])
        if n_rows == 0 or nnz == 0:
            return jnp.zeros((0,), dtype=jnp.int32)
        counts = jnp.diff(self.indptr)
        return jnp.repeat(
            jnp.arange(n_rows, dtype=jnp.int32),
            counts,
            total_repeat_length=nnz,
        )

    def diagonal(self, diag_idx: jax.Array | None = None) -> jax.Array:
        """Extract the main diagonal of the matrix.

        Uses an $O(N)$ gather when ``diag_idx`` is provided; otherwise falls
        back to a JIT-compatible $O(\text{nnz})$ vectorized extraction.
        """
        if diag_idx is not None:
            return self.data[diag_idx]
        n_diag = min(self.shape[0], self.shape[1])
        if n_diag == 0:
            return jnp.zeros((0,), dtype=self.data.dtype)
        rows = self.row_indices()
        is_diag = (rows == self.indices) & (rows < n_diag)
        safe_rows = jnp.where(is_diag, rows, 0)
        vals = jnp.where(is_diag, self.data, jnp.asarray(0.0, dtype=self.data.dtype))
        return jnp.zeros((n_diag,), dtype=self.data.dtype).at[safe_rows].add(vals)

    def todense(self) -> jax.Array:
        """Convert to a dense JAX array of shape ``self.shape``."""
        return self.to_bcsr().todense()

    def to_scipy_csr(self) -> sp.csr_matrix:
        """Transfer CSR buffers to host as a ``scipy.sparse.csr_matrix``."""
        return sp.csr_matrix(
            (
                np.asarray(self.data, dtype=np.float64),
                np.asarray(self.indices, dtype=np.int32),
                np.asarray(self.indptr, dtype=np.int32),
            ),
            shape=self.shape,
        )

    @classmethod
    def from_scipy(
        cls,
        matrix: sp.spmatrix,
        dtype: jnp.dtype | type = jnp.float64,
        *,
        build_ell: bool = False,
        max_ell_width: int = _DEFAULT_MAX_ELL_WIDTH,
    ) -> CSRMatrix:
        """Create a device :class:`CSRMatrix` from a SciPy sparse matrix."""
        csr = sp.csr_matrix(matrix)
        if not csr.has_canonical_format:
            csr.sum_duplicates()
            csr.sort_indices()
        indptr_np = csr.indptr.astype(np.int32, copy=False)
        indices_np = csr.indices.astype(np.int32, copy=False)
        np_dtype = np.float32 if dtype == jnp.float32 else np.float64
        data_np = csr.data.astype(np_dtype, copy=False)

        ell_data = None
        ell_indices = None
        if build_ell:
            ell_maps = build_ell_map_numpy(
                indptr_np, indices_np, int(csr.shape[0]), max_ell_width=max_ell_width
            )
            if ell_maps is not None:
                ell_csr_idx_np, ell_indices_np, ell_mask_np = ell_maps
                ell_data_np = np.where(ell_mask_np, data_np[ell_csr_idx_np], np_dtype(0.0))
                ell_data = jnp.asarray(ell_data_np, dtype=dtype)
                ell_indices = jnp.asarray(ell_indices_np, dtype=jnp.int32)

        return cls(
            data=jnp.asarray(data_np, dtype=dtype),
            indices=jnp.asarray(indices_np, dtype=jnp.int32),
            indptr=jnp.asarray(indptr_np, dtype=jnp.int32),
            shape=(int(csr.shape[0]), int(csr.shape[1])),
            ell_data=ell_data,
            ell_indices=ell_indices,
        )


def extract_nodal_blocks_csr(
    A: CSRMatrix,
    block_size: int,
    rows: jax.Array | None = None,
) -> jax.Array:
    """Extract dense ``(V, U, U)`` nodal diagonal blocks from a :class:`CSRMatrix`."""
    u = int(block_size)
    if u < 1:
        raise ValueError(f"block_size must be >= 1, got {u}")
    n_dofs = A.shape[0]
    if n_dofs != A.shape[1] or (n_dofs % u) != 0:
        raise ValueError(
            f"Matrix shape {A.shape} must be square and divisible by block_size={u}"
        )
    n_nodes = n_dofs // u
    if n_nodes == 0:
        return jnp.zeros((0, u, u), dtype=A.data.dtype)

    r = A.row_indices() if rows is None else rows
    c = A.indices
    node_r = r // u
    node_c = c // u
    in_block = node_r == node_c
    li = r - node_r * u
    lj = c - node_c * u

    safe_node = jnp.where(in_block, node_r, 0)
    safe_li = jnp.where(in_block, li, 0)
    safe_lj = jnp.where(in_block, lj, 0)
    vals = jnp.where(in_block, A.data, jnp.asarray(0.0, dtype=A.data.dtype))

    return (
        jnp.zeros((n_nodes, u, u), dtype=A.data.dtype)
        .at[safe_node, safe_li, safe_lj]
        .add(vals)
    )
