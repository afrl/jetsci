"""Fixed sparse-matrix GPU solver/AD benchmark (no FEA or history).

From JetSCI on Linux/CUDA:
  python -m pytest -s -q tests/test_sparse_matrix_ad_benchmark.py
  JETSCI_MATRIX_FILES=sparse_matrix_coo_500.csv,sparse_matrix_coo_1000.csv \
    python -m pytest -s -q tests/test_sparse_matrix_ad_benchmark.py
  JETSCI_MATRIX_METHOD=cg JETSCI_MATRIX_SHIFT=auto \
    python -m pytest -s -q tests/test_sparse_matrix_ad_benchmark.py

CSV files are headerless one-based row,col,value triplets. Default: original
500x500 matrix, GMRES/NONE. No symmetrization, diagonal insertion, or shift is
performed unless explicitly requested. CG requires a symmetric matrix; SHIFT=auto
adds max absolute row sum + 1 times I, making symmetric inputs positive definite.

PETSc uses JetSCI's prepared standalone KSP/device-buffer method with a test-side
custom_linear_solve AD adapter. This intentionally isolates the device path used
by differentiable SNES, NOT the public standalone differentiable_linear_solve
API (which currently stages through pure_callback). Setup/I/O are untimed.
Differentiation is w.r.t. two RHS parameters, NOT sparse matrix entries.
Set JETSCI_MATRIX_REBIND=1 to additionally benchmark persistent CUDA Vec
rebinding against the existing callback, using identical KSP settings and AD.
Rebinding setup is untimed; its conservative synchronization remains timed.
JETSCI_MATRIX_EVENT_HANDOFF=1 adds direct callback pointers and CUDA events
(CG/Jacobi only), without CuPy/DLPack in that callback. One completion-event
host wait remains; this is not a fully asynchronous solve.
Each matrix runs in a fresh child pytest process, including single-file runs.
Large arrays are runtime JIT operands, not closed-over compilation constants.
Keep XLA_PYTHON_CLIENT_PREALLOCATE=false in the launch environment so PETSc
and JAX can share GPU memory. No allocator settings are changed by this test.
"""

import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from threading import RLock
from time import perf_counter

import jax
import jax.numpy as jnp
import jax.experimental.sparse as jsparse
from jax.experimental.buffer_callback import buffer_callback
import numpy as np
import pytest
from scipy import sparse
from petsc4py import PETSc
import cupy as cp

import jetsci
from jetsci.lifecycle import build_linear_solver_with_reuse, destroy_linear_solver

jax.config.update("jax_enable_x64", True)


def _ready(tree):
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, tree,
    )


def _measure(function, *args):
    start = perf_counter()
    result = _ready(function(*args))
    return result, perf_counter() - start


def _memory_snapshot(stage, filename):
    """Untimed GPU-wide free memory plus JAX allocator accounting."""
    cp.cuda.runtime.deviceSynchronize()
    free, total = cp.cuda.runtime.memGetInfo()
    stats = jax.devices()[0].memory_stats() or {}
    print("MATRIX_MEMORY " + json.dumps({
        "file": filename, "stage": stage, "pid": os.getpid(),
        "gpu_free_bytes": int(free), "gpu_total_bytes": int(total),
        "jax_bytes_in_use": stats.get("bytes_in_use"),
        "jax_peak_bytes_in_use": stats.get("peak_bytes_in_use"),
        "cupy_pool_used_bytes": cp.get_default_memory_pool().used_bytes(),
        "preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "unset"),
    }), flush=True)


def _load_matrix(filename, shift):
    folder = Path(os.environ.get("JETSCI_MATRIX_DIR", Path(__file__).parent / "matrixFiles"))
    path = folder / filename
    if not path.is_file():
        raise FileNotFoundError(f"Matrix CSV not found: {path}. Set JETSCI_MATRIX_DIR or JETSCI_MATRIX_FILES.")
    triplets = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    if triplets.shape[1] != 3 or not np.isfinite(triplets).all():
        raise ValueError(f"Expected finite row,col,value triplets in {path}; got shape {triplets.shape}.")
    indices = triplets[:, :2]
    if np.any(indices < 1) or not np.array_equal(indices, np.floor(indices)):
        raise ValueError(f"Expected positive one-based integer indices in {path}; do not silently reindex zero-based input.")
    rows, cols = indices.astype(np.int64).T - 1
    n = int(max(rows.max(), cols.max())) + 1
    matrix = sparse.coo_matrix((triplets[:, 2], (rows, cols)), shape=(n, n)).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    del triplets, indices, rows, cols
    shift_value = (float(np.asarray(abs(matrix).sum(axis=1)).max()) + 1.0
                   if shift == "auto" else float(shift))
    if not np.isfinite(shift_value):
        raise ValueError("JETSCI_MATRIX_SHIFT must be finite, or 'auto'.")
    if shift_value != 0:
        matrix = matrix + shift_value * sparse.eye(n, format="csr")
        matrix.sort_indices()
    return matrix, shift_value


@pytest.mark.parametrize("filename", [name.strip() for name in os.environ.get(
    "JETSCI_MATRIX_FILES", "sparse_matrix_coo_500.csv",
).split(",") if name.strip()])
def test_sparse_matrix_linear_solve_and_ad(filename):
    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("Single-device benchmark: launch without mpiexec/multiple MPI ranks.")
    if os.environ.get("JETSCI_MATRIX_WORKER") != "1":
        # No GPU initialization or matrix loading in the parent. Process exit
        # releases child executables, CUDA pools, and any failed-test tracebacks
        # before the next matrix. Inherit stdout for live nohup progress.
        child_env = os.environ.copy()
        child_env.update(JETSCI_MATRIX_WORKER="1", JETSCI_MATRIX_FILES=filename)
        print("MATRIX_WORKER " + json.dumps({"file": filename, "parent_pid": os.getpid()}), flush=True)
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-s", "-q", str(Path(__file__).resolve())],
            env=child_env, cwd=Path(__file__).resolve().parents[1], check=False,
        )
        assert completed.returncode == 0, (
            f"Isolated matrix worker failed for {filename}: exit={completed.returncode}. "
            "See the child traceback above; no benchmark failure was suppressed."
        )
        return
    _run_matrix_benchmark(filename)


def _run_matrix_benchmark(filename):
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("This benchmark requires JAX CUDA and CUDA-enabled PETSc; no CPU fallback.")
    _memory_snapshot("before_setup", filename)
    method = os.environ.get("JETSCI_MATRIX_METHOD", "gmres").lower()
    if method not in ("cg", "gmres"):
        raise ValueError("JETSCI_MATRIX_METHOD must be 'cg' or 'gmres'; no algorithm fallback.")
    preconditioner = os.environ.get("JETSCI_MATRIX_PC", "jacobi" if method == "cg" else "none").lower()
    if preconditioner not in ("none", "jacobi"):
        raise ValueError("JETSCI_MATRIX_PC must be 'none' or 'jacobi'.")
    matrix, shift = _load_matrix(filename, os.environ.get("JETSCI_MATRIX_SHIFT", "0"))
    n = matrix.shape[0]
    if method == "cg":
        asymmetry = matrix - matrix.T
        if asymmetry.nnz and np.max(np.abs(asymmetry.data)) > 1e-12 * max(1., np.max(np.abs(matrix.data))):
            raise ValueError("CG requires symmetry. Use GMRES for this matrix; no automatic symmetrization.")
        if shift == 0:
            raise ValueError("CG needs an SPD operator, not symmetry alone. For these arbitrary CSVs, explicitly set JETSCI_MATRIX_SHIFT=auto or use GMRES.")
        del asymmetry
    diagonal = matrix.diagonal()
    if preconditioner == "jacobi" and np.any(diagonal == 0):
        raise ValueError("Jacobi requires a nonzero diagonal. Choose JETSCI_MATRIX_PC=none or explicitly request a diagonal shift.")
    rtol = float(os.environ.get("JETSCI_MATRIX_RTOL", "1e-8"))
    atol = float(os.environ.get("JETSCI_MATRIX_ATOL", "1e-12"))
    repeats = int(os.environ.get("JETSCI_MATRIX_REPEATS", "5"))
    warmup_max = int(os.environ.get("JETSCI_MATRIX_WARMUP_MAX", "8"))
    maxiter = int(os.environ.get("JETSCI_MATRIX_MAXITER", "10000"))
    restart = min(n, int(os.environ.get("JETSCI_MATRIX_RESTART", "500")))
    if not (rtol > 0 and atol >= 0 and repeats >= 1 and warmup_max >= 3 and maxiter >= 1 and restart >= 1):
        raise ValueError("Require RTOL>0, ATOL>=0, REPEATS>=1, WARMUP_MAX>=3, MAXITER>=1, RESTART>=1.")
    # JAX GMRES counts restart cycles, PETSc counts inner iterations. Give
    # both the same whole-cycle budget, and report it explicitly.
    cycles = max(1, math.ceil(maxiter / restart))
    iteration_budget = cycles * restart if method == "gmres" else maxiter
    csr = jsparse.CSR((jnp.asarray(matrix.data), jnp.asarray(matrix.indices, dtype=jnp.int32),
                      jnp.asarray(matrix.indptr, dtype=jnp.int32)), shape=matrix.shape)
    nnz = matrix.nnz
    host_coo = matrix.tocoo()
    coo = jetsci.COOData(shape=jnp.asarray(matrix.shape, dtype=jnp.int64), rows=jnp.asarray(host_coo.row),
                         cols=csr.indices, vals=csr.data)
    diagonal_device = jnp.asarray(diagonal)
    rng = np.random.default_rng(731)
    exact_host = rng.normal(size=(3, n))
    exact = jnp.asarray(exact_host)
    # Manufactured RHS construction is untimed CPU sparse setup, not a JIT
    # closing over hundreds of MB of sparse coefficients. No dense A exists.
    rhs_vectors = jnp.asarray((matrix @ exact_host.T).T.copy())
    weights = jnp.asarray(matrix.T @ rng.normal(size=n))
    weights = weights / jnp.linalg.norm(weights)
    theta, direction = jnp.array([.2, -.15]), jnp.array([.3, -.4])
    _ready((coo, csr, rhs_vectors, exact, weights))
    del matrix, host_coo, exact_host, diagonal
    gc.collect()
    _memory_snapshot("before_petsc_setup", filename)

    def rhs(p, basis):
        return basis[0] + p[0] * basis[1] + p[1] * basis[2]

    def exact_solution(p):
        return exact[0] + p[0] * exact[1] + p[1] * exact[2]

    def jax_solve(p, operator, basis, diag, loss_weights):
        del loss_weights
        M = (lambda v: v / diag) if preconditioner == "jacobi" else None
        if method == "cg":
            return jax.scipy.sparse.linalg.cg(operator, rhs(p, basis), M=M, tol=rtol,
                                              atol=atol, maxiter=maxiter)[0]
        return jax.scipy.sparse.linalg.gmres(
            operator, rhs(p, basis), M=M, tol=rtol, atol=atol, restart=restart,
            maxiter=cycles, solve_method="incremental",
        )[0]

    options = jetsci.LinearSolverOptions(
        linear_solver_type=(jetsci.LinearSolverType.PETSC_CG if method == "cg"
                            else jetsci.LinearSolverType.PETSC_GMRES),
        linear_preconditioner_type=(jetsci.PreconditionerType.PETSC_JACOBI
                                   if preconditioner == "jacobi" else jetsci.PreconditionerType.PETSC_NONE),
        linear_relative_tol=rtol, linear_absolute_tol=atol, linear_max_iter=iteration_budget,
    )
    setup_start = perf_counter()
    solver, options = build_linear_solver_with_reuse(options, coo)
    try:
        if method == "gmres":
            solver.ksp.setGMRESRestart(restart)
        # Left preconditioning matches JAX GMRES; the default preconditioned
        # norm is retained. Independent true residual checks below are mandatory.
        solver.ksp.setPCSide(PETSc.PC.Side.LEFT)
        solver.ksp.setUp()
        cp.cuda.runtime.deviceSynchronize()
        setup_elapsed = perf_counter() - setup_start
        rebind_option = os.environ.get("JETSCI_MATRIX_REBIND", "0")
        if rebind_option not in {"0", "1"}:
            raise ValueError("JETSCI_MATRIX_REBIND must be 0 or 1")
        use_rebinding = rebind_option == "1"
        rebind_setup_elapsed = None
        if use_rebinding:
            start = perf_counter()
            solver.prepare_cuda_rebinding(n)
            cp.cuda.runtime.deviceSynchronize()
            rebind_setup_elapsed = perf_counter() - start
        event_option = os.environ.get("JETSCI_MATRIX_EVENT_HANDOFF", "0")
        if event_option not in {"0", "1"}:
            raise ValueError("JETSCI_MATRIX_EVENT_HANDOFF must be 0 or 1")
        use_events = event_option == "1"
        event_setup_elapsed = None
        if use_events:
            start = perf_counter()
            solver.prepare_cuda_event_rebinding(n)
            cp.cuda.runtime.deviceSynchronize()
            event_setup_elapsed = perf_counter() - start
        # PETSc owns its assembled numerical matrix after setValuesCOO. The
        # wrapper's retained COO and pattern are ONLY for future operator
        # updates, which this fixed-matrix benchmark never performs. Release
        # that metadata explicitly; CSR values/columns are shared JAX storage.
        solver._coo_data = None
        solver._sparsity_pattern = None
        del coo
        gc.collect()
        _memory_snapshot("after_petsc_setup_and_coo_release", filename)
        print("MATRIX_CONFIG " + json.dumps({
            "file": filename, "n": n, "nnz": nnz, "diagonal_shift": shift,
            "method": method, "pc": preconditioner, "rtol": rtol, "atol": atol,
            "max_inner_iterations": iteration_budget, "restart": restart if method == "gmres" else None,
            "jax_gmres_cycles": cycles if method == "gmres" else None,
            "petsc_setup_s": setup_elapsed,
            "cuda_rebinding": use_rebinding,
            "cuda_rebinding_setup_s": rebind_setup_elapsed,
            "cuda_rebinding_barriers": "device synchronization before place and before reset",
            "cuda_event_handoff": use_events,
            "cuda_event_setup_s": event_setup_elapsed,
            "cuda_event_completion": "host wait on PETSc completion event before Vec reset; no global device barrier in callback",
            "jax_csr_bytes": sum(array.nbytes for array in (csr.data, csr.indices, csr.indptr)),
            "isolated_worker_pid": os.getpid(),
            "jit_matrix_operands": "explicit runtime inputs, not captured constants",
            "path": "prepared JetSCI device buffers; fixed matrix; RHS-parameter AD; no pure_callback",
        }), flush=True)

        solve_lock = RLock()

        def apply_petsc(out, b, transpose, rebound=False, ctx=None, events=False):
            # Primal and tangent callbacks may be scheduled independently.
            # They share one mutable KSP, just as in the SNES device path.
            with solve_lock:
                if events:
                    solver.solve_from_device_buffers_events(ctx, out=out, rhs=b, transpose=transpose)
                else:
                    device_solve = (solver.solve_from_device_buffers_rebound if rebound
                                    else solver.solve_from_device_buffers)
                    device_solve(out=out, rhs=b, transpose=transpose)
                reason = int(solver.ksp.getConvergedReason())
                if reason <= 0:
                    raise RuntimeError(f"PETSc {method} failed: transpose={transpose}, reason={reason}, iterations={solver.ksp.getIterationNumber()}. Inspect conditioning/settings; no fallback.")

        def callback(ctx, out, b):
            apply_petsc(out, b, False)

        def transpose_callback(ctx, out, b):
            apply_petsc(out, b, True)

        def solve_callback(_, b):
            return buffer_callback(callback, jax.ShapeDtypeStruct(b.shape, b.dtype),
                                   vmap_method="sequential")(b)

        def transpose_solve_callback(_, b):
            return buffer_callback(transpose_callback, jax.ShapeDtypeStruct(b.shape, b.dtype),
                                   vmap_method="sequential")(b)

        def petsc_solve(p, operator, basis, diag, loss_weights):
            del diag, loss_weights
            return jax.lax.custom_linear_solve(
                lambda v: operator @ v, rhs(p, basis), solve=solve_callback,
                transpose_solve=transpose_solve_callback, symmetric=(method == "cg"),
            )

        solvers = {"PETSc": jax.jit(petsc_solve), "JAX": jax.jit(jax_solve)}
        def make_alternative_solve(events):
            def rebound_callback(ctx, out, b):
                apply_petsc(out, b, False, rebound=True, ctx=ctx, events=events)

            def rebound_transpose_callback(ctx, out, b):
                apply_petsc(out, b, True, rebound=True, ctx=ctx, events=events)

            def rebound_solve_callback(_, b):
                return buffer_callback(rebound_callback, jax.ShapeDtypeStruct(b.shape, b.dtype),
                                       vmap_method="sequential")(b)

            def rebound_transpose_solve_callback(_, b):
                return buffer_callback(rebound_transpose_callback, jax.ShapeDtypeStruct(b.shape, b.dtype),
                                       vmap_method="sequential")(b)

            def rebound_solve(p, operator, basis, diag, loss_weights):
                del diag, loss_weights
                return jax.lax.custom_linear_solve(
                    lambda v: operator @ v, rhs(p, basis), solve=rebound_solve_callback,
                    transpose_solve=rebound_transpose_solve_callback, symmetric=(method == "cg"),
                )

            return jax.jit(rebound_solve)

        if use_rebinding:
            solvers["PETSc_rebound"] = make_alternative_solve(events=False)
        if use_events:
            solvers["PETSc_events"] = make_alternative_solve(events=True)

        def make_objective(solve):
            def objective(p, operator, basis, diag, loss_weights):
                return jnp.vdot(loss_weights, solve(p, operator, basis, diag, loss_weights))
            return objective

        def make_jvp(solve):
            def solve_jvp(p, d, operator, basis, diag, loss_weights):
                return jax.jvp(lambda q: solve(q, operator, basis, diag, loss_weights),
                               (p,), (d,))
            return jax.jit(solve_jvp)

        objectives = {name: make_objective(solve)
                      for name, solve in solvers.items()}
        matrix_operands = (csr, rhs_vectors, diagonal_device, weights)
        phases = {
            "primal": (solvers, (theta, *matrix_operands)),
            "solve_plus_jvp": ({name: make_jvp(solve)
                                for name, solve in solvers.items()}, (theta, direction, *matrix_operands)),
            "value_and_grad": ({name: jax.jit(jax.value_and_grad(loss, argnums=0))
                                for name, loss in objectives.items()}, (theta, *matrix_operands)),
        }
        expected_x = exact_solution(theta)
        expected_jvp = direction @ exact[1:]
        expected_gradient = exact[1:] @ weights
        check_tol = float(os.environ.get("JETSCI_MATRIX_CHECK_RTOL", "1e-4"))
        for phase, (functions, arguments) in phases.items():
            _memory_snapshot("before_" + phase, filename)
            first, samples, warmups = {}, {key: [] for key in functions}, {}
            for name, function in functions.items():
                result, first[name] = _measure(function, *arguments)
                _memory_snapshot("after_first_" + phase + "_" + name, filename)
                if phase == "primal":
                    x = result
                    residual_norm = float(jnp.linalg.norm(csr @ x - rhs(theta, rhs_vectors)))
                    bound = max(atol, rtol * float(jnp.linalg.norm(rhs(theta, rhs_vectors))))
                    print("MATRIX_CHECK " + json.dumps({"backend": name, "residual_norm": residual_norm,
                          "requested_residual_bound": bound,
                          "relative_solution_error": float(jnp.linalg.norm(x - expected_x) / jnp.linalg.norm(expected_x)),
                          "petsc_iterations": solver.ksp.getIterationNumber() if name.startswith("PETSc") else None}), flush=True)
                    assert residual_norm <= 5 * bound, (name, residual_norm, bound)
                    np.testing.assert_allclose(x, expected_x, rtol=check_tol, atol=check_tol)
                elif phase == "solve_plus_jvp":
                    np.testing.assert_allclose(result[0], expected_x, rtol=check_tol, atol=check_tol)
                    np.testing.assert_allclose(result[1], expected_jvp, rtol=check_tol, atol=check_tol)
                    tangent_rhs = direction @ rhs_vectors[1:]
                    assert float(jnp.linalg.norm(csr @ result[1] - tangent_rhs)) <= 5 * max(atol, rtol * float(jnp.linalg.norm(tangent_rhs)))
                else:
                    np.testing.assert_allclose(result[0], jnp.vdot(weights, expected_x), rtol=check_tol, atol=check_tol)
                    np.testing.assert_allclose(result[1], expected_gradient, rtol=check_tol, atol=check_tol)
                warmups[name] = []
                for _ in range(warmup_max):
                    _, elapsed = _measure(function, *arguments)
                    warmups[name].append(elapsed)
                    recent = warmups[name][-3:]
                    if len(recent) == 3 and max(recent) <= 1.25 * min(recent):
                        break
                else:
                    pytest.fail(f"{phase}/{name}: warmup did not stabilize: {warmups[name]}; increase JETSCI_MATRIX_WARMUP_MAX.")
            for iteration in range(repeats):
                order = list(functions) if iteration % 2 == 0 else list(reversed(functions))
                for name in order:
                    _, elapsed = _measure(functions[name], *arguments)
                    samples[name].append(elapsed)
            medians = {name: float(np.median(times)) for name, times in samples.items()}
            print("MATRIX_TIMING " + json.dumps({"file": filename, "phase": phase,
                  "first_s": first, "warmups_s": warmups, "samples_s": samples,
                  "median_s": medians, "jax_over_petsc": medians["JAX"] / medians["PETSc"],
                  "jax_over_rebound": medians["JAX"] / medians["PETSc_rebound"] if use_rebinding else None,
                  "baseline_over_rebound": medians["PETSc"] / medians["PETSc_rebound"] if use_rebinding else None,
                  "jax_over_events": medians["JAX"] / medians["PETSc_events"] if use_events else None,
                  "baseline_over_events": medians["PETSc"] / medians["PETSc_events"] if use_events else None}), flush=True)
            _memory_snapshot("after_" + phase, filename)
    finally:
        destroy_linear_solver(options.solver_key)
