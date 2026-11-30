"""Square-matrix density sweep: PETSc vs JAX CSR, CG/GMRES and RHS JVP.

Run from JetSCI on Linux/CUDA (NOT the Windows source machine)::

  nohup env XLA_PYTHON_CLIENT_PREALLOCATE=false JETSCI_DENSITY_SHIFT=auto \
    /home/alberto/venvs/mpi-gpu/bin/python -m pytest -s -q \
    tests/test_sparse_matrix_density_jvp_benchmark.py > density_jvp.out 2>&1 &

Original, unshifted matrices with matched GMRES/NONE:
  nohup env XLA_PYTHON_CLIENT_PREALLOCATE=false JETSCI_DENSITY_METHOD=gmres \
    JETSCI_DENSITY_PC=none JETSCI_DENSITY_SHIFT=0 JETSCI_DENSITY_RESTART=1500 \
    /home/alberto/venvs/mpi-gpu/bin/python -m pytest -s -q \
    tests/test_sparse_matrix_density_jvp_benchmark.py > density_gmres.out 2>&1 &

Discovers matrixFiles/sparse_matrix_coo_sparcityScaling_*.csv, numeric order.
JETSCI_DENSITY_DIR overrides that directory; JETSCI_DENSITY_FILES optionally
selects comma-separated basenames, including sparse_matrix_coo_500.csv for a
small single-matrix check. Each file gets a fresh subprocess. No FEA.
Matrix size is inferred from CSV indices; optional JETSCI_DENSITY_N asserts the
expected size. Select a 1000/1500/etc. dataset with JETSCI_DENSITY_DIR. Density
uses the actual n*n denominator. CSVs must include their final row/column index.

These CSVs contain symmetric indefinite matrices. SHIFT=auto EXPLICITLY adds
(max absolute row sum + 1) I, guaranteeing SPD for symmetric input. Default
SHIFT=0 does not alter the matrix. CG fails if SPD cannot be certified by strict
diagonal dominance; GMRES requires neither symmetry nor positive definiteness.
Numeric positive shifts are supported, but never silently applied.
Report actual density, original/shifted nnz, shift and diagonal-dominance bound;
do not interpret filename suffix as measured density or shift as original data.

JETSCI_DENSITY_METHOD=cg (default, preserves previous runs) or gmres.
JETSCI_DENSITY_PC=jacobi (CG default) or none (GMRES default); both choices work
with either solver. Both backends use zero guesses, float64 and the same
tolerances. No natural-norm calibration or automatic algorithm substitution.
GMRES uses matched RESTART=500 (capped at n), left preconditioning and JAX's
incremental solve method. JAX MAXITER counts restart cycles, PETSc counts inner
iterations: round the requested budget UP to complete cycles for both and log
the effective budget. JETSCI_DENSITY_GMRES_SOLVE_METHOD=batched is also available;
it checks convergence at restart boundaries, unlike incremental mode.
PETSc uses its supported preconditioned norm for left GMRES; with PC=none this
is Euclidean. Independent ORIGINAL-system residual checks gate all speed ratios.
JETSCI_DENSITY_PETSC_GMRES_REFINEMENT=default|never|ifneeded|always controls
PETSc classical Gram-Schmidt reorthogonalization explicitly. Default preserves
PETSc's own setting. All non-default settings are scoped to this benchmark KSP
and logged; they are numerical algorithm choices, not hidden fallbacks.
JETSCI_DENSITY_PETSC_GMRES_ORTHOG=default|classical|modified explicitly selects
PETSc orthogonalization. Modified GS cannot be combined with a non-default
classical-GS refinement option. Defaults preserve the previous experiment.
DENSITY_KSP_VIEW prints the actual PETSc configuration outside timed solves.
Failed PETSc solves print DENSITY_KSP_FAILURE (including the true residual),
then still raise. Device synchronization/host copies there are FAILURE-ONLY.
Controls: JETSCI_DENSITY_RTOL=1e-8, ATOL=1e-12, MAXITER=10000, REPEATS=2,
WARMUPS=1, CHECK_RTOL=1e-5 (all with JETSCI_DENSITY_ prefix).
JETSCI_DENSITY_OUTPUT selects JSONL output directory (default tests/output/density_jvp).

AD is w.r.t. RHS parameters with FIXED A: b(p)=b0+p0*b1+p1*b2. No matrix-entry
derivatives or history. PETSc uses the existing prepared JetSCI device-buffer
KSP path with a test-side custom_linear_solve adapter (NOT the standalone public
pure_callback API). Native JAX uses CG or GMRES with CSR matvecs.
Phases: primal, solve_plus_jvp (returns primal AND tangent), tangent_only_jvp
(returns tangent only; compiler may eliminate the independent primal solve).
Assembly, I/O, setup, compilation, validation and warmups are excluded from
warm wall times. All timed outputs are synchronized and residual-checked.
This is a performance benchmark, not an assertion that either backend wins.
"""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import RLock
from time import perf_counter

import cupy as cp
import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
from jax.experimental.buffer_callback import buffer_callback
import numpy as np
from petsc4py import PETSc
import pytest
from scipy import sparse

import jetsci
from jetsci.lifecycle import build_linear_solver_with_reuse, destroy_linear_solver
from test_sparse_matrix_ad_benchmark import _load_matrix

jax.config.update("jax_enable_x64", True)


def matrix_files():
    folder = Path(os.environ.get("JETSCI_DENSITY_DIR", Path(__file__).parent / "matrixFiles"))
    selected = os.environ.get("JETSCI_DENSITY_FILES")
    if selected is not None:
        files = [s.strip() for s in selected.split(",") if s.strip()]
        if not files or len(set(files)) != len(files):
            raise ValueError("JETSCI_DENSITY_FILES must contain distinct nonempty CSV basenames.")
    else:
        files = [p.name for p in folder.glob("sparse_matrix_coo_sparcityScaling_*.csv")]
    if not files:
        raise FileNotFoundError(f"No density-series CSVs in {folder}; set JETSCI_DENSITY_DIR.")
    for name in files:
        if Path(name).name != name or not (
            re.fullmatch(r"sparse_matrix_coo_sparcityScaling_\d+\.csv", name)
            or name == "sparse_matrix_coo_500.csv"
        ):
            raise ValueError(f"Expected a density-series CSV basename or sparse_matrix_coo_500.csv, received {name!r}.")
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing density matrix {folder / name}.")
    return sorted(files, key=lambda name: int(Path(name).stem.rsplit("_", 1)[1]))


@pytest.mark.parametrize("filename", matrix_files())
def test_density_linear_solve_and_jvp(filename):
    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("One CUDA device/MPI rank only; launch without mpiexec.")
    if os.environ.get("JETSCI_DENSITY_WORKER") != "1":
        if os.environ.get("PETSC_OPTIONS", "").strip():
            raise ValueError("Unset PETSC_OPTIONS; this benchmark requires controlled, uninstrumented CG/GMRES settings.")
        env = os.environ.copy()
        env.update(JETSCI_DENSITY_WORKER="1", JETSCI_DENSITY_FILES=filename)
        child = subprocess.run([sys.executable, "-m", "pytest", "-s", "-q", str(Path(__file__).resolve())],
                               env=env, cwd=Path(__file__).resolve().parents[1], check=False)
        assert child.returncode == 0, f"Density worker failed for {filename}, exit={child.returncode}; see preceding output. No fallback applied."
        return
    run_matrix(filename)


def measure(function, arguments):
    cp.cuda.runtime.deviceSynchronize()
    start = perf_counter()
    result = jax.tree_util.tree_map(lambda x: x.block_until_ready(), function(*arguments))
    cp.cuda.runtime.deviceSynchronize()
    return result, perf_counter() - start


def load_density_matrix(filename, *, method="cg"):
    """Shared validation; CG diagnostics retain the default SPD requirement."""
    if method not in ("cg", "gmres"):
        raise ValueError("Expected method='cg' or 'gmres'; select the algorithm explicitly, without fallback.")
    old_dir = os.environ.get("JETSCI_MATRIX_DIR")
    os.environ["JETSCI_MATRIX_DIR"] = os.environ.get("JETSCI_DENSITY_DIR", str(Path(__file__).parent / "matrixFiles"))
    try:
        original, _ = _load_matrix(filename, "0")
    finally:
        if old_dir is None:
            del os.environ["JETSCI_MATRIX_DIR"]
        else:
            os.environ["JETSCI_MATRIX_DIR"] = old_dir
    n = original.shape[0]
    expected_n = os.environ.get("JETSCI_DENSITY_N")
    if n < 1 or original.shape != (n, n) or (expected_n is not None and n != int(expected_n)):
        raise ValueError(f"Expected square matrix of size JETSCI_DENSITY_N={expected_n or 'inferred'}, received {original.shape} in {filename}.")
    delta = original - original.T
    symmetry_error = float(sparse.linalg.norm(delta) / max(sparse.linalg.norm(original), np.finfo(float).tiny))
    if method == "cg" and symmetry_error > 1e-12:
        raise ValueError(f"CG requires symmetry; {filename} has relative asymmetry={symmetry_error}. No symmetrization/fallback.")
    shift_option = os.environ.get("JETSCI_DENSITY_SHIFT", "0")
    row_sums = np.asarray(abs(original).sum(axis=1)).ravel()
    shift = float(row_sums.max()) + 1.0 if shift_option == "auto" else float(shift_option)
    if not np.isfinite(shift) or shift < 0:
        raise ValueError("JETSCI_DENSITY_SHIFT must be a finite nonnegative number or 'auto'.")
    matrix = (original + shift * sparse.eye(n, format="csr")) if shift else original.copy()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    diagonal = matrix.diagonal()
    lower_bound = float(np.min(diagonal - (np.asarray(abs(matrix).sum(axis=1)).ravel() - abs(diagonal))))
    if method == "cg" and lower_bound <= 0:
        raise ValueError(f"{filename}: strict diagonal dominance cannot certify SPD (bound={lower_bound}). Explicitly set JETSCI_DENSITY_SHIFT=auto for these indefinite CSVs; no shift was silently applied.")
    return original, matrix, shift_option, shift, symmetry_error, lower_bound


def gmres_options(orthogonalization, refinement):
    """Build scoped PETSc option values; reject contradictory configurations."""
    if orthogonalization not in ("default", "classical", "modified"):
        raise ValueError("Set JETSCI_DENSITY_PETSC_GMRES_ORTHOG=default|classical|modified; no orthogonalization fallback is performed.")
    if refinement not in ("default", "never", "ifneeded", "always"):
        raise ValueError("Set JETSCI_DENSITY_PETSC_GMRES_REFINEMENT=default|never|ifneeded|always; no automatic numerical fallback is performed.")
    if orthogonalization == "modified" and refinement != "default":
        raise ValueError("Modified Gram-Schmidt cannot use classical-GS refinement. Unset JETSCI_DENSITY_PETSC_GMRES_REFINEMENT or set it to default.")
    values = {}
    if orthogonalization == "modified":
        values["ksp_gmres_modifiedgramschmidt"] = "true"
    elif orthogonalization == "classical" or refinement != "default":
        values["ksp_gmres_classicalgramschmidt"] = "true"
    if refinement != "default":
        values["ksp_gmres_cgs_refinement_type"] = "refine_" + refinement
    return values


def run_matrix(filename):
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("Requires CUDA JAX and CUDA-enabled PETSc; no CPU fallback.")
    rtol = float(os.environ.get("JETSCI_DENSITY_RTOL", "1e-8"))
    atol = float(os.environ.get("JETSCI_DENSITY_ATOL", "1e-12"))
    check_rtol = float(os.environ.get("JETSCI_DENSITY_CHECK_RTOL", "1e-5"))
    maxiter = int(os.environ.get("JETSCI_DENSITY_MAXITER", "10000"))
    method = os.environ.get("JETSCI_DENSITY_METHOD", "cg").lower()
    pc = os.environ.get("JETSCI_DENSITY_PC", "jacobi" if method == "cg" else "none").lower()
    if method not in ("cg", "gmres") or pc not in ("none", "jacobi"):
        raise ValueError("Set JETSCI_DENSITY_METHOD=cg|gmres and JETSCI_DENSITY_PC=none|jacobi; no algorithm/preconditioner fallback.")
    restart_requested = int(os.environ.get("JETSCI_DENSITY_RESTART", "500"))
    gmres_solve_method = os.environ.get("JETSCI_DENSITY_GMRES_SOLVE_METHOD", "incremental")
    refinement = os.environ.get("JETSCI_DENSITY_PETSC_GMRES_REFINEMENT", "default").lower()
    orthogonalization = os.environ.get("JETSCI_DENSITY_PETSC_GMRES_ORTHOG", "default").lower()
    gmres_values = gmres_options(orthogonalization, refinement)
    if method != "gmres" and gmres_values:
        raise ValueError("PETSc GMRES orthogonalization/refinement requires JETSCI_DENSITY_METHOD=gmres; remove those options for CG.")
    if restart_requested < 1 or gmres_solve_method not in ("incremental", "batched"):
        raise ValueError("Require JETSCI_DENSITY_RESTART>=1 and JETSCI_DENSITY_GMRES_SOLVE_METHOD=incremental|batched.")
    repeats = int(os.environ.get("JETSCI_DENSITY_REPEATS", "2"))
    warmups = int(os.environ.get("JETSCI_DENSITY_WARMUPS", "1"))
    if not (np.isfinite([rtol, atol, check_rtol]).all() and rtol > 0 and atol >= 0 and check_rtol > 0
            and min(maxiter, repeats, warmups) >= 1):
        raise ValueError("Require finite RTOL>0, ATOL>=0, CHECK_RTOL>0 and MAXITER/REPEATS/WARMUPS>=1.")
    original, matrix, shift_option, shift, symmetry_error, lower_bound = load_density_matrix(filename, method=method)
    n = matrix.shape[0]
    restart = min(n, restart_requested)
    cycles = math.ceil(maxiter / restart)
    iteration_budget = cycles * restart if method == "gmres" else maxiter
    diagonal = matrix.diagonal()
    if pc == "jacobi" and np.any(diagonal == 0):
        raise ValueError(f"{filename}: Jacobi requires nonzero diagonal entries. Select JETSCI_DENSITY_PC=none or explicitly request a shift; no replacement diagonal is inserted.")
    csr = jsparse.CSR((jnp.asarray(matrix.data), jnp.asarray(matrix.indices, dtype=jnp.int32),
                      jnp.asarray(matrix.indptr, dtype=jnp.int32)), shape=matrix.shape)
    diag = jnp.asarray(diagonal)
    rng = np.random.default_rng(731)
    exact = rng.normal(size=(3, n))
    basis_host = (matrix @ exact.T).T.copy()
    basis = jnp.asarray(basis_host)
    theta = jnp.array([.2, -.15], dtype=jnp.float64)
    direction = jnp.array([.3, -.4], dtype=jnp.float64)
    expected = exact[0] + .2 * exact[1] - .15 * exact[2]
    expected_dot = .3 * exact[1] - .4 * exact[2]
    b_host = basis_host[0] + .2 * basis_host[1] - .15 * basis_host[2]
    dot_host = .3 * basis_host[1] - .4 * basis_host[2]
    host_coo = matrix.tocoo()
    options = jetsci.LinearSolverOptions(
        linear_solver_type=(jetsci.LinearSolverType.PETSC_CG if method == "cg" else jetsci.LinearSolverType.PETSC_GMRES),
        linear_preconditioner_type=(jetsci.PreconditionerType.PETSC_JACOBI if pc == "jacobi" else jetsci.PreconditionerType.PETSC_NONE),
        linear_relative_tol=rtol, linear_absolute_tol=atol, linear_max_iter=iteration_budget)
    start = perf_counter()
    solver, options = build_linear_solver_with_reuse(options, jetsci.COOData(
        shape=jnp.asarray(matrix.shape), rows=jnp.asarray(host_coo.row),
        cols=jnp.asarray(host_coo.col), vals=jnp.asarray(host_coo.data)))
    try:
        if method == "gmres":
            solver.ksp.setGMRESRestart(restart)
            solver.ksp.setPCSide(PETSc.PC.Side.LEFT)
            if gmres_values:
                # Use PETSc 3.24's documented options API; do not assume newer
                # petsc4py exposes direct orthogonalization/refinement setters.
                prefix = "density_gmres_"
                previous_prefix = solver.ksp.getOptionsPrefix()
                db = PETSc.Options()
                keys = [prefix + "ksp_gmres_classicalgramschmidt",
                        prefix + "ksp_gmres_modifiedgramschmidt",
                        prefix + "ksp_gmres_cgs_refinement_type"]
                if any(db.hasName(key) for key in keys):
                    raise ValueError("Density GMRES option prefix is already in use; clear density_gmres_* options before this controlled experiment.")
                try:
                    solver.ksp.setOptionsPrefix(prefix)
                    for key, value in gmres_values.items():
                        db[prefix + key] = value
                    solver.ksp.setFromOptions()
                finally:
                    for key in keys:
                        if db.hasName(key):
                            del db[key]
                    solver.ksp.setOptionsPrefix(previous_prefix or "")
        solver.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED if method == "cg"
                               else PETSc.KSP.NormType.PRECONDITIONED)
        solver.ksp.setInitialGuessNonzero(False)
        solver.ksp.setUp()
        cp.cuda.runtime.deviceSynchronize()
        setup_s = perf_counter() - start
        if solver.ksp.getType() != method or solver.ksp.getPC().getType() != pc or "cusparse" not in solver.operator_matrix.getType():
            raise RuntimeError(f"Expected {method}/{pc} with a CUDA cuSPARSE matrix; inspect JetSCI/PETSc configuration. No CPU fallback.")
        if method == "gmres":
            print(f"DENSITY_KSP_VIEW file={filename}; requested_orthogonalization={orthogonalization}; requested_refinement={refinement}", flush=True)
            solver.ksp.view()
        lock = RLock()

        def apply_petsc(out, b, transpose):
            with lock:
                solver.solve_from_device_buffers(out=out, rhs=b, transpose=transpose)
                if solver.ksp.getConvergedReason() <= 0:
                    # Outside any usable performance sample: expose the actual
                    # numerical failure instead of only a wrapped callback trace.
                    cp.cuda.runtime.deviceSynchronize()
                    x_host = cp.asnumpy(cp.asarray(out))
                    rhs_host = cp.asnumpy(cp.from_dlpack(b, copy=False))
                    operator_host = matrix.T if transpose else matrix
                    true_residual = float(np.linalg.norm(operator_host @ x_host - rhs_host))
                    rhs_norm = float(np.linalg.norm(rhs_host))
                    reported_residual = float(solver.ksp.getResidualNorm())
                    row = {
                        "file": filename, "method": method, "pc": pc,
                        "transpose": transpose, "n": n, "restart": restart if method == "gmres" else None,
                        "refinement": refinement, "diagonal_shift": shift,
                        "orthogonalization": orthogonalization,
                        "reason": int(solver.ksp.getConvergedReason()),
                        "iterations": int(solver.ksp.getIterationNumber()),
                        "effective_max_inner_iterations": iteration_budget,
                        "true_residual": true_residual if np.isfinite(true_residual) else None,
                        "reported_residual": reported_residual if np.isfinite(reported_residual) else None,
                        "residual_bound": max(atol, rtol * rhs_norm),
                        "finite_solution": bool(np.isfinite(x_host).all()),
                        "note": "Failure-only synchronization and host validation; no speed result or convergence override.",
                    }
                    print("DENSITY_KSP_FAILURE " + json.dumps(row, allow_nan=False), flush=True)
                    raise RuntimeError(f"{method} failed for {filename}: transpose={transpose}, reason={solver.ksp.getConvergedReason()}, iterations={solver.ksp.getIterationNumber()}. Check restart/budget/conditioning; no fallback applied.")

        def callback(ctx, out, b):
            apply_petsc(out, b, False)

        def transpose_callback(ctx, out, b):
            apply_petsc(out, b, True)

        def device_solve(_, b):
            return buffer_callback(callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential")(b)

        def device_transpose_solve(_, b):
            return buffer_callback(transpose_callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential")(b)

        def petsc(p, operator, rhs_basis, diagonal):
            del diagonal
            b = rhs_basis[0] + p[0] * rhs_basis[1] + p[1] * rhs_basis[2]
            return jax.lax.custom_linear_solve(lambda x: operator @ x, b,
                                               solve=device_solve, transpose_solve=device_transpose_solve,
                                               symmetric=(method == "cg"))

        def native(p, operator, rhs_basis, diagonal):
            b = rhs_basis[0] + p[0] * rhs_basis[1] + p[1] * rhs_basis[2]
            preconditioner = (lambda x: x / diagonal) if pc == "jacobi" else None
            if method == "cg":
                return jax.scipy.sparse.linalg.cg(operator, b, M=preconditioner,
                                                  tol=rtol, atol=atol, maxiter=maxiter)[0]
            return jax.scipy.sparse.linalg.gmres(
                operator, b, M=preconditioner, tol=rtol, atol=atol, restart=restart,
                maxiter=cycles, solve_method=gmres_solve_method,
            )[0]

        def make_jvp(solve, tangent_only):
            def evaluate(p, d, operator, rhs_basis, diagonal):
                result = jax.jvp(lambda q: solve(q, operator, rhs_basis, diagonal), (p,), (d,))
                return result[1] if tangent_only else result
            return jax.jit(evaluate)

        output = Path(os.environ.get("JETSCI_DENSITY_OUTPUT", Path(__file__).parent / "output" / "density_jvp"))
        output.mkdir(parents=True, exist_ok=True)
        with (output / f"{Path(filename).stem}_{os.getpid()}.jsonl").open("w", encoding="utf-8") as stream:
            def emit(kind, **data):
                record = {"kind": kind, "file": filename, **data}
                line = json.dumps(record, allow_nan=False, default=str)
                print("DENSITY_" + kind + " " + line, flush=True)
                stream.write(line + "\n"); stream.flush()

            emit("CONFIG", n=n, filename_label=(None if filename == "sparse_matrix_coo_500.csv"
                                               else int(Path(filename).stem.rsplit("_", 1)[1])),
                 original_nnz=original.nnz, original_density_percent=100 * original.nnz / (n * n),
                 nnz=matrix.nnz, density_percent=100 * matrix.nnz / (n * n),
                 shift_option=shift_option, diagonal_shift=shift, spd_gershgorin_lower_bound=lower_bound,
                 spd_certified=bool(symmetry_error <= 1e-12 and lower_bound > 0),
                 symmetry_error=symmetry_error, method=method, pc=pc,
                 norm="unpreconditioned" if method == "cg" else "preconditioned",
                 rtol=rtol, atol=atol, maxiter=maxiter, petsc_setup_s=setup_s,
                 effective_max_inner_iterations=iteration_budget,
                 restart=restart if method == "gmres" else None,
                 jax_gmres_cycles=cycles if method == "gmres" else None,
                 jax_gmres_solve_method=gmres_solve_method if method == "gmres" else None,
                 petsc_gmres_refinement=refinement if method == "gmres" else None,
                 petsc_gmres_orthogonalization=orthogonalization if method == "gmres" else None,
                 jax_version=jax.__version__, petsc_version=PETSc.Sys.getVersionInfo(),
                 jetsci_path=jetsci.__file__, devices=[str(d) for d in jax.devices()],
                 gpu_name=str(cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]),
                 cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), repeats=repeats, warmups=warmups,
                 path="prepared JetSCI device-buffer KSP; RHS-parameter AD; fixed matrix; no pure_callback",
                 note="Auto shift changes conditioning across densities; record iterations and shift when interpreting scaling.")
            failures = []

            def validate(phase, result):
                vectors = result if phase == "solve_plus_jvp" else (result,)
                pairs = ((b_host, expected), (dot_host, expected_dot)) if phase == "solve_plus_jvp" else (
                    ((dot_host, expected_dot),) if phase == "tangent_only_jvp" else ((b_host, expected),))
                checks = []
                for value, (b, reference) in zip(vectors, pairs):
                    value = np.asarray(value)
                    residual = float(np.linalg.norm(matrix @ value - b))
                    bound = max(atol, rtol * float(np.linalg.norm(b)))
                    error = float(np.linalg.norm(value - reference) / np.linalg.norm(reference))
                    ok = bool(np.isfinite([residual, error]).all() and residual <= bound and error <= check_rtol)
                    checks.append({"accepted": ok, "residual": residual if np.isfinite(residual) else None,
                                   "bound": bound, "relative_solution_error": error if np.isfinite(error) else None})
                return checks

            operands = (csr, basis, diag)
            for phase in ("primal", "solve_plus_jvp", "tangent_only_jvp"):
                functions = {name: (jax.jit(fn) if phase == "primal" else make_jvp(fn, phase == "tangent_only_jvp"))
                             for name, fn in (("PETSc", petsc), ("JAX_CSR", native))}
                args = (theta, *operands) if phase == "primal" else (theta, direction, *operands)
                first, samples, checks = {}, {name: [] for name in functions}, {name: [] for name in functions}
                results = {}
                for name, fn in functions.items():
                    emit("PROGRESS", phase=phase, backend=name, stage="first_call")
                    result, first[name] = measure(fn, args)
                    checks[name].append(validate(phase, result))
                    for warmup in range(warmups):
                        emit("PROGRESS", phase=phase, backend=name, stage="warmup", index=warmup + 1, total=warmups)
                        measure(fn, args)
                for repeat in range(repeats):
                    order = list(functions) if repeat % 2 == 0 else list(reversed(functions))
                    for name in order:
                        emit("PROGRESS", phase=phase, backend=name, stage="sample", index=repeat + 1, total=repeats)
                        result, elapsed = measure(functions[name], args)
                        results[name] = result
                        samples[name].append(elapsed)
                        checks[name].append(validate(phase, result))
                valid = all(c["accepted"] for runs in checks.values() for run in runs for c in run)
                petsc_values = results["PETSc"] if phase == "solve_plus_jvp" else (results["PETSc"],)
                jax_values = results["JAX_CSR"] if phase == "solve_plus_jvp" else (results["JAX_CSR"],)
                agreement = [float(np.linalg.norm(np.asarray(a) - np.asarray(b)) /
                                   max(np.linalg.norm(np.asarray(b)), np.finfo(float).tiny))
                             for a, b in zip(petsc_values, jax_values)]
                valid = bool(valid and all(np.isfinite(e) and e <= 2 * check_rtol for e in agreement))
                medians = {name: float(np.median(values)) for name, values in samples.items()}
                emit("TIMING", phase=phase, first_s=first, samples_s=samples, median_s=medians,
                     checks=checks, accepted=valid,
                     petsc_jax_relative_differences=[e if np.isfinite(e) else None for e in agreement],
                     petsc_last_iterations=int(solver.ksp.getIterationNumber()),
                     jax_over_petsc=medians["JAX_CSR"] / medians["PETSc"] if valid else None)
                if not valid:
                    failures.append(phase)
            emit("SUMMARY", failed_phases=failures)
            assert not failures, f"{filename}: inaccurate {failures}; inspect DENSITY_TIMING checks. No invalid speedup reported."
    finally:
        destroy_linear_solver(options.solver_key)
