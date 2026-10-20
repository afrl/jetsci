"""Square-matrix density sweep: PETSc vs JAX CSR, CG/Jacobi and RHS JVP.

Run from JetSCI on Linux/CUDA (NOT the Windows source machine)::

  nohup env XLA_PYTHON_CLIENT_PREALLOCATE=false JETSCI_DENSITY_SHIFT=auto \
    /home/alberto/venvs/mpi-gpu/bin/python -m pytest -s -q \
    tests/test_sparse_matrix_density_jvp_benchmark.py > density_jvp.out 2>&1 &

Discovers matrixFiles/sparse_matrix_coo_sparcityScaling_*.csv, numeric order.
JETSCI_DENSITY_DIR overrides that directory; JETSCI_DENSITY_FILES optionally
selects comma-separated basenames. Each file gets a fresh subprocess. No FEA.
Matrix size is inferred from CSV indices; optional JETSCI_DENSITY_N asserts the
expected size. Select a 1000/1500/etc. dataset with JETSCI_DENSITY_DIR. Density
uses the actual n*n denominator. CSVs must include their final row/column index.

These CSVs contain symmetric indefinite matrices. SHIFT=auto EXPLICITLY adds
(max absolute row sum + 1) I, guaranteeing SPD for symmetric input. Default
SHIFT=0 does not alter the matrix and fails if positive definiteness cannot be
certified by strict diagonal dominance. Numeric positive shifts are supported.
Report actual density, original/shifted nnz, shift and diagonal-dominance bound;
do not interpret filename suffix as measured density or shift as original data.

Both backends: ordinary CG/Jacobi, zero initial guess, Euclidean stopping norm,
same tolerances, float64. No natural-norm calibration or algorithm substitution.
Controls: JETSCI_DENSITY_RTOL=1e-8, ATOL=1e-12, MAXITER=10000, REPEATS=7,
WARMUPS=3, CHECK_RTOL=1e-5 (all with JETSCI_DENSITY_ prefix).
JETSCI_DENSITY_OUTPUT selects JSONL output directory (default tests/output/density_jvp).

AD is w.r.t. RHS parameters with FIXED A: b(p)=b0+p0*b1+p1*b2. No matrix-entry
derivatives or history. PETSc uses the existing prepared JetSCI device-buffer
KSP path with a test-side custom_linear_solve adapter (NOT the standalone public
pure_callback API). Native JAX uses jax.scipy.sparse.linalg.cg with CSR matvecs.
Phases: primal, solve_plus_jvp (returns primal AND tangent), tangent_only_jvp
(returns tangent only; compiler may eliminate the independent primal solve).
Assembly, I/O, setup, compilation, validation and warmups are excluded from
warm wall times. All timed outputs are synchronized and residual-checked.
This is a performance benchmark, not an assertion that either backend wins.
"""

import json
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
        if Path(name).name != name or not re.fullmatch(r"sparse_matrix_coo_sparcityScaling_\d+\.csv", name):
            raise ValueError(f"Expected a density-series CSV basename, received {name!r}.")
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing density matrix {folder / name}.")
    return sorted(files, key=lambda name: int(Path(name).stem.rsplit("_", 1)[1]))


@pytest.mark.parametrize("filename", matrix_files())
def test_density_cg_jacobi_and_jvp(filename):
    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("One CUDA device/MPI rank only; launch without mpiexec.")
    if os.environ.get("JETSCI_DENSITY_WORKER") != "1":
        if os.environ.get("PETSC_OPTIONS", "").strip():
            raise ValueError("Unset PETSC_OPTIONS; this benchmark requires controlled, uninstrumented CG/Jacobi.")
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


def load_density_matrix(filename):
    """Shared, untimed CSV validation/explicit SPD shift for both benchmarks."""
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
    if symmetry_error > 1e-12:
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
    if lower_bound <= 0:
        raise ValueError(f"{filename}: strict diagonal dominance cannot certify SPD (bound={lower_bound}). Explicitly set JETSCI_DENSITY_SHIFT=auto for these indefinite CSVs; no shift was silently applied.")
    return original, matrix, shift_option, shift, symmetry_error, lower_bound


def run_matrix(filename):
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("Requires CUDA JAX and CUDA-enabled PETSc; no CPU fallback.")
    rtol = float(os.environ.get("JETSCI_DENSITY_RTOL", "1e-8"))
    atol = float(os.environ.get("JETSCI_DENSITY_ATOL", "1e-12"))
    check_rtol = float(os.environ.get("JETSCI_DENSITY_CHECK_RTOL", "1e-5"))
    maxiter = int(os.environ.get("JETSCI_DENSITY_MAXITER", "10000"))
    repeats = int(os.environ.get("JETSCI_DENSITY_REPEATS", "7"))
    warmups = int(os.environ.get("JETSCI_DENSITY_WARMUPS", "3"))
    if not (np.isfinite([rtol, atol, check_rtol]).all() and rtol > 0 and atol >= 0 and check_rtol > 0
            and min(maxiter, repeats, warmups) >= 1):
        raise ValueError("Require finite RTOL>0, ATOL>=0, CHECK_RTOL>0 and MAXITER/REPEATS/WARMUPS>=1.")
    original, matrix, shift_option, shift, symmetry_error, lower_bound = load_density_matrix(filename)
    n = matrix.shape[0]
    diagonal = matrix.diagonal()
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
        linear_solver_type=jetsci.LinearSolverType.PETSC_CG,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        linear_relative_tol=rtol, linear_absolute_tol=atol, linear_max_iter=maxiter)
    start = perf_counter()
    solver, options = build_linear_solver_with_reuse(options, jetsci.COOData(
        shape=jnp.asarray(matrix.shape), rows=jnp.asarray(host_coo.row),
        cols=jnp.asarray(host_coo.col), vals=jnp.asarray(host_coo.data)))
    try:
        solver.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        solver.ksp.setInitialGuessNonzero(False)
        solver.ksp.setUp()
        cp.cuda.runtime.deviceSynchronize()
        setup_s = perf_counter() - start
        if solver.ksp.getType() != "cg" or solver.ksp.getPC().getType() != "jacobi" or "cusparse" not in solver.operator_matrix.getType():
            raise RuntimeError("Expected CG/Jacobi with a CUDA cuSPARSE matrix; inspect JetSCI/PETSc configuration. No CPU fallback.")
        lock = RLock()

        def callback(ctx, out, b):
            with lock:
                solver.solve_from_device_buffers(out=out, rhs=b, transpose=False)
                if solver.ksp.getConvergedReason() <= 0:
                    raise RuntimeError(f"CG failed for {filename}: reason={solver.ksp.getConvergedReason()}, iterations={solver.ksp.getIterationNumber()}.")

        def device_solve(_, b):
            return buffer_callback(callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential")(b)

        def petsc(p, operator, rhs_basis, diagonal):
            del diagonal
            b = rhs_basis[0] + p[0] * rhs_basis[1] + p[1] * rhs_basis[2]
            return jax.lax.custom_linear_solve(lambda x: operator @ x, b,
                                               solve=device_solve, symmetric=True)

        def native(p, operator, rhs_basis, diagonal):
            b = rhs_basis[0] + p[0] * rhs_basis[1] + p[1] * rhs_basis[2]
            return jax.scipy.sparse.linalg.cg(operator, b, M=lambda x: x / diagonal,
                                              tol=rtol, atol=atol, maxiter=maxiter)[0]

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

            emit("CONFIG", n=n, filename_label=int(Path(filename).stem.rsplit("_", 1)[1]),
                 original_nnz=original.nnz, original_density_percent=100 * original.nnz / (n * n),
                 nnz=matrix.nnz, density_percent=100 * matrix.nnz / (n * n),
                 shift_option=shift_option, diagonal_shift=shift, spd_gershgorin_lower_bound=lower_bound,
                 symmetry_error=symmetry_error, method="cg", pc="jacobi", norm="unpreconditioned",
                 rtol=rtol, atol=atol, maxiter=maxiter, petsc_setup_s=setup_s,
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
                    result, first[name] = measure(fn, args)
                    checks[name].append(validate(phase, result))
                    for _ in range(warmups):
                        measure(fn, args)
                for repeat in range(repeats):
                    order = list(functions) if repeat % 2 == 0 else list(reversed(functions))
                    for name in order:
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
