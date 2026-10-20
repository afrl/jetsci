"""Focused GPU diagnostics; production JetSCI and the full AD sweep unchanged.

Run from JetSCI on Linux/CUDA::

  nohup env XLA_PYTHON_CLIENT_PREALLOCATE=false JETSCI_DENSITY_SHIFT=auto \
    /home/alberto/venvs/mpi-gpu/bin/python -m pytest -s -q \
    tests/test_sparse_matrix_density_diagnostics.py > density_diagnostics.out 2>&1 &

Shares CSV parsing/explicit SPD shift with test_sparse_matrix_density_jvp_benchmark.
Dataset: JETSCI_DENSITY_DIR, optional expected JETSCI_DENSITY_N; inferred size is
otherwise used. Default labels 5,50,100; override JETSCI_DENSITY_DIAG_LABELS or
JETSCI_DENSITY_FILES (explicit files take precedence). Full sweep stays available
in the original test. Shared RTOL/ATOL/MAXITER/REPEATS/WARMUPS/CHECK_RTOL options.

Fresh workers per matrix: clean wall timing; PETSc event timing; short CUPTI
traces. DIAG_EVENTS=0 or DIAG_TRACE=0 disables either diagnostic worker (prefix
JETSCI_DENSITY_). Each trace contains ONE warmed solve, never compilation/setup.
Output: JETSCI_DENSITY_DIAG_OUTPUT, default tests/output/density_diagnostics.
DIAG_CALLBACK=1 (default) adds a fresh unlogged callback-profiling worker. It
compares outer timing of the REAL JetSCI method with a TEST-SIDE MIRROR of the
current method, timestamped at conversion/create/solve/destroy boundaries. The
mirror includes result-info updates and lock acquisition, but is NOT production
timing: instrumentation can perturb scheduling and timings. No monkeypatching.
No device synchronization is injected inside either measured callback.

Clean workers also report CONTROL rows for a real device-copy callback, raw
persistent CuPy device copy, JAX identity dispatch (which can alias its input),
and synchronization only. Controls copy/return RHS, never solve Ax=b; validate
bitwise against RHS rather than using solver residual checks. The copy callback
is not a zero-work callback and its wall time is not pure scheduling overhead.
Trace workers capture the copy callback and raw copy separately after solves.
CALLBACK_PROFILE and CONTROL rows are diagnostics, not extra solver backends.

DIAG_REDUCTIONS=standard,single; DIAG_NORMS=euclidean (optional euclidean,natural).
Natural norm is a separate experiment, NOT an equivalent stopping criterion.
DIAG_NATURAL_FACTOR=1 scales PETSc rtol/atol ONLY for natural-norm arms, explicitly
reported; every solve still must pass the ORIGINAL Euclidean residual target.
No hidden calibration/retry. All speed ratios are null for inaccurate results.
DIAG_RHS=primal by default; primal,tangent also diagnoses the linear equation
for the RHS-parameter JVP. These are isolated solves, NOT full AD invocations.
Use the original sweep for actual solve-plus-JVP/tangent-only JVP timings.

Compared paths: persistent raw PETSc Vec views, existing JetSCI buffer_callback
path, native JAX CSR CG. All start at zero. A separately compiled counted CG
diagnostic follows JAX's real-vector CG/Jacobi recurrence and Euclidean test;
its count is NOT claimed to be an observable count from native JAX CG, which
does not expose one. Its solution is checked against native CG and the exact
manufactured solution. Its timing is NEVER used as a native JAX headline time.
No FEA imports, private JAX imports, CPU fallback, dense matrices or MPI claims.

DIAG_REBIND=1 opts into an additional JetSci_rebound_callback backend (default 0).
Requires src/jetsci/petsc_snes/cuda_vec_rebinding.py and updated solver.py. Uses
cached ctypes VecCUDAPlaceArray/ResetArray and persistent CUDA vectors. TWO
explicit device synchronizations per call enforce conservative lease lifetime;
their cost is INCLUDED. No constructor workaround or silent fallback. Clean
workers also exercise changing RHS buffers, transpose, Python-exception cleanup
and vector resize after headline timing. Production default remains DLPack.
"""

from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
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

import jetsci
from jetsci.lifecycle import build_linear_solver_with_reuse, destroy_linear_solver
from jetsci.jax_linear import LinearSolverResultInfo
from test_sparse_matrix_density_jvp_benchmark import matrix_files, load_density_matrix

jax.config.update("jax_enable_x64", True)


def choices(key, default, allowed):
    values = [s.strip() for s in os.environ.get("JETSCI_DENSITY_" + key, default).split(",")]
    if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
        raise ValueError(f"JETSCI_DENSITY_{key}: expected distinct comma-separated values from {allowed}, received {values}.")
    return values


def selected_files():
    files = matrix_files()
    if "JETSCI_DENSITY_FILES" in os.environ:
        return files
    labels = choices("DIAG_LABELS", "5,50,100", [str(i) for i in range(1, 101)])
    selected = [f for f in files if Path(f).stem.rsplit("_", 1)[1] in labels]
    found = {Path(f).stem.rsplit("_", 1)[1] for f in selected}
    if found != set(labels):
        raise FileNotFoundError(f"Missing diagnostic labels {set(labels) - found}; set JETSCI_DENSITY_DIR/DIAG_LABELS or explicit FILES.")
    return selected


@pytest.mark.parametrize("filename", selected_files())
def test_sparse_density_diagnostics(filename):
    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("Diagnostic requires one MPI rank/device; do not use mpiexec.")
    mode = os.environ.get("JETSCI_DENSITY_DIAG_WORKER")
    if mode:
        run_diagnostics(filename, mode)
        return
    if os.environ.get("PETSC_OPTIONS", "").strip():
        raise ValueError("Unset PETSC_OPTIONS: clean/trace/event workers configure controlled PETSc options independently.")
    modes = ["clean"]
    for key, worker in (("DIAG_CALLBACK", "callback"), ("DIAG_EVENTS", "events"), ("DIAG_TRACE", "trace")):
        flag = os.environ.get("JETSCI_DENSITY_" + key, "1")
        if flag not in ("0", "1"):
            raise ValueError(f"JETSCI_DENSITY_{key} must be 0 or 1.")
        if flag == "1":
            modes.append(worker)
    failures = []
    for mode in modes:
        env = os.environ.copy()
        env.update(JETSCI_DENSITY_DIAG_WORKER=mode, JETSCI_DENSITY_FILES=filename,
                   PETSC_OPTIONS="-log_view_gpu_time" if mode == "events" else "")
        result = subprocess.run([sys.executable, "-m", "pytest", "-s", "-q", str(Path(__file__).resolve())],
                                env=env, cwd=Path(__file__).resolve().parents[1], check=False)
        if result.returncode:
            failures.append({"mode": mode, "exit": result.returncode})
    assert not failures, f"{filename}: diagnostic workers failed {failures}; all completed output retained. No fallback."


def timed(function):
    cp.cuda.runtime.deviceSynchronize()
    start = perf_counter()
    result = jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
                                    function())
    cp.cuda.runtime.deviceSynchronize()
    return result, perf_counter() - start


@contextmanager
def stage_scope(stage):
    if stage is not None:
        stage.push()
    try:
        yield
    finally:
        if stage is not None:
            stage.pop()


def counted_cg(operator, b, diagonal, rtol, atol, maxiter):
    """Independent real-vector counted PCG diagnostic, not the timed native API.

    Reference recurrence/stopping rule: JAX 0.10.1 _cg_solve, publicly available
    at https://github.com/jax-ml/jax/blob/jax-v0.10.1/jax/_src/scipy/sparse/linalg.py
    No residual history or private imports; no differentiation through this arm.
    """
    def dot(a, b):
        return jnp.vdot(a, b, precision=jax.lax.Precision.HIGHEST).real

    x = jnp.zeros_like(b)
    residual = b - operator @ x
    z = residual / diagonal
    threshold = jnp.maximum(atol ** 2, rtol ** 2 * dot(b, b))

    def condition(state):
        _, r, _, _, k = state
        return (dot(r, r) > threshold) & (k < maxiter)

    def step(state):
        x, r, rz, p, k = state
        ap = operator @ p
        alpha = rz / dot(p, ap)
        new_r = r - alpha * ap
        new_z = new_r / diagonal
        new_rz = dot(new_r, new_z)
        return x + alpha * p, new_r, new_rz, new_z + (new_rz / rz) * p, k + 1

    result = jax.lax.while_loop(condition, step, (x, residual, dot(residual, z), z, jnp.int32(0)))
    return result[0], result[4]


def run_diagnostics(filename, mode):
    if mode not in ("clean", "callback", "events", "trace"):
        raise ValueError(f"Expected clean/callback/events/trace worker, received {mode!r}.")
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("Requires CUDA JAX/PETSc, no CPU fallback.")
    rebind_flag = os.environ.get("JETSCI_DENSITY_DIAG_REBIND", "0")
    if rebind_flag not in ("0", "1"):
        raise ValueError("JETSCI_DENSITY_DIAG_REBIND must be 0 or 1; no fallback between paths.")
    reductions = choices("DIAG_REDUCTIONS", "standard,single", ("standard", "single"))
    norms = choices("DIAG_NORMS", "euclidean", ("euclidean", "natural"))
    rhs_labels = choices("DIAG_RHS", "primal", ("primal", "tangent"))
    rtol, atol = float(os.environ.get("JETSCI_DENSITY_RTOL", "1e-8")), float(os.environ.get("JETSCI_DENSITY_ATOL", "1e-12"))
    check_tol = float(os.environ.get("JETSCI_DENSITY_CHECK_RTOL", "1e-5"))
    natural_factor = float(os.environ.get("JETSCI_DENSITY_DIAG_NATURAL_FACTOR", "1"))
    repeats = int(os.environ.get("JETSCI_DENSITY_REPEATS", "7"))
    warmups = int(os.environ.get("JETSCI_DENSITY_WARMUPS", "3"))
    maxiter = int(os.environ.get("JETSCI_DENSITY_MAXITER", "10000"))
    if not (np.isfinite([rtol, atol, check_tol, natural_factor]).all() and rtol > 0 and atol >= 0
            and check_tol > 0 and natural_factor > 0 and min(repeats, warmups, maxiter) >= 1):
        raise ValueError("Require finite RTOL/CHECK_RTOL/NATURAL_FACTOR>0, ATOL>=0 and positive integer REPEATS/WARMUPS/MAXITER.")
    original, matrix, shift_option, shift, symmetry, spd_bound = load_density_matrix(filename)
    n = matrix.shape[0]
    csr = jsparse.CSR((jnp.asarray(matrix.data), jnp.asarray(matrix.indices, dtype=jnp.int32),
                      jnp.asarray(matrix.indptr, dtype=jnp.int32)), shape=matrix.shape)
    diag = jnp.asarray(matrix.diagonal())
    exact = np.random.default_rng(731).normal(size=(3, n))
    references = {"primal": exact[0] + .2 * exact[1] - .15 * exact[2],
                  "tangent": .3 * exact[1] - .4 * exact[2]}
    host_rhs = {label: matrix @ references[label] for label in rhs_labels}
    device_rhs = {label: jnp.asarray(value) for label, value in host_rhs.items()}
    output = Path(os.environ.get("JETSCI_DENSITY_DIAG_OUTPUT", Path(__file__).parent / "output" / "density_diagnostics"))
    output.mkdir(parents=True, exist_ok=True)
    stamp = f"{Path(filename).stem}_n{n}_{mode}_{os.getpid()}"
    failures = []
    with (output / f"{stamp}.jsonl").open("w", encoding="utf-8") as stream:
        def emit(kind, **data):
            line = json.dumps({"kind": kind, "file": filename, "mode": mode, "n": n, **data}, allow_nan=False, default=str)
            print("DENSITY_DIAG_" + kind + " " + line, flush=True)
            stream.write(line + "\n")
            stream.flush()

        emit("CONFIG", diagnostic_revision=3, rebind_enabled=rebind_flag == "1", nnz=matrix.nnz, original_nnz=original.nnz,
             density_percent=100 * matrix.nnz / n ** 2, original_density_percent=100 * original.nnz / n ** 2,
             shift=shift, shift_option=shift_option, symmetry_error=symmetry, spd_lower_bound=spd_bound,
             rtol=rtol, atol=atol, reductions=reductions, norms=norms, natural_factor=natural_factor,
             rhs=rhs_labels, repeats=repeats, warmups=warmups, maxiter=maxiter,
             jax_version=jax.__version__, petsc_version=PETSc.Sys.getVersionInfo(), jetsci_path=jetsci.__file__,
             gpu=str(cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]),
             cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
             note="Only clean TIMING rows are headline timings. JVP RHS is an isolated linear solve, not full AD.")

        def check(result, label):
            value = cp.asnumpy(result) if isinstance(result, cp.ndarray) else np.asarray(result)
            residual = float(np.linalg.norm(matrix @ value - host_rhs[label]))
            bound = max(atol, rtol * float(np.linalg.norm(host_rhs[label])))
            error = float(np.linalg.norm(value - references[label]) / np.linalg.norm(references[label]))
            return {"accepted": bool(np.isfinite([residual, error]).all() and residual <= bound and error <= check_tol),
                    "residual": residual if np.isfinite(residual) else None, "bound": bound,
                    "relative_error": error if np.isfinite(error) else None}

        native = jax.jit(lambda a, b, d: jax.scipy.sparse.linalg.cg(a, b, M=lambda v: v / d,
                            tol=rtol, atol=atol, maxiter=maxiter)[0])
        counted = jax.jit(counted_cg)
        event_names = ("KSPSolve", "MatMult", "PCApply", "VecNorm", "VecDot", "VecTDot", "VecMDot",
                       "VecAXPY", "VecAYPX", "VecAXPBY", "VecPointwiseMult", "VecCopy", "VecSet")
        if mode == "events":
            PETSc.Log.begin()
        events = {name: PETSc.Log.Event(name) for name in event_names} if mode == "events" else {}
        for reduction in reductions:
            for norm in norms:
                diagnose_variant(matrix, csr, diag, device_rhs, native, reduction, norm, natural_factor,
                                 rtol, atol, maxiter, repeats, warmups, mode, output, stamp, check, emit, failures, events)
        # Run counting AFTER all headline cases, so it cannot precompile the
        # native first call or alter native headline executables/timings.
        if mode == "clean":
            for label, b in device_rhs.items():
                result, first = timed(lambda: counted(csr, b, diag, rtol, atol, maxiter))
                result, warm = timed(lambda: counted(csr, b, diag, rtol, atol, maxiter))
                x, count = result
                quality = check(x, label)
                native_x, _ = timed(lambda: native(csr, b, diag))
                difference = float(jnp.linalg.norm(native_x - x) / jnp.linalg.norm(native_x))
                accepted = quality["accepted"] and np.isfinite(difference) and difference <= 2 * check_tol
                emit("JAX_COUNT_DIAGNOSTIC", rhs=label, iterations=int(count), checks=quality,
                     native_relative_difference=difference if np.isfinite(difference) else None,
                     first_s=first, warm_s=warm, accepted=bool(accepted),
                     note="Independent counted recurrence; count is diagnostic, timing not native CG performance.")
                if not accepted:
                    failures.append({"rhs": label, "backend": "counted_jax"})
        if mode in ("clean", "trace"):
            for label, b in device_rhs.items():
                callback_controls(b, label, repeats, warmups, mode, output, stamp, emit, failures)
        if mode == "events":
            log_path = output / f"petsc_{stamp}.txt"
            viewer = PETSc.Viewer().createASCII(str(log_path), comm=PETSc.COMM_SELF)
            try:
                PETSc.Log.view(viewer)
            finally:
                viewer.destroy()
            emit("FILES", petsc_log=str(log_path))
        emit("SUMMARY", failures=failures)
    assert not failures, f"Diagnostic failures for {filename}: {failures}; output retained in {output}."


def diagnose_variant(matrix, csr, diag, rhs, native, reduction, norm, natural_factor,
                     rtol, atol, maxiter, repeats, warmups, mode, output, stamp, check, emit, failures, events):
    variant = f"{reduction}_{norm}"
    options = jetsci.LinearSolverOptions(
        linear_solver_type=jetsci.LinearSolverType.PETSC_CG,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        linear_relative_tol=rtol, linear_absolute_tol=atol, linear_max_iter=maxiter)
    coo = matrix.tocoo()
    start = perf_counter()
    solver, options = build_linear_solver_with_reuse(options, jetsci.COOData(
        shape=jnp.asarray(matrix.shape), rows=jnp.asarray(coo.row), cols=jnp.asarray(coo.col), vals=jnp.asarray(coo.data)))
    try:
        # Builder already set up ordinary CG: replace KSP to configure reduction
        # BEFORE FIRST SETUP (single reduction requires two extra work vectors).
        previous = solver.ksp
        ksp = PETSc.KSP().create(comm=previous.comm)
        solver.ksp = ksp
        previous.destroy()
        ksp.setOperators(solver.operator_matrix, solver.operator_matrix)
        ksp.setType("cg")
        ksp.getPC().setType("jacobi")
        prefix = "densitydiag_"
        ksp.setOptionsPrefix(prefix)
        db = PETSc.Options()
        db[prefix + "ksp_cg_single_reduction"] = "true" if reduction == "single" else "false"
        try:
            ksp.setFromOptions()
        finally:
            del db[prefix + "ksp_cg_single_reduction"]
        factor = natural_factor if norm == "natural" else 1.0
        ksp.setTolerances(rtol=rtol * factor, atol=atol * factor, max_it=maxiter)
        ksp.setNormType(PETSc.KSP.NormType.NATURAL if norm == "natural" else PETSc.KSP.NormType.UNPRECONDITIONED)
        ksp.setInitialGuessNonzero(False)
        ksp.setUp()
        cp.cuda.runtime.deviceSynchronize()
        if ksp.getType() != "cg" or ksp.getPC().getType() != "jacobi" or "cusparse" not in solver.operator_matrix.getType():
            raise RuntimeError("Expected CUDA cuSPARSE CG/Jacobi; no CPU or alternative solver fallback permitted.")
        emit("SETUP", variant=variant, setup_s=perf_counter() - start,
             matrix_type=solver.operator_matrix.getType(), petsc_rtol=rtol * factor, petsc_atol=atol * factor,
             note="Fresh KSP configured before first setup; true-residual target unchanged.")
        view_path = output / f"ksp_{stamp}_{variant}.txt"
        viewer = PETSc.Viewer().createASCII(str(view_path), comm=PETSc.COMM_SELF)
        try:
            ksp.view(viewer)
        finally:
            viewer.destroy()
        emit("FILES", variant=variant, ksp_view=str(view_path))
        lock = RLock()
        use_rebinding = os.environ.get("JETSCI_DENSITY_DIAG_REBIND", "0") == "1"
        if use_rebinding:
            rebind_start = perf_counter()
            solver.prepare_cuda_rebinding(matrix.shape[0])
            cp.cuda.runtime.deviceSynchronize()
            emit("REBIND_SETUP", variant=variant, setup_s=perf_counter() - rebind_start,
                 note="Persistent CUDA vectors; ctypes symbols cached. Includes initial GPU allocation; excluded from warm timings. Each rebound call includes two boundary deviceSynchronize operations.")

        def callback(ctx, out, b):
            with lock:
                solver.solve_from_device_buffers(out=out, rhs=b, transpose=False)
                if ksp.getConvergedReason() <= 0:
                    raise RuntimeError(f"{variant}: callback solve failed with PETSc reason {ksp.getConvergedReason()}.")

        def rebound_callback(ctx, out, b):
            with lock:
                solver.solve_from_device_buffers_rebound(out=out, rhs=b, transpose=False)
                if ksp.getConvergedReason() <= 0:
                    raise RuntimeError(f"{variant}: rebound callback failed with PETSc reason {ksp.getConvergedReason()}.")

        for label, b in rhs.items():
            # These arrays/Vec views survive EVERY raw solve, unlike the
            # callback path, which creates/destroys only metadata wrappers.
            b_cp = cp.from_dlpack(b, copy=False)
            x_cp = cp.empty_like(b_cp)
            b_vec = PETSc.Vec().createWithDLPack(b_cp, size=b_cp.size)
            x_vec = PETSc.Vec().createWithDLPack(x_cp, size=x_cp.size)
            try:
                if "cuda" not in b_vec.getType() or "cuda" not in x_vec.getType():
                    raise RuntimeError("Raw benchmark requires CUDA Vec views, not CPU staging.")

                def raw():
                    ksp.setInitialGuessNonzero(False)
                    ksp.solve(b_vec, x_vec)
                    return x_cp

                cb = jax.jit(buffer_callback(callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential"))
                functions = {"PETSc_raw": raw, "JetSci_callback": lambda: cb(b), "JAX_CSR": lambda: native(csr, b, diag)}
                if use_rebinding:
                    rebound_cb = jax.jit(buffer_callback(rebound_callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential"))
                    functions["JetSci_rebound_callback"] = lambda: rebound_cb(b)
                first = {}
                for name, fn in functions.items():
                    result, first[name] = timed(fn)
                    for _ in range(warmups):
                        result, _ = timed(fn)
                    quality = check(result, label)
                    if not quality["accepted"]:
                        failures.append({"variant": variant, "rhs": label, "backend": name, "phase": "warmup", **quality})
                if mode == "callback":
                    profile_callback_stages(solver, b, label, variant, lock, repeats, warmups, check, emit, failures)
                    continue
                if mode == "trace":
                    for name, fn in functions.items():
                        trace_dir = output / f"trace_{stamp}_{variant}_{label}_{name}"
                        with jax.profiler.trace(str(trace_dir), create_perfetto_trace=True):
                            title = f"density/{variant}/{label}/{name}"
                            cp.cuda.nvtx.RangePush(title)
                            try:
                                with jax.profiler.TraceAnnotation(title):
                                    result, elapsed = timed(fn)
                            finally:
                                cp.cuda.nvtx.RangePop()
                        quality = check(result, label)
                        reason = int(ksp.getConvergedReason()) if name != "JAX_CSR" else None
                        if not quality["accepted"] or (reason is not None and reason <= 0):
                            failures.append({"variant": variant, "rhs": label, "backend": name, "phase": "trace"})
                        emit("TRACE", variant=variant, rhs=label, backend=name, path=str(trace_dir),
                             elapsed_s=elapsed, checks=quality, reason=reason)
                    continue
                names = list(functions)
                stages = {name: PETSc.Log.Stage(f"{stamp}_{variant}_{label}_{name}")
                          for name in names if name != "JAX_CSR"} if mode == "events" else {}
                samples = {name: [] for name in names}
                checks = {name: [] for name in names}
                for repeat in range(repeats):
                    order = names[repeat % len(names):] + names[:repeat % len(names)]
                    for name in order:
                        with stage_scope(stages.get(name)):
                            result, elapsed = timed(functions[name])
                        quality = check(result, label)
                        if name != "JAX_CSR":
                            quality.update(iterations=int(ksp.getIterationNumber()), reason=int(ksp.getConvergedReason()))
                            quality["accepted"] = quality["accepted"] and quality["reason"] > 0
                        samples[name].append(elapsed)
                        checks[name].append(quality)
                valid = all(row["accepted"] for rows in checks.values() for row in rows)
                medians = {name: float(np.median(values)) for name, values in samples.items()}
                emit("TIMING", variant=variant, rhs=label, first_s=first, samples_s=samples, median_s=medians,
                     checks=checks, accepted=valid,
                     callback_minus_raw_s=medians["JetSci_callback"] - medians["PETSc_raw"],
                     jax_over_petsc=medians["JAX_CSR"] / medians["JetSci_callback"] if valid and mode == "clean" else None,
                     jax_over_rebound=(medians["JAX_CSR"] / medians["JetSci_rebound_callback"]
                                       if use_rebinding and valid and mode == "clean" else None),
                     note="Callback-minus-raw is observed path latency difference, not a precise decomposition into copies/wrappers.")
                if not valid:
                    failures.append({"variant": variant, "rhs": label, "phase": "timing"})
                for name, stage in stages.items():
                    for event_name, event in events.items():
                        raw_info = event.getPerfInfo(stage.id)
                        info = {key: float(v) if np.isfinite(v) else None for key, v in raw_info.items()
                                if isinstance(v, (int, float, np.number))}
                        if info.get("count", 0):
                            emit("EVENT", variant=variant, rhs=label, backend=name,
                                 event=event_name, totals=info, solves=repeats)
                    if not events["KSPSolve"].getPerfInfo(stage.id).get("count", 0):
                        failures.append({"variant": variant, "rhs": label, "missing_event": "KSPSolve"})
                if use_rebinding and mode == "clean":
                    exercise_cuda_rebinding(solver, b, matrix, label, variant,
                                            rtol, atol, check, emit, failures)
            finally:
                x_vec.destroy()
                b_vec.destroy()
    finally:
        destroy_linear_solver(options.solver_key)


def callback_controls(b, label, repeats, warmups, mode, output, stamp, emit, failures):
    """Correctness-checked path-latency controls; none is a linear solver."""
    source = cp.from_dlpack(b, copy=False)
    destination = cp.empty_like(source)

    def copy_callback(ctx, out, rhs):
        # Same conversion primitives as the real solver callback, but a real
        # device copy in place of Vec creation/KSP. Always write the output.
        cp.copyto(cp.asarray(out), cp.from_dlpack(rhs, copy=False))

    copied = jax.jit(buffer_callback(copy_callback, jax.ShapeDtypeStruct(b.shape, b.dtype), vmap_method="sequential"))
    identity = jax.jit(lambda x: x)

    def raw_copy():
        cp.copyto(destination, source)
        return destination

    functions = {"device_copy_callback": lambda: copied(b), "raw_cupy_device_copy": raw_copy,
                 "jax_identity_dispatch": lambda: identity(b), "synchronize_only": lambda: None}
    expected = np.asarray(b)

    def checked(result, name):
        if name == "synchronize_only":
            return result is None
        values = cp.asnumpy(result) if isinstance(result, cp.ndarray) else np.asarray(result)
        return bool(np.array_equal(values, expected))

    first, samples, checks = {}, {name: [] for name in functions}, {name: [] for name in functions}
    for name, fn in functions.items():
        result, first[name] = timed(fn)
        checks[name].append(checked(result, name))
        for _ in range(warmups):
            result, _ = timed(fn)
            checks[name].append(checked(result, name))
    if mode == "trace":
        for name in ("device_copy_callback", "raw_cupy_device_copy"):
            path = output / f"trace_{stamp}_control_{label}_{name}"
            title = f"density/control/{label}/{name}"
            with jax.profiler.trace(str(path), create_perfetto_trace=True):
                cp.cuda.nvtx.RangePush(title)
                try:
                    with jax.profiler.TraceAnnotation(title):
                        result, elapsed = timed(functions[name])
                finally:
                    cp.cuda.nvtx.RangePop()
            accepted = checked(result, name) and all(checks[name])
            emit("CONTROL_TRACE", rhs=label, control=name, path=str(path), elapsed_s=elapsed, accepted=accepted)
            if not accepted:
                failures.append({"rhs": label, "control": name, "phase": "trace"})
        return
    names = list(functions)
    for repeat in range(repeats):
        for name in names[repeat % len(names):] + names[:repeat % len(names)]:
            result, elapsed = timed(functions[name])
            samples[name].append(elapsed)
            checks[name].append(checked(result, name))
    accepted = all(value for rows in checks.values() for value in rows)
    emit("CONTROL", rhs=label, first_s=first, samples_s=samples,
         median_s={name: float(np.median(times)) for name, times in samples.items()},
         bytes_per_copy=int(b.size * b.dtype.itemsize), checks=checks, accepted=accepted,
         note="Synchronized path latency. Callback performs a real D2D copy plus views; JAX identity may alias. These are not pure scheduling measurements or subtractable solver components.")
    if not accepted:
        failures.append({"rhs": label, "phase": "copy_controls"})


def summarize_callback_samples(samples):
    """Per-stage host summaries; do not subtract medians as exact components."""
    if not samples:
        raise ValueError("No callback samples recorded; verify the callback actually executed.")
    fields = sorted(samples[0])
    if any(sorted(row) != fields for row in samples):
        raise ValueError("Inconsistent callback stage fields; cannot compare incomplete samples.")
    return {key: {"median_s": float(np.median([row[key] for row in samples])),
                  "min_s": float(min(row[key] for row in samples)),
                  "max_s": float(max(row[key] for row in samples))}
            for key in fields}


def exercise_cuda_rebinding(solver, b, matrix, label, variant, rtol, atol, check, emit, failures):
    """Untimed changing-buffer, transpose, cleanup and resize regression probes."""
    baseline = cp.from_dlpack(b, copy=False)
    base_host = cp.asnumpy(baseline)
    inputs = [cp.empty_like(baseline), cp.empty_like(baseline)]
    outputs = [cp.empty_like(baseline), cp.empty_like(baseline)]
    rows = []
    for transpose in (False, True):
        for index, scale in enumerate((1.0, -0.5, 2.0, 0.0)):
            rhs_cp, out_cp = inputs[index % 2], outputs[index % 2]
            cp.multiply(baseline, scale, out=rhs_cp)
            out_cp.fill(cp.nan)
            solver.solve_from_device_buffers_rebound(out=out_cp, rhs=rhs_cp, transpose=transpose)
            value = cp.asnumpy(out_cp)
            target = scale * base_host
            operator = matrix.T if transpose else matrix
            residual = float(np.linalg.norm(operator @ value - target))
            bound = max(atol, rtol * float(np.linalg.norm(target)))
            detached = (solver._cuda_rebinder._owners is None and not solver._cuda_rebinder._rhs_placed
                        and not solver._cuda_rebinder._out_placed)
            unmodified_rhs = bool(np.array_equal(cp.asnumpy(rhs_cp), target))
            accepted = bool(np.isfinite(value).all() and residual <= bound and detached and unmodified_rhs
                            and solver.ksp.getConvergedReason() > 0)
            rows.append({"transpose": transpose, "scale": scale, "accepted": accepted,
                         "residual": residual if np.isfinite(residual) else None, "bound": bound,
                         "detached": detached, "rhs_unmodified": unmodified_rhs})
    # A Python exception (not a native PETSc error/MPI abort) must restore BOTH
    # placements and leave this same solver usable on a subsequent call.
    class ProbeError(RuntimeError):
        pass

    try:
        with solver._cuda_rebinder.bind(inputs[0], outputs[0]):
            raise ProbeError("intentional lease cleanup probe")
    except ProbeError:
        pass
    solver.solve_from_device_buffers_rebound(out=outputs[0], rhs=baseline)
    recovered = check(outputs[0], label)["accepted"]
    n = b.size
    solver.prepare_cuda_rebinding(n + 1)
    solver.prepare_cuda_rebinding(n)
    solver.solve_from_device_buffers_rebound(out=outputs[0], rhs=baseline)
    resized = check(outputs[0], label)["accepted"]
    accepted = all(row["accepted"] for row in rows) and recovered and resized
    emit("REBIND_PROBES", variant=variant, rhs=label, accepted=accepted, checks=rows,
         exception_recovered=recovered, resize_recovered=resized,
         note="Untimed. Alternating input/output GPU allocations with changing RHS values, zero RHS, transpose and cleanup/resize probes.")
    if not accepted:
        failures.append({"variant": variant, "rhs": label, "phase": "rebinding_regression_probes"})


def profile_callback_stages(solver, b, label, variant, lock, repeats, warmups, check, emit, failures):
    """Instrumented real-method envelope and test-side mirror; no PETSc logging.

    The mirror follows PETScLinearSolver.solve_from_device_buffers(x0=None,
    transpose=False), including last_info. It deliberately exposes separate
    timing rather than monkeypatching the production implementation. Host API
    durations can include implicit waits but are NOT individual GPU timings.
    Caller-owned buffers/views never escape the lifetime of a callback call.
    """
    records = {"real_method_envelope": [], "instrumented_mirror": []}
    ksp = solver.ksp
    method_source = inspect.getsource(type(solver).solve_from_device_buffers)
    emit("CALLBACK_PROFILE_SOURCE", variant=variant, rhs=label,
         method=f"{type(solver).__module__}.{type(solver).__qualname__}.solve_from_device_buffers",
         source=method_source, sha256=hashlib.sha256(method_source.encode("utf-8")).hexdigest(),
         note="Compare live production method against the test-side mirror before attributing differences.")

    def real_callback(ctx, out, rhs):
        entered = perf_counter()
        with lock:
            acquired = perf_counter()
            solver.solve_from_device_buffers(out=out, rhs=rhs, transpose=False)
            method_done = perf_counter()
            reason = int(ksp.getConvergedReason())
            checked = perf_counter()
            if reason <= 0:
                raise RuntimeError(f"{variant}: profiled real method failed with reason {reason}.")
        exited = perf_counter()
        records["real_method_envelope"].append({
            "lock_wait_s": acquired - entered, "jetsci_method_s": method_done - acquired,
            "reason_check_s": checked - method_done, "lock_release_s": exited - checked,
            "callback_total_s": exited - entered})

    def mirror_callback(ctx, out, rhs):
        entered = perf_counter()
        previous = entered
        row = {}

        def mark(name):
            nonlocal previous
            now = perf_counter()
            row[name] = now - previous
            previous = now

        with lock:
            mark("lock_wait_s")
            # Exact conversion choices from the current production method.
            rhs_cupy = cp.from_dlpack(rhs, copy=False)
            mark("rhs_dlpack_view_s")
            out_cupy = cp.asarray(out)
            mark("output_cupy_view_s")
            rhs_vec = PETSc.Vec().createWithDLPack(rhs_cupy, size=rhs_cupy.size)
            mark("rhs_vec_create_s")
            out_vec = None
            try:
                out_vec = PETSc.Vec().createWithDLPack(out_cupy, size=out_cupy.size)
                mark("output_vec_create_s")
                ksp.setInitialGuessNonzero(False)
                mark("initial_guess_s")
                ksp.solve(rhs_vec, out_vec)
                mark("ksp_solve_host_s")
                solver.last_info = LinearSolverResultInfo(iterations=ksp.getIterationNumber())
                mark("result_info_s")
            finally:
                if out_vec is not None:
                    out_vec.destroy()
                    mark("output_vec_destroy_s")
                rhs_vec.destroy()
                mark("rhs_vec_destroy_s")
            reason = int(ksp.getConvergedReason())
            mark("reason_check_s")
            if reason <= 0:
                raise RuntimeError(f"{variant}: profiled mirror failed with reason {reason}.")
        mark("lock_release_s")
        row["callback_total_s"] = perf_counter() - entered
        records["instrumented_mirror"].append(row)

    shape = jax.ShapeDtypeStruct(b.shape, b.dtype)
    callbacks = {
        "real_method_envelope": jax.jit(buffer_callback(real_callback, shape, vmap_method="sequential")),
        "instrumented_mirror": jax.jit(buffer_callback(mirror_callback, shape, vmap_method="sequential")),
    }
    if solver._cuda_rebinder is not None:
        records["rebound_method_envelope"] = []

        def rebound_callback(ctx, out, rhs):
            entered = perf_counter()
            with lock:
                acquired = perf_counter()
                solver.solve_from_device_buffers_rebound(out=out, rhs=rhs, transpose=False)
                method_done = perf_counter()
                reason = int(ksp.getConvergedReason())
                checked = perf_counter()
                if reason <= 0:
                    raise RuntimeError(f"{variant}: profiled rebound method failed with reason {reason}.")
            exited = perf_counter()
            records["rebound_method_envelope"].append({
                "lock_wait_s": acquired - entered, "jetsci_method_s": method_done - acquired,
                "reason_check_s": checked - method_done, "lock_release_s": exited - checked,
                "callback_total_s": exited - entered})

        callbacks["rebound_method_envelope"] = jax.jit(buffer_callback(rebound_callback, shape, vmap_method="sequential"))
    # Warm the SAME instrumented functions; discard their initial samples.
    first, checks = {}, {name: [] for name in callbacks}
    for name, fn in callbacks.items():
        result, first[name] = timed(lambda: fn(b))
        checks[name].append(check(result, label))
        for _ in range(warmups):
            result, _ = timed(lambda: fn(b))
            checks[name].append(check(result, label))
    for rows in records.values():
        rows.clear()
    walls = {name: [] for name in callbacks}
    outside = {name: [] for name in callbacks}
    names = list(callbacks)
    for repeat in range(repeats):
        order = names if repeat % 2 == 0 else names[::-1]
        for name in order:
            before = len(records[name])
            result, elapsed = timed(lambda: callbacks[name](b))
            if len(records[name]) != before + 1:
                raise RuntimeError(f"Expected exactly one {name} callback per invocation; got {len(records[name]) - before}.")
            quality = check(result, label)
            quality.update(iterations=int(ksp.getIterationNumber()), reason=int(ksp.getConvergedReason()))
            quality["accepted"] = quality["accepted"] and quality["reason"] > 0
            checks[name].append(quality)
            walls[name].append(elapsed)
            outside[name].append(elapsed - records[name][-1]["callback_total_s"])
    for name in names:
        accepted = all(row["accepted"] for row in checks[name])
        emit("CALLBACK_PROFILE", variant=variant, rhs=label, instrument=name,
             first_s=first[name], wall_samples_s=walls[name], median_wall_s=float(np.median(walls[name])),
             host_samples_s=records[name], host_stages=summarize_callback_samples(records[name]),
             wall_minus_callback_samples_s=outside[name], checks=checks[name], accepted=accepted,
             note="Instrumented host durations; no synchronization inserted inside callback. Mirror is test-side, not a production timing. Wall-minus-callback includes dispatch/completion/allocation and instrumentation after the final timestamp; not pure scheduling overhead.")
        if not accepted:
            failures.append({"variant": variant, "rhs": label, "instrument": name})
