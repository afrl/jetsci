"""One matrix, random x, b=A@x, recover x. Linux/CUDA only.

  python -m pytest -s -q tests/test_sparse_vector_recovery.py

Default: a small, nonsymmetric, strictly diagonally dominant sparse matrix.
To repeat with ONE original CSV (no shift or symmetrization):
  JETSCI_RECOVERY_MATRIX=sparse_matrix_coo_sparcityScaling_5.csv \
    python -m pytest -s -q tests/test_sparse_vector_recovery.py

CSV basenames resolve under tests/matrixFiles; absolute paths are also accepted.
JETSCI_RECOVERY_PC=jacobi (default) or none, identical for every solver.
Check PETSc CPU/GPU MatMult against SciPy on three vectors, then compare fresh
CPU/GPU GMRES KSPs using default classical vs modified Gram-Schmidt, plus JAX.
JetSCI assembles the GPU matrix; CPU PETSc independently imports SciPy CSR.
KSP solves directly between persistent Vecs; failed variants remain failures
but do not prevent other variants from reporting their results.
No AD, custom callbacks, timing, subprocesses, or automatic solver fallback.
Host/device copies here are explicit setup/validation, NOT a performance claim.
Density-benchmark environment controls do not configure this standalone test.
"""

import os
from pathlib import Path

import cupy as cp
import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import numpy as np
from petsc4py import PETSc
import pytest
from scipy import sparse

import jetsci
from jetsci.lifecycle import build_linear_solver_with_reuse, destroy_linear_solver

jax.config.update("jax_enable_x64", True)


def test_sparse_vector_recovery():
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("Run on the Linux CUDA/PETSc worker; no CPU fallback.")
    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("This diagnostic uses one GPU and one MPI rank; run without mpiexec.")
    if os.environ.get("PETSC_OPTIONS", "").strip():
        raise ValueError("Unset PETSC_OPTIONS for this controlled CPU/GPU orthogonalization comparison; no external solver overrides are allowed.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise ValueError(f"Expected real float64 PETSc scalars to match JAX, received {np.dtype(PETSc.ScalarType)}. Use a real double-precision PETSc build before comparing these paths.")

    filename = os.environ.get("JETSCI_RECOVERY_MATRIX")
    if filename:
        path = Path(filename)
        if not path.is_absolute():
            path = Path(__file__).parent / "matrixFiles" / path
        entries = np.loadtxt(path, delimiter=",", ndmin=2)
        if (entries.shape[1] != 3 or not np.isfinite(entries).all()
                or np.any(entries[:, :2] < 1)
                or not np.equal(entries[:, :2], np.floor(entries[:, :2])).all()):
            raise ValueError("Expected finite one-based integer row,col,value CSV triplets; inspect the input file. No index or value repair is performed.")
        rows, cols = entries[:, :2].astype(np.int64).T - 1
        n = int(max(rows.max(), cols.max()) + 1)
        a = sparse.coo_matrix((entries[:, 2], (rows, cols)), shape=(n, n)).tocsr()
        description = str(path)
    else:
        n = 100
        a = sparse.diags((-np.ones(n - 1), 4 * np.ones(n), -.5 * np.ones(n - 1)),
                         offsets=(-1, 0, 1), shape=(n, n), format="csr")
        description = "100x100 nonsymmetric tridiagonal: lower=-1, diagonal=4, upper=-0.5"
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    pc = os.environ.get("JETSCI_RECOVERY_PC", "jacobi").lower()
    if pc not in ("jacobi", "none"):
        raise ValueError("Select JETSCI_RECOVERY_PC=jacobi|none; no preconditioner fallback is performed.")
    diagonal = a.diagonal()
    if pc == "jacobi" and np.any(diagonal == 0):
        raise ValueError("This matrix has a zero diagonal, so Jacobi is undefined. Explicitly set JETSCI_RECOVERY_PC=none to test the unchanged matrix; no diagonal shift was applied.")

    x_true = np.random.default_rng(42).normal(size=n)
    b = a @ x_true
    rtol, atol = 1e-8, 1e-12
    restart, cycles = n, 10
    bound = max(atol, rtol * np.linalg.norm(b))
    print(f"RECOVERY_CONFIG matrix={description}; n={n}; nnz={a.nnz}; gmres/{pc}; "
          f"restart={restart}; max_inner_iterations={restart * cycles}; shift=0; "
          f"petsc_scalar_dtype={np.dtype(PETSc.ScalarType)}; jax_dtype=float64; "
          f"petsc_int_dtype={np.dtype(PETSc.IntType)}; petsc_version={PETSc.Sys.getVersion()}; "
          f"jax_version={jax.__version__}", flush=True)

    failures = []

    def report(name, x):
        residual = float(np.linalg.norm(a @ x - b))
        error = float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))
        valid = bool(np.isfinite(x).all() and residual <= bound and error <= 1e-5)
        print(f"RECOVERY {name}: true_residual={residual:.12g}; bound={bound:.12g}; "
              f"relative_x_error={error:.12g}; accepted={valid}", flush=True)
        return valid

    coo = a.tocoo()
    options = jetsci.LinearSolverOptions(
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=(jetsci.PreconditionerType.PETSC_JACOBI
                                   if pc == "jacobi" else jetsci.PreconditionerType.PETSC_NONE),
        linear_relative_tol=rtol, linear_absolute_tol=atol, linear_max_iter=restart * cycles,
    )
    solver, options = build_linear_solver_with_reuse(options, jetsci.COOData(
        shape=jnp.asarray(a.shape), rows=jnp.asarray(coo.row),
        cols=jnp.asarray(coo.col), vals=jnp.asarray(coo.data)))
    def fresh_ksp(matrix, name, modified):
        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        try:
            ksp.setOperators(matrix, matrix)
            ksp.setType("gmres")
            ksp.getPC().setType(pc)
            ksp.setTolerances(rtol=rtol, atol=atol, max_it=restart * cycles)
            ksp.setGMRESRestart(restart)
            ksp.setPCSide(PETSc.PC.Side.LEFT)
            ksp.setNormType(PETSc.KSP.NormType.PRECONDITIONED)
            ksp.setInitialGuessNonzero(False)
            if modified:
                # PETSc 3.24's documented option selects modified GS. Scope
                # it to this fresh KSP; do not depend on newer petsc4py setters.
                prefix = f"recovery_{name.lower()}_"
                key = prefix + "ksp_gmres_modifiedgramschmidt"
                db = PETSc.Options()
                if db.hasName(key):
                    raise ValueError(f"Option {key} already exists; clear it before this controlled experiment.")
                ksp.setOptionsPrefix(prefix)
                try:
                    db[key] = "true"
                    ksp.setFromOptions()
                finally:
                    if db.hasName(key):
                        del db[key]
            ksp.setUp()
            assert ksp.getType() == "gmres" and ksp.getPC().getType() == pc
            print(f"RECOVERY_KSP_VIEW backend={name}", flush=True)
            ksp.view()  # Records actual orthogonalization, not just requested flags.
            return ksp
        except BaseException:
            ksp.destroy()
            raise

    cpu_matrix = None
    b_vec = x_vec = cpu_b = cpu_x = None
    try:
        # An independent CPU CSR import bypasses JetSCI's COO/device assembly.
        cpu_csr = (a.indptr.astype(PETSc.IntType), a.indices.astype(PETSc.IntType),
                   a.data.astype(PETSc.ScalarType))
        cpu_matrix = PETSc.Mat().createAIJ(size=a.shape, csr=cpu_csr, comm=PETSc.COMM_SELF)
        cpu_matrix.assemble()
        cpu_x, cpu_b = cpu_matrix.createVecs()
        assert cpu_matrix.getType() == "seqaij", cpu_matrix.getType()
        assert "cusparse" in solver.operator_matrix.getType(), solver.operator_matrix.getType()
        b_gpu = cp.asarray(b, dtype=PETSc.ScalarType)
        x_gpu = cp.zeros(n, dtype=PETSc.ScalarType)
        b_vec = PETSc.Vec().createWithDLPack(b_gpu, size=n)
        x_vec = PETSc.Vec().createWithDLPack(x_gpu, size=n)

        probes = (x_true, np.ones(n), np.random.default_rng(123).normal(size=n))
        for backend, operator in (("PETSc_GPU", solver.operator_matrix), ("PETSc_CPU", cpu_matrix)):
            for index, probe in enumerate(probes):
                expected_product = a @ probe
                if backend == "PETSc_GPU":
                    cp.copyto(x_gpu, cp.asarray(probe))
                    x_vec.stateIncrease()  # External writes invalidate cached metadata.
                    cp.cuda.runtime.deviceSynchronize()
                    operator.mult(x_vec, b_vec)
                    cp.cuda.runtime.deviceSynchronize()
                    product = cp.asnumpy(b_gpu)
                else:
                    cpu_x.getArray()[:] = probe
                    cpu_x.stateIncrease()
                    operator.mult(cpu_x, cpu_b)
                    product = cpu_b.getArray(readonly=True).copy()
                error = float(np.linalg.norm(product - expected_product))
                product_bound = 1e-12 * float(np.linalg.norm(expected_product)) + 1e-12
                valid = bool(np.isfinite(product).all() and error <= product_bound)
                print(f"RECOVERY_MATVEC backend={backend}; probe={index}; matrix_type={operator.getType()}; "
                      f"error_l2={error:.12g}; bound={product_bound:.12g}; accepted={valid}", flush=True)
                if not valid:
                    failures.append(f"{backend}_matvec_{index}")

        for backend, operator in (("PETSc_GPU", solver.operator_matrix), ("PETSc_CPU", cpu_matrix)):
            for modified in (False, True):
                name = backend + ("_modified" if modified else "_default")
                ksp = fresh_ksp(operator, name, modified)
                try:
                    if backend == "PETSc_GPU":
                        cp.copyto(b_gpu, cp.asarray(b))
                        x_gpu.fill(0)
                        b_vec.stateIncrease()
                        x_vec.stateIncrease()
                        cp.cuda.runtime.deviceSynchronize()
                        ksp.solve(b_vec, x_vec)
                        cp.cuda.runtime.deviceSynchronize()
                        recovered = cp.asnumpy(x_gpu)
                    else:
                        cpu_b.getArray()[:] = b
                        cpu_b.stateIncrease()
                        cpu_x.set(0)
                        ksp.solve(cpu_b, cpu_x)
                        recovered = cpu_x.getArray(readonly=True).copy()
                    valid = report(name, recovered)
                    reason = int(ksp.getConvergedReason())
                    print(f"RECOVERY_STATUS backend={name}; reason={reason}; iterations={ksp.getIterationNumber()}; "
                          f"reported_residual={ksp.getResidualNorm():.12g}", flush=True)
                    if not valid or reason <= 0:
                        failures.append(name)
                finally:
                    ksp.destroy()

        csr = jsparse.CSR((jnp.asarray(a.data), jnp.asarray(a.indices, dtype=jnp.int32),
                          jnp.asarray(a.indptr, dtype=jnp.int32)), shape=a.shape)
        diag = jnp.asarray(diagonal)
        x_jax, info = jax.scipy.sparse.linalg.gmres(
            csr, jnp.asarray(b), x0=jnp.zeros(n, dtype=jnp.float64),
            M=(lambda v: v / diag) if pc == "jacobi" else None,
            tol=rtol, atol=atol, restart=restart, maxiter=cycles, solve_method="incremental",
        )
        x_jax.block_until_ready()
        jax_ok = report("JAX_CSR", np.asarray(x_jax))
        print(f"RECOVERY JAX: info={info}", flush=True)

        if not jax_ok:
            failures.append("JAX_CSR")
        print(f"RECOVERY_SUMMARY failed_checks={failures}", flush=True)
        assert not failures, f"Vector recovery diagnostic failed: {failures}. All variants were reported; no failure was silently accepted."
    finally:
        if cpu_b is not None:
            cpu_b.destroy()
        if cpu_x is not None:
            cpu_x.destroy()
        if cpu_matrix is not None:
            cpu_matrix.destroy()
        if x_vec is not None:
            x_vec.destroy()
        if b_vec is not None:
            b_vec.destroy()
        destroy_linear_solver(options.solver_key)
