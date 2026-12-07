"""Host-only matrix admission checks; run in the configured Linux environment.

Imports the benchmark's dependencies, but never initializes or runs a solver.
"""

import numpy as np
import pytest
from scipy import sparse

import test_sparse_matrix_density_jvp_benchmark as benchmark


def prepare(monkeypatch, matrix, shift="0"):
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    monkeypatch.setattr(benchmark, "_load_matrix", lambda filename, option: (matrix.copy(), 0.))
    monkeypatch.setenv("JETSCI_DENSITY_SHIFT", shift)
    monkeypatch.delenv("JETSCI_DENSITY_N", raising=False)
    return matrix


def test_unshifted_indefinite_matrix_requires_gmres(monkeypatch):
    original = prepare(monkeypatch, [[1., 2.], [2., 1.]])
    with pytest.raises(ValueError, match="cannot certify SPD"):
        benchmark.load_density_matrix("unused.csv", method="cg")
    _, matrix, _, shift, _, lower_bound = benchmark.load_density_matrix("unused.csv", method="gmres")
    np.testing.assert_array_equal(matrix.toarray(), original.toarray())
    assert shift == 0 and lower_bound < 0


def test_nonsymmetric_matrix_allowed_only_for_gmres(monkeypatch):
    original = prepare(monkeypatch, [[2., 3.], [-1., 1.]])
    with pytest.raises(ValueError, match="requires symmetry"):
        benchmark.load_density_matrix("unused.csv", method="cg")
    _, matrix, _, shift, symmetry_error, _ = benchmark.load_density_matrix("unused.csv", method="gmres")
    np.testing.assert_array_equal(matrix.toarray(), original.toarray())
    assert shift == 0 and symmetry_error > 0


def test_explicit_auto_shift_preserves_cg_diagnostic_contract(monkeypatch):
    prepare(monkeypatch, [[1., 2.], [2., 1.]], shift="auto")
    _, _, _, shift, _, lower_bound = benchmark.load_density_matrix("unused.csv")
    assert shift > 0 and lower_bound > 0


def test_unknown_algorithm_rejected(monkeypatch):
    prepare(monkeypatch, [[1., 0.], [0., 1.]])
    with pytest.raises(ValueError, match="select the algorithm explicitly"):
        benchmark.load_density_matrix("unused.csv", method="unknown")


def test_select_single_500_matrix(monkeypatch, tmp_path):
    (tmp_path / "sparse_matrix_coo_500.csv").touch()
    monkeypatch.setenv("JETSCI_DENSITY_DIR", str(tmp_path))
    monkeypatch.setenv("JETSCI_DENSITY_FILES", "sparse_matrix_coo_500.csv")
    assert benchmark.matrix_files() == ["sparse_matrix_coo_500.csv"]


def test_gmres_default_options_preserve_petsc_defaults():
    assert benchmark.gmres_options("default", "default") == {}


def test_gmres_modified_option_is_explicit():
    assert benchmark.gmres_options("modified", "default") == {
        "ksp_gmres_modifiedgramschmidt": "true",
    }


def test_gmres_classical_refinement_options():
    assert benchmark.gmres_options("default", "always") == {
        "ksp_gmres_classicalgramschmidt": "true",
        "ksp_gmres_cgs_refinement_type": "refine_always",
    }
    assert benchmark.gmres_options("classical", "default") == {
        "ksp_gmres_classicalgramschmidt": "true",
    }


@pytest.mark.parametrize("refinement", ["never", "ifneeded", "always"])
def test_gmres_modified_rejects_classical_refinement(refinement):
    with pytest.raises(ValueError, match="cannot use classical-GS refinement"):
        benchmark.gmres_options("modified", refinement)


@pytest.mark.parametrize("orthogonalization,refinement", [("invalid", "default"), ("default", "invalid")])
def test_invalid_gmres_options_rejected(orthogonalization, refinement):
    with pytest.raises(ValueError):
        benchmark.gmres_options(orthogonalization, refinement)
