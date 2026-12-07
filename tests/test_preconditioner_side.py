"""PC-side configuration checks; execute in the Linux PETSc environment."""
from dataclasses import replace
from unittest.mock import Mock

import pytest
from petsc4py import PETSc
import jetsci
from jetsci.petsc_ksp.options import apply_preconditioner_side, apply_norm_type
from jetsci.petsc_snes.solver_lifecycle import _apply_ksp_options, _apply_ksp_options_direct


def options(side=None):
    return jetsci.SolverOptions(
        nonlinear_solver_type=jetsci.NonlinearSolverType.PETSC_SNES,
        linear_solver_type=jetsci.LinearSolverType.PETSC_GMRES,
        linear_preconditioner_type=jetsci.PreconditionerType.PETSC_JACOBI,
        linear_preconditioner_side=side,
    )


@pytest.mark.parametrize("side, expected", [
    ("left", PETSc.PC.Side.LEFT), ("right", PETSc.PC.Side.RIGHT),
    ("symmetric", PETSc.PC.Side.SYMMETRIC),
])
def test_side_applied_to_snes_and_companion(side, expected):
    snes, companion = Mock(), Mock()
    _apply_ksp_options(snes, options(side))
    _apply_ksp_options_direct(companion, options(side))
    for ksp in (snes.getKSP.return_value, companion):
        ksp.setPCSide.assert_called_once_with(expected)
        assert ksp.setNormType.call_args.args == (PETSc.KSP.NormType.DEFAULT,)


def test_unset_side_preserves_legacy_norm_and_resets_side():
    ksp = Mock()
    _apply_ksp_options_direct(ksp, options())
    ksp.setPCSide.assert_called_once_with(-1)
    ksp.setNormType.assert_called_once_with(PETSc.KSP.NormType.UNPRECONDITIONED)


@pytest.mark.parametrize("side", ["LEFT", "l", "invalid", 0])
def test_invalid_side_rejected(side):
    with pytest.raises(ValueError, match="linear_preconditioner_side"):
        options(side)


def test_jax_side_rejected():
    with pytest.raises(ValueError, match="PETSc-only"):
        replace(options("left"),
                nonlinear_solver_type=jetsci.NonlinearSolverType.JAX_NEWTON_RAPHSON,
                linear_solver_type=jetsci.LinearSolverType.JAX_GMRES_SCIPY,
                linear_preconditioner_type=jetsci.PreconditionerType.JAX_JACOBI)


@pytest.mark.parametrize("side", ["left", "right"])
def test_gmres_side_and_norm_compatible_at_setup(side):
    # Small CPU matrix: exercises PETSc's norm/side compatibility, no GPU solve.
    matrix = PETSc.Mat().createAIJ([2, 2], nnz=1, comm=PETSc.COMM_SELF)
    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    try:
        matrix.setValue(0, 0, 2.)
        matrix.setValue(1, 1, 3.)
        matrix.assemble()
        ksp.setOperators(matrix)
        _apply_ksp_options_direct(ksp, options(side))
        ksp.setUp()
        assert ksp.getPCSide() == getattr(PETSc.PC.Side, side.upper())
    finally:
        ksp.destroy()
        matrix.destroy()


@pytest.mark.parametrize("norm", [
    "default", "preconditioned", "unpreconditioned", "natural", "none",
])
def test_explicit_norm_overrides_side_selection(norm):
    settings = replace(options("left"), linear_norm_type=norm)
    snes, companion = Mock(), Mock()
    _apply_ksp_options(snes, settings)
    _apply_ksp_options_direct(companion, settings)
    for ksp in (snes.getKSP.return_value, companion):
        assert ksp.setNormType.call_args.args == (getattr(PETSc.KSP.NormType, norm.upper()),)


@pytest.mark.parametrize("norm", ["invalid", "LEFT", 0])
def test_invalid_norm_rejected(norm):
    with pytest.raises(ValueError, match="linear_norm_type"):
        replace(options(), linear_norm_type=norm)


def test_jax_norm_rejected():
    with pytest.raises(ValueError, match="PETSc-only"):
        jetsci.LinearSolverOptions(
            linear_solver_type=jetsci.LinearSolverType.JAX_CG_SCIPY,
            linear_preconditioner_type=jetsci.PreconditionerType.JAX_JACOBI,
            linear_norm_type="natural",
        )


def test_cg_explicit_left_keeps_requested_unpreconditioned_norm():
    matrix = PETSc.Mat().createAIJ([2, 2], nnz=1, comm=PETSc.COMM_SELF)
    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    try:
        matrix.setValue(0, 0, 2.)
        matrix.setValue(1, 1, 3.)
        matrix.assemble()
        ksp.setOperators(matrix)
        settings = replace(options("left"),
                           linear_solver_type=jetsci.LinearSolverType.PETSC_CG,
                           linear_norm_type="unpreconditioned")
        _apply_ksp_options_direct(ksp, settings)
        ksp.setUp()
        assert ksp.getPCSide() == PETSc.PC.Side.LEFT
        assert ksp.getNormType() == PETSc.KSP.NormType.UNPRECONDITIONED
    finally:
        ksp.destroy()
        matrix.destroy()
