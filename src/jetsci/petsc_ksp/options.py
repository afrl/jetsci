"""Level-3 PETSc method options."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


def apply_preconditioner_side(ksp, side):
    """Apply public PC side selection, leaving algorithm support to PETSc.

    Explicit sides use PETSc's compatible default norm instead of JetSci's
    legacy forced unpreconditioned norm (which excludes left GMRES).
    Reset DEFAULT on reuse when a previously explicit side is cleared.
    """
    from petsc4py import PETSc

    sides = {
        # PC_SIDE_DEFAULT=-1 is not exported as PC.Side.DEFAULT by petsc4py 3.24.
        None: -1,
        "left": PETSc.PC.Side.LEFT,
        "right": PETSc.PC.Side.RIGHT,
        "symmetric": PETSc.PC.Side.SYMMETRIC,
    }
    ksp.setPCSide(sides[side])
    if side is not None:
        ksp.setNormType(PETSc.KSP.NormType.DEFAULT)


def apply_norm_type(ksp, norm_type):
    """Apply explicit public norm selection after PC-side configuration.

    None retains the caller's legacy/automatic selection. No substitution is
    made for incompatible norm/side/method choices; PETSc raises at setup.
    """
    if norm_type is None:
        return
    from petsc4py import PETSc

    norms = {
        "default": PETSc.KSP.NormType.DEFAULT,
        "preconditioned": PETSc.KSP.NormType.PRECONDITIONED,
        "unpreconditioned": PETSc.KSP.NormType.UNPRECONDITIONED,
        "natural": PETSc.KSP.NormType.NATURAL,
        "none": PETSc.KSP.NormType.NONE,
    }
    ksp.setNormType(norms[norm_type])


class PETScMatrixType(Enum):
    AIJ = auto()
    AIJCUSPARSE = auto()
    MPIAIJCUSPARSE = auto()


class PETScKSPType(Enum):
    CG = auto()
    GMRES = auto()
    LGMRES = auto()
    BICGSTAB = auto()
    MINRES = auto()


class PETScPCType(Enum):
    NONE = auto()
    JACOBI = auto()
    ILU = auto()


_MATRIX_NAMES = {
    PETScMatrixType.AIJ: "aij",
    PETScMatrixType.AIJCUSPARSE: "aijcusparse",
    PETScMatrixType.MPIAIJCUSPARSE: "mpiaijcusparse",
}

_KSP_NAMES = {
    PETScKSPType.CG: "cg",
    PETScKSPType.GMRES: "gmres",
    PETScKSPType.LGMRES: "lgmres",
    PETScKSPType.BICGSTAB: "bcgs",
    PETScKSPType.MINRES: "minres",
}

_PC_NAMES = {
    PETScPCType.NONE: "none",
    PETScPCType.JACOBI: "jacobi",
    PETScPCType.ILU: "ilu",
}


def _coerce_enum(value, enum_type, names):
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        upper = value.upper()
        if upper in enum_type.__members__:
            return enum_type[upper]
        for enum_value, petsc_name in names.items():
            if value.lower() == petsc_name:
                return enum_value
    raise ValueError(f"Expected {enum_type.__name__}, got {value!r}")


@dataclass(frozen=True)
class PETScMethodOptions:
    """Options for level-3 PETSc method wrappers."""

    mat_type: PETScMatrixType = PETScMatrixType.AIJCUSPARSE
    ksp_type: PETScKSPType = PETScKSPType.CG
    pc_type: PETScPCType = PETScPCType.ILU

    def __post_init__(self):
        object.__setattr__(self, "mat_type", _coerce_enum(self.mat_type, PETScMatrixType, _MATRIX_NAMES))
        object.__setattr__(self, "ksp_type", _coerce_enum(self.ksp_type, PETScKSPType, _KSP_NAMES))
        object.__setattr__(self, "pc_type", _coerce_enum(self.pc_type, PETScPCType, _PC_NAMES))

    def matrix_construction_options(self):
        return (_MATRIX_NAMES[self.mat_type],)

    def ksp_construction_options(self):
        return (_KSP_NAMES[self.ksp_type],)

    def pc_construction_options(self):
        return (_PC_NAMES[self.pc_type],)

