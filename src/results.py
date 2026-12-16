"""Small, explicit result objects; histories contain scalar diagnostics only."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class IterationRecord:
    """State at x^(t), where iteration counts accepted updates.

    step_size records the step that reached this point (zero for t = 0).
    It is mu for gradient methods, 1 for full Newton and alpha for CG.
    residual_norm is ||Ax^(t) - b|| in CG. projected_grad_norm is the
    norm of the projected-gradient mapping at x^(t).
    """

    iteration: int
    value: float
    grad_norm: float
    step_size: float
    elapsed_time: float
    residual_norm: float | None = None
    projected_grad_norm: float | None = None


@dataclass
class OptimizeResult:
    x: np.ndarray
    fun: float
    nit: int
    success: bool
    status: str
    message: str
    elapsed_time: float
    nfev: int = 0
    njev: int = 0
    nhev: int = 0
    nmatvec: int = 0
    history: list[IterationRecord] = field(default_factory=list)
    iterates: list[np.ndarray] | None = None
    best_x: np.ndarray | None = None
    best_fun: float | None = None
    average_x: np.ndarray | None = None
