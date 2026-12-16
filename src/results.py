"""Solver results and iteration history."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class IterationRecord:
    """Diagnostics at a recorded point, including the step that reached it."""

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
