"""Step searches used by the handwritten optimizers."""
import numpy as np


class LineSearchError(RuntimeError):
    """A finite acceptable step could not be found within the search budget."""


def armijo_backtracking(fun, x, p, g, *, f0=None, initial_step=1.0,
                        shrink=0.5, c=1e-4, max_backtracks=50, min_step=1e-16):
    """Return a positive step satisfying Armijo, or raise LineSearchError.

    Each call resets the initial trial step. ``max_backtracks`` counts reductions,
    so at most ``max_backtracks + 1`` trial objective evaluations are made.
    Nonfinite trial objectives are rejected; a zero gradient is not a direction.
    """
    if not (np.isfinite(initial_step) and initial_step > 0 and
            np.isfinite(min_step) and 0 < min_step <= initial_step):
        raise ValueError("require 0 < min_step <= initial_step, both finite")
    if not (0 < shrink < 1 and 0 < c < 1):
        raise ValueError("shrink and c must be in (0, 1)")
    if isinstance(max_backtracks, bool) or not isinstance(max_backtracks, (int, np.integer)) or max_backtracks < 0:
        raise ValueError("max_backtracks must be a nonnegative integer")
    x, p, g = (np.asarray(a, dtype=float) for a in (x, p, g))
    if x.shape != p.shape or x.shape != g.shape or not all(np.all(np.isfinite(a)) for a in (x, p, g)):
        raise ValueError("x, p and g must have matching shapes and finite values")
    slope = float(np.vdot(g, p))
    if not np.isfinite(slope) or slope >= 0:
        raise ValueError("Armijo requires a strictly descending direction")
    value = float(fun(x)) if f0 is None else float(f0)
    if not np.isfinite(value):
        raise ValueError("initial objective must be finite")
    step = float(initial_step)
    for _ in range(max_backtracks + 1):
        if step < min_step:
            break
        with np.errstate(over="ignore", invalid="ignore"):
            trial = float(fun(x + step * p))
        if np.isfinite(trial) and trial <= value + c * step * slope:
            return step
        step *= shrink
    raise LineSearchError("Armijo search exhausted its reductions or minimum step")


def exact_quadratic_step(g, p, A):
    """Minimize a quadratic along p; the returned scalar may be negative.

    A is a dense Hessian or a matrix-vector callable. Positive directional
    curvature is required, including for supplied conjugate directions.
    """
    g, p = np.asarray(g, dtype=float), np.asarray(p, dtype=float)
    if g.shape != p.shape or not np.all(np.isfinite(g)) or not np.all(np.isfinite(p)):
        raise ValueError("g and p must be finite and have the same shape")
    Ap = np.asarray(A(p) if callable(A) else np.asarray(A) @ p, dtype=float)
    if Ap.shape != p.shape:
        raise ValueError("A must preserve the shape of p")
    denominator = float(np.vdot(p, Ap))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("exact search requires positive finite curvature")
    return -float(np.vdot(g, p)) / denominator
