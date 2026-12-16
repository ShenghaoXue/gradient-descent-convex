import numpy as np
from .validation import array, integer, require

class LineSearchError(RuntimeError):
    """No acceptable step within the search budget."""

def armijo_backtracking(fun, x, p, g, *, f0=None, initial_step=1.0,
                        shrink=0.5, c=1e-4, max_backtracks=50, min_step=1e-16):
    require(0 < min_step <= initial_step < np.inf, "require 0 < min_step <= initial_step < infinity")
    require(0 < shrink < 1 and 0 < c < 1, "shrink and c must be in (0, 1)")
    require(integer(max_backtracks) and max_backtracks >= 0, "max_backtracks must be a nonnegative integer")
    x, p, g = (array(v, "line search input") for v in (x, p, g))
    require(x.shape == p.shape == g.shape, "x, p and g must have matching shapes")
    slope = float(np.vdot(g, p))
    require(-np.inf < slope < 0, "Armijo requires a strictly descending direction")
    value, alpha = float(fun(x) if f0 is None else f0), float(initial_step)
    require(np.isfinite(value), "initial objective must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(max_backtracks + 1):
            if alpha < min_step:
                break
            trial = float(fun(x + alpha * p))
            if np.isfinite(trial) and trial <= value + c * alpha * slope:
                return alpha
            alpha *= shrink
    raise LineSearchError("Armijo search exhausted its reductions or minimum step")

def exact_quadratic_step(g, p, A):
    """Minimize a quadratic along p. The exact step may be negative."""
    g, p = array(g, "gradient"), array(p, "direction")
    Ap = np.asarray(A(p) if callable(A) else np.asarray(A) @ p, dtype=float)
    require(g.shape == p.shape == Ap.shape, "g, p and Ap must have the same shape")
    curvature = float(np.vdot(p, Ap))
    require(0 < curvature < np.inf, "exact search requires positive finite curvature")
    return -float(np.vdot(g, p)) / curvature
