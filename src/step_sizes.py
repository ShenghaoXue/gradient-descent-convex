import numpy as np
from .validation import integer, require

def polyak_step(value, gradient, f_star):
    grad = np.asarray(gradient, dtype=float)
    grad_sq = float(np.vdot(grad, grad))
    require(np.isfinite([value, f_star, grad_sq]).all(), "value, optimum and squared norm must be finite")
    gap, tolerance = float(value - f_star), 1e-12 * max(1., abs(value), abs(f_star))  # f_star is the true minimum.
    require(gap >= -tolerance, "f_star exceeds the current objective")
    require(grad_sq or gap <= tolerance, "stationary point has a positive optimality gap")
    return max(0., gap) / grad_sq if grad_sq else 0.

def fixed_horizon_step(R, L, T):
    """L bounds subgradient norms. The rate applies to the pre-update average."""
    require(integer(T) and T > 0, "T must be a positive integer")
    require(0 < R < np.inf and 0 < L < np.inf, "R and L must be finite and positive")
    return float(R / (L * np.sqrt(T)))
