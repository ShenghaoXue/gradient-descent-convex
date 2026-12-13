"""Step rules and their explicit assumptions."""
import numpy as np


def polyak_step(value, gradient, f_star):
    """(f(x)-f*)/||g||² using a supplied *true* optimum value.

    At a stationary optimum return zero. A zero gradient with a positive gap
    cannot define this step and raises ValueError. This is not an estimator of f*.
    """
    gradient = np.asarray(gradient, dtype=float)
    if not np.isfinite(value) or not np.isfinite(f_star) or not np.all(np.isfinite(gradient)):
        raise ValueError("value, optimum, and gradient must be finite")
    gap = float(value - f_star)
    if gap < -1e-12 * max(1.0, abs(value), abs(f_star)):
        raise ValueError("f_star exceeds the current objective")
    norm_sq = float(np.vdot(gradient, gradient))
    if not np.isfinite(norm_sq):
        raise ValueError("gradient squared norm must be finite")
    if norm_sq == 0:
        if gap <= 1e-12 * max(1.0, abs(value), abs(f_star)):
            return 0.0
        raise ValueError("stationary point has a positive optimality gap")
    return max(0.0, gap) / norm_sq


def fixed_horizon_step(R, L, T):
    """R/(L sqrt(T)) for convex L-Lipschitz functions and distance bound R.

    Here L bounds (sub)gradient norms, not the smoothness constant. The standard
    guarantee concerns the average of the T pre-update iterates or their best.
    """
    if not np.isfinite(R) or R <= 0 or not np.isfinite(L) or L <= 0:
        raise ValueError("R and L must be positive and finite")
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T <= 0:
        raise ValueError("T must be a positive integer")
    return float(R / (L * np.sqrt(T)))
