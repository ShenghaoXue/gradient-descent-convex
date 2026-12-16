"""Fixed step sizes."""
import numpy as np


def fixed_step(R, L, T):
    """Return a constant step size for T updates.

    R bounds the initial distance to a minimizer and L bounds subgradient norms.
    """
    if not np.isfinite(R) or R <= 0 or not np.isfinite(L) or L <= 0:
        raise ValueError("R and L must be positive and finite")
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T <= 0:
        raise ValueError("T must be a positive integer")
    return float(R / (L * np.sqrt(T)))
