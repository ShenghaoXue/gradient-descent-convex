"""Fixed step size for a prescribed number of updates."""
import numpy as np


def fixed_step(R, L, T):
    """R/(L sqrt(T)) for convex L-Lipschitz functions and distance bound R.

    Here L bounds (sub)gradient norms, not the smoothness constant. The standard
    guarantee concerns the average of the T pre-update iterates or their best.
    """
    if not np.isfinite(R) or R <= 0 or not np.isfinite(L) or L <= 0:
        raise ValueError("R and L must be positive and finite")
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T <= 0:
        raise ValueError("T must be a positive integer")
    return float(R / (L * np.sqrt(T)))
