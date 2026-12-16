"""Projections for vectors and matrices."""
import numpy as np


def _array(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("projection input must be nonempty and finite")
    return x


def _radius(radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")


def project_box(x, lower=0.0, upper=1.0):
    """Clip each entry to its bounds, allowing infinite limits."""
    x = _array(x)
    lower = np.broadcast_to(lower, x.shape)
    upper = np.broadcast_to(upper, x.shape)
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("box bounds must be ordered and not NaN")
    if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
        raise ValueError("box must contain finite points")
    return np.clip(x, lower, upper)


def project_ball(x, radius=1.0):
    """Project x onto the closed ball centered at zero."""
    x = _array(x)
    _radius(radius)
    scale = np.max(np.abs(x))
    if scale == 0:
        return x.copy()
    x_scaled = x / scale
    norm_scaled = np.linalg.norm(x_scaled.ravel())
    # Compare without squaring huge entries or forming an overflowing norm.
    if scale <= radius / norm_scaled:
        return x.copy()
    return (x_scaled / norm_scaled) * radius


def project_coordinate_halfspace(x, index=0, bound=0.0, side="lower"):
    """Apply a lower or upper bound to one coordinate.

    Use a flat index or a (row, column) pair for matrices.
    """
    p = _array(x).copy()
    if not np.isfinite(bound) or side not in ("lower", "upper"):
        raise ValueError("require a finite bound and side 'lower' or 'upper'")
    if isinstance(index, tuple):
        index = np.ravel_multi_index(index, p.shape)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError("index must select one coordinate")
    p.flat[index] = max(p.flat[index], bound) if side == "lower" else min(p.flat[index], bound)
    return p


def project_sphere(x, radius=1.0):
    """Project onto the sphere, using the first axis for zero input."""
    x = _array(x)
    _radius(radius)
    scale = np.max(np.abs(x))
    if scale == 0:
        p = np.zeros_like(x)
        p.flat[0] = radius
        return p
    x_scaled = x / scale
    return (x_scaled / np.linalg.norm(x_scaled.ravel())) * radius


def project_sparse(x, s=None, *, k=None):
    """Keep the s entries of largest magnitude and zero the rest.

    Ties favor earlier flat indices. The keyword k is an alias for s.
    """
    x = _array(x)
    if s is not None and k is not None:
        raise TypeError("specify only one of s and k")
    s = k if s is None else s
    if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or not 0 <= s <= x.size:
        raise ValueError("s must be an integer between zero and input size")
    S = np.argsort(-np.abs(x.ravel()), kind="stable")[:s]
    p = np.zeros_like(x)
    p.flat[S] = x.flat[S]
    return p


def project_low_rank(x, r=None, *, rank=None):
    """Find a nearest matrix of rank at most r. Use r or its alias rank."""
    X = _array(x)
    if X.ndim != 2:
        raise ValueError("low-rank projection requires a matrix")
    if r is not None and rank is not None:
        raise TypeError("specify only one of r and rank")
    r = rank if r is None else r
    n, m = X.shape
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 0 <= r <= min(n, m):
        raise ValueError("r must be an integer in [0, min(n, m)]")
    if r == 0:
        return np.zeros_like(X)
    if r == min(n, m):
        return X.copy()
    U, sigma, V_T = np.linalg.svd(X, full_matrices=False)
    return (U[:, :r] * sigma[:r]) @ V_T[:r]
