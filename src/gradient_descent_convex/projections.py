"""Euclidean/Frobenius projections; sphere, sparse and low-rank sets are nonconvex."""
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
    """Projection onto elementwise closed bounds (infinite bounds allowed)."""
    x = _array(x)
    lower, upper = np.broadcast_arrays(lower, upper, x)[:2]
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("box bounds must be ordered and not NaN")
    if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
        raise ValueError("box must contain finite points")
    return np.clip(x, lower, upper)


def project_ball(x, radius=1.0):
    """Projection onto the origin-centered Euclidean/Frobenius ball."""
    x = _array(x)
    _radius(radius)
    scale = np.max(np.abs(x))
    if scale == 0:
        return x.copy()
    scaled = x / scale
    scaled_norm = np.linalg.norm(scaled.ravel())
    # Compare without squaring huge entries or forming an overflowing norm.
    return x.copy() if scale <= radius / scaled_norm else (scaled / scaled_norm) * radius


def project_coordinate_halfspace(x, index=0, bound=0.0, side="lower"):
    """Project onto x[index] >= bound, or <= bound when side='upper'."""
    result = _array(x).copy()
    if not np.isfinite(bound) or side not in ("lower", "upper"):
        raise ValueError("require a finite bound and side 'lower' or 'upper'")
    result[index] = np.maximum(result[index], bound) if side == "lower" else np.minimum(result[index], bound)
    return result


def project_sphere(x, radius=1.0):
    """Nonconvex sphere projection; at zero choose the first flattened axis."""
    x = _array(x)
    _radius(radius)
    scale = np.max(np.abs(x))
    if scale == 0:
        result = np.zeros_like(x)
        result.flat[0] = radius
        return result
    scaled = x / scale
    return (scaled / np.linalg.norm(scaled.ravel())) * radius


def project_sparse(x, k):
    """Keep k largest absolute entries; ties favor the first flattened index."""
    x = _array(x)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 <= k <= x.size:
        raise ValueError("k must be an integer between zero and input size")
    indices = np.argsort(-np.abs(x.ravel()), kind="stable")[:k]
    result = np.zeros_like(x)
    result.flat[indices] = x.ravel()[indices]
    return result


def project_low_rank(x, rank):
    """Truncated-SVD projection onto rank <= rank in Frobenius distance.

    Repeated singular values at the cutoff can have nonunique best projections;
    the basis returned by NumPy's SVD chooses one of them.
    """
    x = _array(x)
    if x.ndim != 2:
        raise ValueError("low-rank projection requires a matrix")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 <= rank <= min(x.shape):
        raise ValueError("rank must be an integer in [0, min(shape)]")
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank]
