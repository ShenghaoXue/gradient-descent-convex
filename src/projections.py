import numpy as np
from .validation import array, integer, positive, require

def project_box(x, lower=0.0, upper=1.0):
    lower, upper, x = np.broadcast_arrays(lower, upper, array(x, "x"))
    require(np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)), "invalid box bounds")
    return np.clip(x, lower, upper)

def project_coordinate_halfspace(x, index=0, bound=0.0, side="lower"):
    result = array(x, "x").copy()
    require(np.isfinite(bound) and side in ("lower", "upper"), "invalid halfspace bound or side")
    result[index] = (np.maximum if side == "lower" else np.minimum)(result[index], bound)
    return result

def _radial(x, radius, *, sphere):
    x = array(x, "x")
    positive(radius, "radius", allow_zero=True)
    scale = np.max(np.abs(x))
    if scale == 0:
        result = np.zeros_like(x)
        result.flat[0] = radius if sphere else 0
        return result
    scaled = x / scale  # Keep the norm finite even for huge coordinates.
    norm = np.linalg.norm(scaled)
    return x.copy() if not sphere and scale <= radius / norm else (scaled / norm) * radius

def project_ball(x, radius=1.0):
    return _radial(x, radius, sphere=False)

def project_sphere(x, radius=1.0):
    return _radial(x, radius, sphere=True)

def project_sparse(x, k):
    x = array(x, "x").copy()
    require(integer(k) and 0 <= k <= x.size, "k must be an integer between zero and input size")
    x.flat[np.argsort(-np.abs(x.ravel()), kind="stable")[k:]] = 0
    return x

def project_low_rank(x, rank):
    x = array(x, "x")
    require(x.ndim == 2 and integer(rank) and 0 <= rank <= min(x.shape), "invalid matrix or rank")
    U, s, Vt = np.linalg.svd(x, full_matrices=False)
    return (U[:, :rank] * s[:rank]) @ Vt[:rank]
