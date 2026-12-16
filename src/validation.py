import numpy as np

def require(condition, message, error=ValueError):
    if not condition:
        raise error(message)

def integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool)

def positive(value, name, *, allow_zero=False):
    require(np.isscalar(value) and (0 <= value < np.inf if allow_zero else 0 < value < np.inf), f"Invalid {name}")
    return float(value)

def array(x, name="x0"):
    x = np.asarray_chkfinite(x, dtype=float)
    require(x.size, f"{name} must be nonempty")
    return x

def checked(value, shape, name):
    x = np.asarray(value, dtype=float)
    require(x.shape == shape, f"{name} returned shape {x.shape}, expected {shape}")
    require(np.isfinite(x).all(), f"{name} returned nonfinite values", FloatingPointError)
    return x
