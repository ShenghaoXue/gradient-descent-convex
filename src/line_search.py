"""Armijo backtracking along a descent direction."""
import numpy as np


class LineSearchError(RuntimeError):
    """A finite acceptable step could not be found within the search budget."""


def _parameter(name, value, alias, old_value, default):
    if value is not None and old_value is not None:
        raise TypeError(f"specify only one of {name} and {alias}")
    if old_value is not None:
        return old_value
    return default if value is None else value


def armijo_backtracking(fun, x, p, g, *, f0=None, mu0=None, beta=None, gamma=None,
                        max_backtracks=170, min_step=1e-16,
                        initial_step=None, shrink=None, c=None):
    """Find mu with f(x + mu*p) <= f(x) + gamma*mu*(g.T @ p).

    By default, each search starts at mu0=1 and multiplies mu by beta=0.8
    on rejection. With gamma=0.5, the objective must decrease by at least
    half the amount predicted by the linear approximation.
    The older names initial_step, shrink and c are aliases for mu0, beta and
    gamma. The gradient g and optional value f0 are evaluated at x.

    Gradient descent uses p = -g and stops before the search at a stationary
    point. max_backtracks counts reductions after the first trial, and
    min_step limits how small a step may be tested.
    """
    mu0 = _parameter("mu0", mu0, "initial_step", initial_step, 1.0)
    beta = _parameter("beta", beta, "shrink", shrink, 0.8)
    gamma = _parameter("gamma", gamma, "c", c, 0.5)
    if not (np.isfinite(mu0) and np.isfinite(min_step) and 0 < min_step <= mu0):
        raise ValueError("require 0 < min_step <= mu0, both finite")
    if not (0 < beta < 1 and 0 < gamma < 1):
        raise ValueError("beta and gamma must be in (0, 1)")
    if isinstance(max_backtracks, bool) or not isinstance(max_backtracks, (int, np.integer)) or max_backtracks < 0:
        raise ValueError("max_backtracks must be a nonnegative integer")
    x, p, g = (np.asarray(a, dtype=float) for a in (x, p, g))
    if x.shape != p.shape or x.shape != g.shape or not all(np.all(np.isfinite(a)) for a in (x, p, g)):
        raise ValueError("x, p and g must have matching shapes and finite values")
    grad_dot_p = float(np.vdot(g, p))
    if not np.isfinite(grad_dot_p) or grad_dot_p >= 0:
        raise ValueError("Armijo requires a strictly descending direction")
    f_x = float(fun(x)) if f0 is None else float(f0)
    if not np.isfinite(f_x):
        raise ValueError("initial objective must be finite")

    mu = float(mu0)
    for _ in range(max_backtracks + 1):
        if mu < min_step:
            break
        with np.errstate(over="ignore", invalid="ignore"):
            x_trial = x + mu * p
            try:
                f_trial = float(fun(x_trial)) if np.all(np.isfinite(x_trial)) else np.inf
            except (OverflowError, FloatingPointError):
                f_trial = np.inf
        if np.isfinite(f_trial) and f_trial <= f_x + gamma * mu * grad_dot_p:
            return mu
        mu *= beta
    raise LineSearchError("Armijo search exhausted its reductions or minimum step")
