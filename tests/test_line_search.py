import numpy as np
import pytest
from gradient_descent_convex.line_search import (
    armijo_backtracking, exact_quadratic_step, LineSearchError,
)
from gradient_descent_convex.step_sizes import polyak_step, fixed_horizon_step


def test_armijo_acceptance_and_reset():
    fun = lambda x: float(x @ x)
    x = np.array([2., 1.])
    g, p = 2 * x, -2 * x
    alpha = armijo_backtracking(fun, x, p, g, initial_step=2, c=0.2)
    assert fun(x + alpha * p) <= fun(x) + 0.2 * alpha * (g @ p)
    assert alpha == armijo_backtracking(fun, x, p, g, initial_step=2, c=0.2)


@pytest.mark.parametrize("kwargs", [{"shrink": 1}, {"c": 0}, {"min_step": 2},
                                           {"max_backtracks": -1}, {"initial_step": np.inf}])
def test_armijo_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        armijo_backtracking(lambda x: float(x @ x), np.ones(1), -np.ones(1), np.ones(1), **kwargs)


def test_armijo_invalid_direction_and_exhaustion():
    with pytest.raises(ValueError, match="descending"):
        armijo_backtracking(lambda x: float(x @ x), np.ones(1), np.ones(1), np.ones(1))
    with pytest.raises(LineSearchError):
        armijo_backtracking(lambda x: float(x @ x), np.ones(1), -2*np.ones(1), 2*np.ones(1), initial_step=10, max_backtracks=0)
    with pytest.raises(LineSearchError):
        armijo_backtracking(lambda x: np.inf, np.ones(1), -np.ones(1), np.ones(1), f0=1, max_backtracks=2)


def test_exact_step_minimizes_line_and_can_be_signed():
    A = np.diag([2., 5.])
    x = np.array([3., 2.])
    g, p = A @ x, np.array([1., 4.])
    alpha = exact_quadratic_step(g, p, A)
    assert alpha < 0
    assert p @ (A @ (x + alpha * p)) == pytest.approx(0, abs=1e-12)
    assert exact_quadratic_step(g, p, lambda v: A @ v) == pytest.approx(alpha)
    with pytest.raises(ValueError, match="curvature"):
        exact_quadratic_step(g, p, -A)
    with pytest.raises(ValueError):
        exact_quadratic_step(g, np.zeros(2), A)


def test_polyak_and_lipschitz_rules():
    assert polyak_step(4, [4], 0) == pytest.approx(0.25)
    assert polyak_step(0, [0], 0) == 0
    with pytest.raises(ValueError):
        polyak_step(1, [0], 0)
    with pytest.raises(ValueError):
        polyak_step(0, [1], 1)
    assert fixed_horizon_step(2, 4, 100) == pytest.approx(0.05)
    for args in [(0, 1, 2), (1, 0, 2), (1, 1, 0), (1, 1, 1.5)]:
        with pytest.raises(ValueError):
            fixed_horizon_step(*args)
