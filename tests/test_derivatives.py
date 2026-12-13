import numpy as np
import pytest

from gradient_descent_convex.objectives import (
    Quadratic, LeastSquares, LogisticRegression, HingeSVM,
    sigmoid, classification_error,
)


def finite_gradient(fun, x, eps=1e-6):
    eye = np.eye(len(x)) * eps
    return np.array([(fun(x + e) - fun(x - e)) / (2 * eps) for e in eye])


@pytest.mark.parametrize("kind", ["quadratic", "least_squares", "logistic"])
def test_analytic_gradient_and_hessian(kind):
    rng = np.random.default_rng(38)
    X, y, w = rng.normal(size=(8, 3)), rng.choice([-1, 1], 8), rng.normal(size=3)
    objective = {
        "quadratic": lambda: Quadratic(X.T @ X + np.eye(3), np.ones(3)),
        "least_squares": lambda: LeastSquares(X, y, l2=0.3),
        "logistic": lambda: LogisticRegression(X, y, l2=0.3),
    }[kind]()
    np.testing.assert_allclose(objective.grad(w), finite_gradient(objective.fun, w), atol=1e-8)
    eps = 1e-5
    numerical_hessian = np.column_stack([
        (objective.grad(w + e) - objective.grad(w - e)) / (2 * eps)
        for e in np.eye(3) * eps
    ])
    np.testing.assert_allclose(objective.hess(w), numerical_hessian, atol=1e-8)
    np.testing.assert_allclose(objective.hess(w), objective.hess(w).T, atol=1e-14)


def test_logistic_extreme_margin_stability():
    objective = LogisticRegression([[1.0], [-1.0]], [1, 1], l2=0.1)
    with np.errstate(over="raise", invalid="raise"):
        assert np.isfinite(objective.fun(np.array([1000.0])))
        np.testing.assert_allclose(objective.grad([1000.0]), [100.5])
        np.testing.assert_allclose(objective.hess([1000.0]), [[0.1]])
        np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])


def test_logistic_regularization_matches_all_derivatives():
    base = LogisticRegression(np.eye(2), [1, -1])
    reg = LogisticRegression(np.eye(2), [1, -1], l2=0.4)
    w = np.array([2., -1.])
    assert reg.fun(w) - base.fun(w) == pytest.approx(0.2 * (w @ w))
    np.testing.assert_allclose(reg.grad(w) - base.grad(w), 0.4 * w)
    np.testing.assert_allclose(reg.hess(w) - base.hess(w), 0.4 * np.eye(2))


def test_hinge_active_inactive_and_kink_subgradient():
    objective = HingeSVM(np.eye(3), np.ones(3))
    w = np.array([0.5, 2., 1.])
    np.testing.assert_allclose(objective.subgrad(w), [-0.5, 2, 1])
    assert objective.fun(w) == pytest.approx(3.125)
    rng = np.random.default_rng(2)
    for z in rng.normal(size=(30, 3)):
        assert objective.fun(z) >= objective.fun(w) + objective.subgrad(w) @ (z - w) - 1e-12
    mean = HingeSVM(np.eye(3), np.ones(3), penalty=3, reduction="mean")
    assert mean.fun(w) == pytest.approx(objective.fun(w))
    np.testing.assert_allclose(mean.subgrad(w), objective.subgrad(w))


def test_zero_classification_score_is_an_error():
    assert classification_error(np.eye(2), [1, -1], [0, 0]) == 1
    assert classification_error(np.eye(2), [1, -1], [1, -1]) == 0


@pytest.mark.parametrize("factory", [LeastSquares, LogisticRegression, HingeSVM])
def test_objectives_reject_malformed_data(factory):
    with pytest.raises(ValueError):
        factory(np.zeros((3, 2)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        factory([[np.nan]], [1])


def test_quadratic_rejects_asymmetry_and_logistic_rejects_labels():
    with pytest.raises(ValueError):
        Quadratic([[1, 1], [0, 1]], [0, 0])
    with pytest.raises(ValueError):
        LogisticRegression(np.eye(2), [0, 1])
