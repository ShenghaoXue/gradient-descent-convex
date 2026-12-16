"""Objectives and derivatives for models without an intercept."""
import numpy as np


def _data(X, y, binary=False):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (len(X),) or min(X.shape) == 0:
        raise ValueError("X must be a nonempty matrix and y a matching vector")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("data must be finite")
    if binary and not np.all(np.isin(y, [-1, 1])):
        raise ValueError("binary labels must be -1 or +1")
    return X.copy(), y.copy()


def _weight(w, dimension):
    w = np.asarray(w, dtype=float)
    if w.shape != (dimension,):
        raise ValueError("weight vector has the wrong shape")
    return w


def _penalty(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError("regularization/penalty must be finite and nonnegative")
    return float(value)


def sigmoid(z):
    """Compute the sigmoid without overflow."""
    z = np.asarray(z, dtype=float)
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))


class Quadratic:
    """Quadratic with symmetric Hessian A and linear coefficients -b."""
    def __init__(self, A, b, constant=0.0):
        self.A, self.b = _data(A, b)
        if self.A.shape[0] != self.A.shape[1] or not np.allclose(self.A, self.A.T):
            raise ValueError("A must be square and symmetric")
        if not np.isfinite(constant):
            raise ValueError("constant must be finite")
        self.constant = float(constant)

    def fun(self, x):
        x = _weight(x, self.b.size)
        return float(0.5 * x @ self.A @ x - self.b @ x + self.constant)

    def grad(self, x):
        return self.A @ _weight(x, self.b.size) - self.b

    def hess(self, x):
        _weight(x, self.b.size)
        return self.A.copy()


class LeastSquares:
    """Half the mean squared error with optional L2 regularization."""
    def __init__(self, X, y, l2=0.0):
        self.X, self.y = _data(X, y)
        self.l2 = _penalty(l2)

    def fun(self, w):
        w = _weight(w, self.X.shape[1])
        residual = self.X @ w - self.y
        return float(0.5 * np.mean(residual**2) + 0.5 * self.l2 * (w @ w))

    def grad(self, w):
        w = _weight(w, self.X.shape[1])
        return self.X.T @ (self.X @ w - self.y) / len(self.y) + self.l2 * w

    def hess(self, w):
        _weight(w, self.X.shape[1])
        return self.X.T @ self.X / len(self.y) + self.l2 * np.eye(self.X.shape[1])


class LogisticRegression:
    """Mean logistic loss for ±1 labels with optional L2 regularization."""
    def __init__(self, X, y, l2=0.0):
        self.X, self.y = _data(X, y, binary=True)
        self.l2 = _penalty(l2)

    def fun(self, w):
        w = _weight(w, self.X.shape[1])
        return float(np.mean(np.logaddexp(0, -self.y * (self.X @ w))) + 0.5 * self.l2 * (w @ w))

    def grad(self, w):
        w = _weight(w, self.X.shape[1])
        return -(self.X.T @ (self.y * sigmoid(-self.y * (self.X @ w)))) / len(self.y) + self.l2 * w

    def hess(self, w):
        w = _weight(w, self.X.shape[1])
        margins = self.y * (self.X @ w)
        weights = sigmoid(margins) * sigmoid(-margins)
        return (self.X.T * weights) @ self.X / len(self.y) + self.l2 * np.eye(self.X.shape[1])


class HingeSVM:
    """L2-regularized SVM with summed or averaged hinge loss for ±1 labels.

    Samples at margin one contribute zero to the hinge subgradient.
    """
    def __init__(self, X, y, penalty=1.0, reduction="sum"):
        self.X, self.y = _data(X, y, binary=True)
        self.penalty = _penalty(penalty)
        if reduction not in ("sum", "mean"):
            raise ValueError("reduction must be 'sum' or 'mean'")
        self.reduction = reduction
        self.scale = self.penalty / (len(self.y) if reduction == "mean" else 1)

    def fun(self, w):
        w = _weight(w, self.X.shape[1])
        return float(0.5 * w @ w + self.scale * np.maximum(0, 1 - self.y * (self.X @ w)).sum())

    def subgrad(self, w):
        w = _weight(w, self.X.shape[1])
        active = self.y * (self.X @ w) < 1
        return w - self.scale * (self.X.T @ (self.y * active))


def classification_error(X, y, w):
    """Return the misclassification rate, counting zero scores as errors."""
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or not len(y) or not np.all(np.isin(y, [-1, 1])):
        raise ValueError("require nonempty X and matching +/-1 labels")
    scores = X @ _weight(w, X.shape[1])
    if not np.all(np.isfinite(scores)):
        raise ValueError("classification scores must be finite")
    return float(np.mean(np.sign(scores) != y))
