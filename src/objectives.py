"""Vectorized losses and analytic derivatives, with no intercept."""
import numpy as np
from .validation import array, positive, require

def _data(X, y, binary=False):
    X, y = array(X, "X"), array(y, "y")
    require(X.ndim == 2 and y.shape == (len(X),), "X must be a matrix and y a matching vector")
    require(not binary or np.all(np.abs(y) == 1), "binary labels must be -1 or +1")
    return X.copy(), y.copy()

def _weight(w, X):
    w = np.asarray(w, dtype=float)
    require(w.shape == (X.shape[1],), "weight vector has the wrong shape")
    return w

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))

class Quadratic:
    def __init__(self, A, b, constant=0.0):
        self.A, self.b = _data(A, b)
        require(self.A.shape[1] == len(self.b) and np.allclose(self.A, self.A.T), "A must be square and symmetric")
        require(np.isfinite(constant), "constant must be finite")
        self.constant = float(constant)

    def fun(self, x):
        x = _weight(x, self.A)
        return float(0.5 * x @ self.A @ x - self.b @ x + self.constant)

    def grad(self, x):
        return self.A @ _weight(x, self.A) - self.b

    def hess(self, x):
        _weight(x, self.A)
        return self.A.copy()

class _Regression:
    binary = False
    def __init__(self, X, y, l2=0.0):
        self.X, self.y = _data(X, y, self.binary)
        self.l2 = positive(l2, "l2", allow_zero=True)

class LeastSquares(_Regression):
    def fun(self, w):
        w = _weight(w, self.X)
        return float(.5 * np.mean((self.X @ w - self.y)**2) + .5 * self.l2 * (w @ w))

    def grad(self, w):
        w = _weight(w, self.X)
        return self.X.T @ (self.X @ w - self.y) / len(self.y) + self.l2 * w

    def hess(self, w):
        w = _weight(w, self.X)
        return self.X.T @ self.X / len(self.y) + self.l2 * np.eye(len(w))

def _margin(X, y, w):
    w = _weight(w, X)
    return w, y * (X @ w)

class LogisticRegression(_Regression):
    binary = True
    def fun(self, w):
        w, margin = _margin(self.X, self.y, w)
        return float(np.mean(np.logaddexp(0, -margin)) + .5 * self.l2 * (w @ w))

    def grad(self, w):
        w, margin = _margin(self.X, self.y, w)
        return -(self.X.T @ (self.y * sigmoid(-margin))) / len(self.y) + self.l2 * w

    def hess(self, w):
        w, margin = _margin(self.X, self.y, w)
        weights = sigmoid(margin) * sigmoid(-margin)
        return (self.X.T * weights) @ self.X / len(self.y) + self.l2 * np.eye(len(w))

class HingeSVM:
    def __init__(self, X, y, penalty=1.0, reduction="sum"):
        self.X, self.y = _data(X, y, binary=True)
        self.penalty = positive(penalty, "penalty", allow_zero=True)
        require(reduction in ("sum", "mean"), "reduction must be 'sum' or 'mean'")
        self.reduction, self.scale = reduction, self.penalty / (len(self.y) if reduction == "mean" else 1)

    def fun(self, w):
        w, margin = _margin(self.X, self.y, w)
        return float(.5 * w @ w + self.scale * np.maximum(0, 1 - margin).sum())

    def subgrad(self, w):
        w, margin = _margin(self.X, self.y, w)
        return w - self.scale * (self.X.T @ (self.y * (margin < 1)))

def classification_error(X, y, w):
    X, y = np.asarray(X), np.asarray(y)
    require(X.ndim == 2 and len(X) and y.shape == (len(X),) and np.all(np.abs(y) == 1), "invalid binary data")
    _, margin = _margin(X, y, w)
    require(np.isfinite(margin).all(), "classification scores must be finite")
    return float(np.mean(margin <= 0))  # A tie is an error for either label.
