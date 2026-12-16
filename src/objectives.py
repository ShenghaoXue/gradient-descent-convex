"""Vectorized objectives with matching analytic derivatives and no intercept."""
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
    """Stable sigmoid, including margins whose direct exponential overflows."""
    z = np.asarray(z, dtype=float)
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))


class Quadratic:
    """f(x) = 0.5 x.T A x - b.T x + constant, for symmetric A."""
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
    """Mean half squared residual plus l2/2 * ||w||² (all weights penalized)."""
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
    """Mean log(1+exp(-y Xw)) plus l2/2 * ||w||²; labels are +/-1."""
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
    """L2-regularized hinge objective: 0.5 ||w||² + penalty * sum(max(0,1-y Xw)).

    reduction='mean' divides the hinge term by N and changes the objective.
    At margin exactly 1, the inactive branch (zero hinge subgradient) is chosen.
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
    """Fraction sign(Xw) != y. A zero score counts as an error for either label."""
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or not len(y) or not np.all(np.isin(y, [-1, 1])):
        raise ValueError("require nonempty X and matching +/-1 labels")
    scores = X @ _weight(w, X.shape[1])
    if not np.all(np.isfinite(scores)):
        raise ValueError("classification scores must be finite")
    return float(np.mean(np.sign(scores) != y))
