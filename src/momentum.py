"""Heavy ball evaluates the gradient at x. Nesterov evaluates it at y."""
from dataclasses import dataclass
from ._run import minimize
from .validation import require

@dataclass
class _Momentum:
    step_size: object = 0.01
    momentum: float = 0.9
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        require(0 <= self.momentum < 1, "momentum must be in [0, 1)")
        return minimize(self, fun, grad, x0, self._update)

class HeavyBall(_Momentum):
    def _update(self, run, x, grad):
        alpha = run.step()
        return x + self.momentum * (x - run.previous) - alpha * grad, alpha

class Nesterov(_Momentum):
    def _update(self, run, x, grad):
        y = x + self.momentum * (x - run.previous)
        grad_y = run.derivative(y)
        alpha = run.step(at=y, grad=grad_y)
        return y - alpha * grad_y, alpha
