"""Euclidean gradient descent with optional line search."""
from dataclasses import dataclass, field
from .validation import configuration, initial_point, Run, norm, NonFiniteError, select_step
from .line_search import LineSearchError


@dataclass
class GradientDescent:
    step_size: object = .01
    max_iter: int = 1000
    tol: float = 1e-6
    line_search: object = None
    line_search_options: dict = field(default_factory=dict)
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        configuration(self)
        run = Run(self, fun, grad, initial_point(x0))
        try:
            run.initialize()
            run.record()
            while norm(run.g) > self.tol and run.nit < self.max_iter:
                p = -run.g
                alpha = select_step(self, run, run.x, p, run.g, run.value)
                x = run.x + alpha*p
                value, g = run.f(x), run.gradient(x)
                run.accept(x, value, g, alpha)
                run.record()
            if norm(run.g) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except LineSearchError as exc:
            return run.finish('line_search_failed', str(exc))
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
