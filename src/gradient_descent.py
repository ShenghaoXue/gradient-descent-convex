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
        """Use x_next = x_t - mu_t * grad_t (Lectures 7 and 13)."""
        configuration(self)
        run = Run(self, fun, grad, initial_point(x0))
        try:
            run.initialize()
            run.record()
            while norm(run.grad) > self.tol and run.nit < self.max_iter:
                x_t, grad_t = run.x, run.grad
                mu_t = select_step(self, run)
                x_next = x_t - mu_t * grad_t
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), mu_t)
                run.record()
            if norm(run.grad) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except LineSearchError as exc:
            return run.finish('line_search_failed', str(exc))
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
