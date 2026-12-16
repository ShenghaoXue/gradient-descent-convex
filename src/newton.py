"""Full or damped Newton with explicit numerical failure reporting."""
from dataclasses import dataclass, field
import numpy as np
from .validation import configuration, initial_point, Run, norm, NonFiniteError, select_step, finite_array, inner
from .line_search import LineSearchError


@dataclass
class Newton:
    step_size: object = 1.
    max_iter: int = 100
    tol: float = 1e-6
    line_search: object = None
    line_search_options: dict = field(default_factory=dict)
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0, *, hess):
        """Solve H p=-g without an inverse or hidden regularization/fallback.

        Singular Hessians fail explicitly in every mode. Armijo mode additionally
        rejects non-descent Newton directions; callers may regularize the objective.
        """
        configuration(self)
        x = initial_point(x0)
        if x.ndim != 1:
            raise ValueError('Newton requires vector iterates')
        run = Run(self, fun, grad, x)
        try:
            run.initialize()
            run.record()
            while norm(run.grad) > self.tol and run.nit < self.max_iter:
                run.nhev += 1
                H = finite_array(hess(run.x), (x.size, x.size), 'Hessian')
                try:
                    direction = np.linalg.solve(H, -run.grad)
                except np.linalg.LinAlgError:
                    return run.finish('singular_hessian', 'Hessian solve failed; no fallback or regularization was applied.')
                if self.line_search is not None and inner(run.grad, direction) >= 0:
                    return run.finish('invalid_curvature', 'Newton direction is not a descent direction; no fallback was applied.')
                alpha = select_step(self, run, direction=direction)
                x_next = run.x + alpha * direction
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), alpha)
                run.record()
            if norm(run.grad) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except LineSearchError as exc:
            return run.finish('line_search_failed', str(exc))
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
