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
            while norm(run.g) > self.tol and run.nit < self.max_iter:
                run.nhev += 1
                H = finite_array(hess(run.x), (x.size, x.size), 'Hessian')
                try:
                    p = np.linalg.solve(H, -run.g)
                except np.linalg.LinAlgError:
                    return run.finish('singular_hessian', 'Hessian solve failed; no fallback or regularization was applied.')
                if self.line_search is not None and inner(run.g, p) >= 0:
                    return run.finish('invalid_curvature', 'Newton direction is not a descent direction; no fallback was applied.')
                alpha = select_step(self, run, run.x, p, run.g, run.value)
                new_x = run.x+alpha*p
                value, g = run.f(new_x), run.gradient(new_x)
                run.accept(new_x, value, g, alpha)
                run.record()
            if norm(run.g) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except LineSearchError as exc:
            return run.finish('line_search_failed', str(exc))
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
