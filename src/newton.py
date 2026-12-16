"""Full Newton with explicit numerical failure reporting."""
from dataclasses import dataclass
import numpy as np
from .validation import configuration, initial_point, Run, norm, NonFiniteError, finite_array


@dataclass(kw_only=True)
class Newton:
    max_iter: int = 100
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0, *, hess):
        """Solve H p = -g and take the full step x_next = x + p.

        A singular Hessian stops the run. The objective may increase.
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
                    finite_array(direction, run.x.shape, 'Newton direction')
                except np.linalg.LinAlgError:
                    return run.finish('singular_hessian', 'Hessian solve failed; no fallback or regularization was applied.')
                x_next = run.x + direction
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), 1.0)
                run.record()
            if norm(run.grad) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
