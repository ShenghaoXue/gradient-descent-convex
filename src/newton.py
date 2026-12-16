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
        """Solve H_t p_t = -grad_t and set x_next = x_t + p_t.

        Evaluate both H_t = ∇²f(x_t) and grad_t = ∇f(x_t) at the current point.
        A singular Hessian stops the run. The objective may increase.
        """
        configuration(self)
        x0 = initial_point(x0)
        if x0.ndim != 1:
            raise ValueError('Newton requires vector iterates')
        run = Run(self, fun, grad, x0)
        try:
            run.initialize()
            run.record()
            while norm(run.grad) > self.tol and run.nit < self.max_iter:
                x_t, grad_t = run.x, run.grad
                run.nhev += 1
                H_t = finite_array(hess(x_t), (x_t.size, x_t.size), 'Hessian')
                try:
                    p_t = np.linalg.solve(H_t, -grad_t)
                    finite_array(p_t, x_t.shape, 'Newton direction')
                except np.linalg.LinAlgError:
                    return run.finish('singular_hessian', 'Hessian solve failed; no fallback or regularization was applied.')
                x_next = x_t + p_t
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), 1.0)
                run.record()
            if norm(run.grad) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
