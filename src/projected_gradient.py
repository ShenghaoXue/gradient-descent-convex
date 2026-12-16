"""Projected gradient descent (Lectures 17–18, §2 and Lecture 27, §§5–7)."""
from collections.abc import Callable
from dataclasses import dataclass
import numpy as np
from .validation import configuration, initial_point, Run, norm, NonFiniteError, step_value, finite_array


@dataclass
class ProjectedGradientDescent:
    step_size: object = .01
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0, *, project: Callable[[np.ndarray], np.ndarray], convex=True):
        """Minimize ``fun`` using projected gradient descent.

        Start at the feasible point Π_Ω(x0). At iteration t, take a gradient
        step y_next = x_t - mu_t * grad_t, then set x_next = Π_Ω(y_next).
        The stopping test is ||x_t - x_next|| / mu_t <= tol, using the
        Frobenius norm for matrices.

        Parameters
        ----------
        project : callable
            Select a closest feasible point Π_Ω(y). See projections.py.
        convex : bool
            For nonconvex Ω, pass False to report a projected fixed point
            without a global optimality guarantee.
        """
        configuration(self)
        x0 = initial_point(x0)
        x0 = finite_array(project(x0), x0.shape, 'projection')
        run = Run(self, fun, grad, x0)
        try:
            run.initialize()
            while True:
                t, x_t, grad_t = run.nit, run.x, run.grad
                mu_t = step_value(self.step_size, t, x_t, run.value, grad_t)
                y_next = x_t - mu_t * grad_t
                finite_array(y_next, x_t.shape, 'gradient step')
                x_next = finite_array(project(y_next), x_t.shape, 'projection')

                # This diagnostic belongs to x_t, including the final iterate.
                run.projected = norm(x_t - x_next) / mu_t
                run.record()
                if run.projected <= self.tol:
                    status = 'converged' if convex else 'stationary'
                    return run.finish(status, 'Projected-gradient mapping reached tolerance.' if convex else
                                      'Nonconvex projected fixed-point residual reached tolerance; no global guarantee.')
                if t >= self.max_iter:
                    return run.finish('max_iter', 'Maximum update budget reached; stopping metric is the projected-gradient mapping.')
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), mu_t)
                run.projected = None
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
