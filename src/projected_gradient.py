"""Projected GD for convex sets and explicitly labeled nonconvex experiments."""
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

        Stop on ||x - project(x - alpha * grad)|| / alpha, including matrix iterates.
        The initial point is projected onto the feasible set. For nonconvex
        sets a small mapping is a fixed-point criterion, not global optimality.

        Parameters
        ----------
        project : callable
            Projection operator mapping an array onto the feasible set.
            See projections.py for built-in projection operators.
        """
        configuration(self)
        x = initial_point(x0)
        x = finite_array(project(x), x.shape, 'projection')
        run = Run(self, fun, grad, x)
        try:
            run.initialize()
            while True:
                alpha = step_value(self.step_size, run.nit, run.x, run.value, run.grad)
                x_next = project(run.x - alpha * run.grad)
                x_next = finite_array(x_next, run.x.shape, 'projection')
                run.projected = norm(run.x - x_next) / alpha
                run.record()
                if run.projected <= self.tol:
                    status = 'converged' if convex else 'stationary'
                    return run.finish(status, 'Projected-gradient mapping reached tolerance.' if convex else
                                      'Nonconvex projected fixed-point residual reached tolerance; no global guarantee.')
                if run.nit >= self.max_iter:
                    return run.finish('max_iter', 'Maximum update budget reached; stopping metric is the projected-gradient mapping.')
                run.accept(x_next, run.f(x_next), run.eval_grad(x_next), alpha)
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
