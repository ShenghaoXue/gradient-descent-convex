from collections.abc import Callable
import numpy as np
from .gradient_descent import FixedStepOptions, gradient_step, minimize

class ProjectedGradientDescent(FixedStepOptions):
    def minimize(self, fun, grad, x0, *, project: Callable[[np.ndarray], np.ndarray], convex=True):
        """Minimize ``fun`` using projected gradient descent.

        Parameters
        ----------
        project : callable
            Projection operator mapping an array onto the feasible set.
            See projections.py for built-in projection operators.
        """
        if not callable(project):
            raise ValueError("project must be callable")
        success = ("converged", "Mapping tolerance met.") if convex else ("stationary", "Fixed point, no global guarantee.")
        return minimize(self, fun, grad, x0, gradient_step, project=project, success=success)
