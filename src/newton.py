from dataclasses import dataclass
import numpy as np
from .gradient_descent import LineSearchOptions, minimize
from .validation import checked, require

@dataclass
class Newton(LineSearchOptions):
    step_size: object = 1.
    max_iter: int = 100

    def minimize(self, fun, grad, x0, *, hess):
        require(np.ndim(x0) == 1, "Newton requires vector iterates")

        def update(run, x, grad):
            run.nhev += 1
            H = checked(hess(x), (x.size, x.size), "Hessian")
            try:
                direction = np.linalg.solve(H, -grad)
            except np.linalg.LinAlgError:
                return run.finish("singular_hessian", "Hessian solve failed.")
            if self.line_search is not None and grad @ direction >= 0:
                return run.finish("invalid_curvature", "Newton direction is not a descent direction.")
            alpha = run.step(direction)
            return x + alpha * direction, alpha

        return minimize(self, fun, grad, x0, update)
