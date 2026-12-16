from dataclasses import dataclass, field
from ._run import minimize

def gradient_step(run, x, grad):
    alpha = run.step()
    return x - alpha * grad, alpha

@dataclass
class FixedStepOptions:
    step_size: object = 0.01
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

@dataclass
class LineSearchOptions:
    step_size: object = 0.01
    max_iter: int = 1000
    tol: float = 1e-6
    line_search: object = None
    line_search_options: dict = field(default_factory=dict)
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

class GradientDescent(LineSearchOptions):
    def minimize(self, fun, grad, x0):
        return minimize(self, fun, grad, x0, gradient_step)
