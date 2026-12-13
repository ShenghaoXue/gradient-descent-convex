"""Subgradient descent; objective values need not decrease each iteration."""
from dataclasses import dataclass
from .validation import configuration, initial_point, Run, norm, NonFiniteError, step_value


@dataclass
class SubgradientDescent:
    step_size: object = .01
    max_iter: int = 1000
    tol: float = 0.
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, subgrad, x0):
        configuration(self)
        run = Run(self, fun, subgrad, initial_point(x0))
        try:
            run.initialize()
            run.record()
            while norm(run.g) > self.tol and run.nit < self.max_iter:
                alpha = step_value(self.step_size, run.nit, run.x, run.value, run.g)
                x = run.x-alpha*run.g
                value, g = run.f(x), run.gradient(x)
                run.accept(x, value, g, alpha)
                run.record()
            if norm(run.g) <= self.tol:
                return run.finish('stationary', 'Selected subgradient norm reached tolerance; no smooth-gradient criterion was used.')
            return run.finish('max_iter', 'Maximum update budget reached; nonsmooth loss need not decrease monotonically.')
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))
