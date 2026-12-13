"""Heavy-ball momentum and the course's lookahead-gradient Nesterov update."""
from dataclasses import dataclass
from .validation import configuration, initial_point, Run, norm, NonFiniteError, step_value


def _minimize(solver, fun, grad, x0, lookahead):
    configuration(solver)
    run = Run(solver, fun, grad, initial_point(x0))
    previous = run.x.copy()
    try:
        run.initialize()
        run.record()
        while norm(run.g) > solver.tol and run.nit < solver.max_iter:
            z = run.x + solver.momentum*(run.x-previous)
            if lookahead:
                gz = run.gradient(z)
                # Callable schedules receive the point where the gradient is taken.
                fz = run.f(z) if callable(solver.step_size) else run.value
                alpha = step_value(solver.step_size, run.nit, z, fz, gz)
                x = z-alpha*gz
            else:
                alpha = step_value(solver.step_size, run.nit, run.x, run.value, run.g)
                x = z-alpha*run.g
            value, g = run.f(x), run.gradient(x)
            previous = run.x.copy()
            run.accept(x, value, g, alpha)
            run.record()
        if norm(run.g) <= solver.tol:
            return run.finish('converged', 'Gradient norm reached tolerance.')
        return run.finish('max_iter', 'Maximum update budget reached.')
    except (NonFiniteError, OverflowError) as exc:
        return run.finish('nonfinite', str(exc))


@dataclass
class HeavyBall:
    step_size: object = .01
    momentum: float = .9
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        return _minimize(self, fun, grad, x0, lookahead=False)


@dataclass
class Nesterov:
    step_size: object = .01
    momentum: float = .9
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        return _minimize(self, fun, grad, x0, lookahead=True)
