"""Heavy-ball momentum and the lookahead-gradient Nesterov update."""
from dataclasses import dataclass
from .validation import configuration, initial_point, Run, norm, NonFiniteError, step_value


def _minimize(solver, fun, grad, x0, lookahead):
    configuration(solver)
    run = Run(solver, fun, grad, initial_point(x0))
    previous = run.x.copy()
    try:
        run.initialize()
        run.record()
        while norm(run.grad) > solver.tol and run.nit < solver.max_iter:
            y = run.x + solver.momentum * (run.x - previous)
            if lookahead:
                grad_y = run.eval_grad(y)
                # Callable schedules receive the point where the gradient is taken.
                value_y = run.f(y) if callable(solver.step_size) else run.value
                alpha = step_value(solver.step_size, run.nit, y, value_y, grad_y)
                x_next = y - alpha * grad_y
            else:
                alpha = step_value(solver.step_size, run.nit, run.x, run.value, run.grad)
                x_next = y - alpha * run.grad
            previous = run.x.copy()
            run.accept(x_next, run.f(x_next), run.eval_grad(x_next), alpha)
            run.record()
        if norm(run.grad) <= solver.tol:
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
