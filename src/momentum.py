"""Heavy ball and Nesterov acceleration from Lectures 23–24, sections 2–3.

``step_size`` supplies mu_t and ``momentum`` supplies beta. The first update
in the handout uses t = 1 with x_0 = x_1. As in the course notes (14.2–14.3),
we shift indices to x_{-1} = x_0 so histories and schedules start at t = 0.
"""
from dataclasses import dataclass
from .validation import configuration, initial_point, Run, norm, NonFiniteError, step_value


def _minimize(solver, fun, grad, x0, lookahead):
    configuration(solver)
    run = Run(solver, fun, grad, initial_point(x0))
    beta = solver.momentum
    x_prev = run.x
    try:
        run.initialize()
        run.record()
        while norm(run.grad) > solver.tol and run.nit < solver.max_iter:
            t, x_t, grad_t = run.nit, run.x, run.grad
            if lookahead:
                y_t = x_t + beta * (x_t - x_prev)
                grad_y_t = run.eval_grad(y_t)
                # Only a callable schedule needs the objective at y_t.
                f_y_t = run.f(y_t) if callable(solver.step_size) else None
                mu_t = step_value(solver.step_size, t, y_t, f_y_t, grad_y_t)
                x_next = y_t - mu_t * grad_y_t
            else:
                mu_t = step_value(solver.step_size, t, x_t, run.value, grad_t)
                x_next = x_t - mu_t * grad_t + beta * (x_t - x_prev)
            x_prev = x_t
            run.accept(x_next, run.f(x_next), run.eval_grad(x_next), mu_t)
            run.record()
        if norm(run.grad) <= solver.tol:
            return run.finish('converged', 'Gradient norm reached tolerance.')
        return run.finish('max_iter', 'Maximum update budget reached.')
    except (NonFiniteError, OverflowError) as exc:
        return run.finish('nonfinite', str(exc))


@dataclass
class HeavyBall:
    """Take a gradient step at x_t and add beta times the last displacement."""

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
    """Extrapolate to y_t and take a gradient step from y_t."""

    step_size: object = .01
    momentum: float = .9
    max_iter: int = 1000
    tol: float = 1e-6
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        return _minimize(self, fun, grad, x0, lookahead=True)
