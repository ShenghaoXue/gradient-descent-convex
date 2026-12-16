"""Per-solve counters and diagnostics. Only accepted steps contribute to the average."""
from time import perf_counter
import numpy as np
from .results import IterationRecord, OptimizeResult
from .validation import array, checked, integer, positive, require
from .line_search import LineSearchError, armijo_backtracking

class Run:
    def __init__(self, solver, x0, fun=None, gradient=None):
        require(integer(solver.max_iter) and solver.max_iter >= 0, "max_iter must be a nonnegative integer")
        require(integer(solver.record_every) and solver.record_every > 0, "record_every must be a positive integer")
        positive(solver.tol, "tol", allow_zero=True)
        self.solver, self.fun, self.gradient = solver, fun, gradient
        self.x = array(x0).copy()
        require(self.x.ndim, "x0 must be an array")
        self.start, self.value, self.grad_norm = perf_counter(), np.nan, np.nan
        self.nit = self.alpha = self.nfev = self.njev = self.nhev = self.nmatvec = 0
        self.best_fun, self.best_x = np.inf, self.x
        self.total = np.zeros_like(self.x) if solver.average else None
        self.history, self.iterates = [], [] if solver.store_iterates else None
        self.projected = self.residual = None

    def accept(self, x, value, grad, alpha):
        if alpha is not None:
            if self.total is not None:
                self.total += self.x
            self.nit, self.alpha = self.nit + 1, alpha
        self.previous, self.x, self.value, self.grad = self.x, x, value, grad
        self.grad_norm = float(np.linalg.norm(grad))
        if value < self.best_fun:
            self.best_fun, self.best_x = value, x

    def record(self, final=False):
        if (not final and self.nit % self.solver.record_every) or (self.history and self.history[-1].iteration == self.nit):
            return
        self.history.append(IterationRecord(self.nit, self.value, self.grad_norm, self.alpha,
                                            perf_counter() - self.start, self.residual, self.projected))
        if self.iterates is not None:
            self.iterates.append(self.x.copy())

    def finish(self, status="max_iter", message="Maximum update budget reached."):
        self.record(final=True)
        average = None if self.total is None else (self.total / self.nit if self.nit else self.x.copy())
        return OptimizeResult(self.x, self.value, self.nit, status in ("converged", "stationary"),
                              status, message, perf_counter() - self.start, self.nfev, self.njev,
                              self.nhev, self.nmatvec, self.history, self.iterates, self.best_x.copy(), self.best_fun, average)

    def trial(self, x, *, required=False):
        self.nfev += 1
        try:
            self.last_value = float(self.fun(x))
        except (FloatingPointError, OverflowError):
            self.last_value = np.inf
        require(not required or np.isfinite(self.last_value), "Nonfinite objective", FloatingPointError)
        return self.last_value

    def derivative(self, x):
        self.njev += 1
        return checked(self.gradient(x), x.shape, "gradient")

    def step(self, direction=None, *, at=None, grad=None):
        if self.search is None:
            if not callable(self.rule):
                return self.rule
            args = (self.x, self.value, self.grad) if at is None else (at, self.trial(at, required=True), grad)
            return positive(self.rule(self.nit, *args), "step_size")
        args = self.trial, self.x, (-self.grad if direction is None else direction), self.grad
        if self.search == "armijo":
            return armijo_backtracking(*args, f0=self.value, **self.solver.line_search_options)
        require(callable(self.search), "line_search must be None, 'armijo', or callable")
        return positive(self.search(*args, self.value), "line-search step")

def minimize(solver, fun, grad, x0, update, *, project=None, success=("converged", "Gradient norm reached tolerance.")):
    run = Run(solver, x0, fun, grad)
    run.rule = solver.step_size if callable(solver.step_size) else positive(solver.step_size, "step_size")
    run.search = getattr(solver, "line_search", None)
    try:
        if project is not None:
            run.x = checked(project(run.x), run.x.shape, "projection").copy()
        run.value = run.trial(run.x, required=True)
        run.accept(run.x, run.value, run.derivative(run.x), None)
        while True:
            if project is not None:
                trial, alpha = update(run, run.x, run.grad)
                x = checked(project(trial), run.x.shape, "projection").copy()
                run.projected = float(np.linalg.norm(run.x - x)) / alpha
            if (run.grad_norm if project is None else run.projected) <= solver.tol:
                return run.finish(*success)
            if run.nit >= solver.max_iter:
                return run.finish()
            run.record()
            if project is None:
                step = update(run, run.x, run.grad)
                if isinstance(step, OptimizeResult):
                    return step
                x, alpha = step
                checked(x, run.x.shape, "iterate")
            # Armijo's last trial is exactly the accepted point.
            value = run.last_value if run.search == "armijo" else run.trial(x, required=True)
            run.accept(x, value, run.derivative(x), alpha)
    except LineSearchError as exc:
        return run.finish("line_search_failed", str(exc))
    except (FloatingPointError, OverflowError) as exc:
        return run.finish("nonfinite", str(exc))
