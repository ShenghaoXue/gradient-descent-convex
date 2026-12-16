"""Shared validation and bookkeeping, without a solver inheritance hierarchy."""
from time import perf_counter
import numbers
import numpy as np
from .line_search import armijo_backtracking
from .results import IterationRecord, OptimizeResult


class NonFiniteError(FloatingPointError):
    """An objective, derivative, or accepted iterate is not finite."""


def initial_point(x0):
    x = np.array(x0, dtype=float, copy=True)
    if x.ndim == 0 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a nonempty finite array")
    return x


def positive_scalar(value, name, *, allow_zero=False):
    if not np.isscalar(value) or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")


def configuration(solver):
    for name in ('max_iter', 'record_every'):
        value = getattr(solver, name)
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < (0 if name == 'max_iter' else 1):
            raise ValueError(f"{name} must be an integer >= {0 if name == 'max_iter' else 1}")
    positive_scalar(solver.tol, 'tol', allow_zero=True)
    if hasattr(solver, 'step_size') and not callable(solver.step_size):
        positive_scalar(solver.step_size, 'step_size')
    if hasattr(solver, 'momentum'):
        if not np.isfinite(solver.momentum) or not 0 <= solver.momentum < 1:
            raise ValueError('momentum must be in [0, 1)')


def step_value(rule, iteration, x, value, grad):
    step = rule(iteration, x, value, grad) if callable(rule) else rule
    positive_scalar(step, 'step_size')
    return float(step)


def norm(x):
    return float(np.linalg.norm(np.ravel(x)))


def inner(x, y):
    return float(np.vdot(x, y).real)


def finite_array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape:
        raise ValueError(f'{name} returned shape {result.shape}, expected {shape}')
    if not np.all(np.isfinite(result)):
        raise NonFiniteError(f'{name} returned nonfinite values')
    return result


class Run:
    """Record accepted updates; optional averages use x0 through x_(nit-1).

    ``iterates`` stores only the points recorded in ``history``. Evaluation
    counters include rejected line-search trials and stopping diagnostics.
    """
    def __init__(self, solver, fun, grad, x):
        self.solver, self.fun, self._grad_fn = solver, fun, grad
        self.start = perf_counter()
        self.nfev = self.njev = self.nhev = self.nmatvec = 0
        self.x = x.copy()
        self.value = float('nan')
        self.grad = np.full_like(x, np.nan)
        self.nit = 0
        self.step = 0.
        self.residual = self.projected = None
        self.history = []
        self.iterates = [] if solver.store_iterates else None
        self.best_x = x.copy()
        self.best_fun = float('inf')
        self.total = np.zeros_like(x) if solver.average else None

    def f(self, x):
        self.nfev += 1
        value = float(self.fun(x))
        if not np.isfinite(value):
            raise NonFiniteError('objective returned a nonfinite value')
        return value

    def trial_f(self, x):
        """Count a trial but let a line search reject nonfinite domain values."""
        self.nfev += 1
        try:
            return float(self.fun(x))
        except (OverflowError, NonFiniteError):
            return float("inf")

    def eval_grad(self, x):
        self.njev += 1
        return finite_array(self._grad_fn(x), x.shape, 'gradient')

    def initialize(self):
        self.value = self.f(self.x)
        self.grad = self.eval_grad(self.x)
        self.best_fun = self.value

    def accept(self, x, value, grad, step):
        checked = finite_array(x, self.x.shape, 'iterate').copy()
        grad = finite_array(grad, self.x.shape, 'gradient')
        if not np.isfinite(value):
            raise NonFiniteError('objective became nonfinite')
        if self.total is not None:
            self.total += self.x
        self.x = checked
        self.value, self.grad, self.step = float(value), grad.copy(), float(step)
        self.nit += 1
        if value < self.best_fun:
            self.best_fun, self.best_x = value, x.copy()

    def record(self, force=False):
        if not force and self.nit % self.solver.record_every:
            return
        entry = IterationRecord(self.nit, self.value, norm(self.grad), self.step,
                                perf_counter()-self.start, self.residual, self.projected)
        if self.history and self.history[-1].iteration == self.nit:
            self.history[-1] = entry
            if self.iterates is not None:
                self.iterates[-1] = self.x.copy()
        else:
            self.history.append(entry)
            if self.iterates is not None:
                self.iterates.append(self.x.copy())

    def finish(self, status, message):
        self.record(force=True)
        return OptimizeResult(
            x=self.x.copy(), fun=self.value, nit=self.nit,
            success=status in ('converged', 'stationary'), status=status,
            message=message, elapsed_time=perf_counter()-self.start,
            nfev=self.nfev, njev=self.njev, nhev=self.nhev, nmatvec=self.nmatvec,
            history=self.history, iterates=self.iterates,
            best_x=self.best_x.copy(), best_fun=self.best_fun,
            average_x=None if self.total is None else (self.total/self.nit if self.nit else self.x.copy()))


def select_step(solver, run, *, direction=None):
    """Use the negative gradient for GD line searches or a supplied Newton direction."""
    if solver.line_search is None:
        return step_value(solver.step_size, run.nit, run.x, run.value, run.grad)
    if direction is None:
        direction = -run.grad
    if solver.line_search == 'armijo':
        return armijo_backtracking(run.trial_f, run.x, direction, run.grad,
                                   f0=run.value, **solver.line_search_options)
    if callable(solver.line_search):
        alpha = solver.line_search(run.trial_f, run.x, direction, run.grad, run.value)
        positive_scalar(alpha, 'line-search step')
        return float(alpha)
    raise ValueError("line_search must be None, 'armijo', or callable")
