from dataclasses import dataclass, field
import numpy as np
from ._run import Run, minimize
from .validation import array, checked, integer, positive, require

@dataclass
class ConjugateGradient:
    variant: str = "v1"
    max_iter: int = 1000
    tol: float = 1e-8
    rtol: float = 1e-8
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def solve(self, A, b, x0=None, *, dimension=None):
        """Solve Ax = b for SPD A. A callable requires dimension=len(b)."""
        return _solve(self, A, b, x0, dimension)

def conjugate_directions(A, b, directions, x0=None, *, tol=1e-8, max_iter=None,
                         store_iterates=False, record_every=1, check_conjugacy=True):
    D = array(directions, "directions")
    require(D.ndim == 2 and D.shape[1] == np.size(b) and D.any(axis=1).all(), "Expected nonzero direction rows")
    solver = ConjugateGradient("v0", len(D) if max_iter is None else max_iter, tol, 0., store_iterates, record_every)
    return _solve(solver, A, b, x0, None, D, check_conjugacy)

def _solve(solver, A, b, x0, dimension, D=None, check_conjugacy=True):
    require(solver.variant in ("v0", "v1"), "variant must be 'v0' or 'v1'")
    b = array(b, "b")
    run = Run(solver, np.zeros_like(b) if x0 is None else x0)
    require(b.ndim == 1 and run.x.shape == b.shape, "x0 and b must be matching vectors")
    threshold = max(solver.tol, positive(solver.rtol, "rtol", allow_zero=True) * np.linalg.norm(b))
    recursive = solver.variant == "v1"
    if callable(A):
        require(integer(dimension) and dimension == b.size, "dimension must equal len(b)")
    else:
        A = array(A, "A")
        require(A.shape == (b.size, b.size) and np.allclose(A, A.T, rtol=1e-12, atol=1e-14), "A must be symmetric")

    def matvec(v):
        run.nmatvec += 1
        return checked(A(v) if callable(A) else A @ v, b.shape, "matrix-vector product")

    try:
        x, Ax = run.x, matvec(run.x)
        grad = Ax - b
        direction, alpha = -grad, None
        while True:
            value = float(.5 * (x @ Ax) - b @ x)
            require(np.isfinite(value), "Nonfinite quadratic objective", FloatingPointError)
            run.accept(x, value, grad, alpha)
            run.residual = run.grad_norm
            if run.residual <= threshold:
                return run.finish("converged", "Absolute/relative true residual tolerance reached.")
            if D is not None and run.nit == 0:
                products = np.array([matvec(d) for d in D])
                diagonal = np.einsum("ij,ij->i", D, products)
                if np.any(diagonal <= 0):
                    return run.finish("invalid_curvature", "Nonpositive supplied curvature.")
                if check_conjugacy:
                    scaled = (D @ products.T) / np.sqrt(np.outer(diagonal, diagonal))
                    require(np.allclose(scaled, np.eye(len(D)), atol=1e-9, rtol=1e-9), "directions are not A-conjugate")
            if D is not None and run.nit == len(D):
                return run.finish("directions_exhausted", "Supplied directions exhausted.")
            if run.nit == solver.max_iter:
                return run.finish()
            run.record()
            direction, Ad = (direction, matvec(direction)) if D is None else (D[run.nit], products[run.nit])
            curvature = direction @ Ad
            if not 0 < curvature < np.inf:
                return run.finish("invalid_curvature", "CG requires positive search curvature.")
            numerator = grad @ grad if recursive else -(grad @ direction)
            alpha = numerator / curvature
            x = checked(x + alpha * direction, b.shape, "iterate")
            if recursive:
                grad = grad + alpha * Ad
            # v0 always recomputes. In v1 verify convergence and restart on drift.
            if not recursive or np.linalg.norm(grad) <= threshold or run.nit + 1 == solver.max_iter:
                Ax = matvec(x)
                grad = Ax - b
                beta = 0. if recursive else (Ad @ grad) / curvature
            else:
                Ax, beta = grad + b, (grad @ grad) / numerator
            direction = -grad + beta * direction
    except (FloatingPointError, OverflowError) as exc:
        return run.finish("nonfinite", str(exc))

@dataclass
class NonlinearConjugateGradient:
    step_size: object = 1.
    max_iter: int = 1000
    tol: float = 1e-6
    line_search: object = "armijo"
    line_search_options: dict = field(default_factory=dict)
    restart_threshold: float = 1e-12
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        require(0 <= self.restart_threshold < 1, "restart_threshold must be in [0, 1)")
        direction, previous_sq = 0., None

        def update(run, x, grad):
            nonlocal direction, previous_sq
            grad_sq = np.vdot(grad, grad)
            beta = grad_sq / previous_sq if run.nit else 0.
            direction = -grad + beta * direction
            if np.vdot(grad, direction) >= -self.restart_threshold * run.grad_norm * np.linalg.norm(direction):
                direction = -grad
            previous_sq, alpha = grad_sq, run.step(direction)
            return x + alpha * direction, alpha

        return minimize(self, fun, grad, x0, update)
