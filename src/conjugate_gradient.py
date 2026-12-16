"""Lecture 25. Minimize Phi(x) = 1/2 x.T A x - b.T x for symmetric positive definite A.

The residual r_t = A x_t - b equals the gradient of Phi at x_t. P_t is
the search direction. A suffix "_next" denotes the index t + 1.
"""
from dataclasses import dataclass
import numpy as np
from .validation import (configuration, initial_point, Run, norm, inner,
                         NonFiniteError, finite_array, positive_scalar)


def _operator(A, b, dimension, run):
    if callable(A):
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or dimension != b.size:
            raise ValueError('A callable requires dimension equal to len(b)')
        matvec = A
    else:
        matrix = np.asarray(A, dtype=float)
        if matrix.shape != (b.size, b.size) or not np.all(np.isfinite(matrix)):
            raise ValueError('A must be a finite square matrix matching b')
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14):
            raise ValueError('A must be symmetric positive definite')
        matvec = lambda x: matrix @ x
    def apply(x):
        run.nmatvec += 1
        return finite_array(matvec(x), b.shape, 'matrix-vector product')
    return apply


def _phi(x, Ax, b):
    value = 0.5 * inner(x, Ax) - inner(b, x)
    if not np.isfinite(value):
        raise NonFiniteError('quadratic objective became nonfinite')
    return value


def _initialize(run, matvec, b):
    Ax0 = matvec(run.x)
    r0 = Ax0 - b
    run.grad = r0
    run.value = run.best_fun = _phi(run.x, Ax0, b)
    run.residual = norm(r0)
    run.record()


@dataclass
class ConjugateGradient:
    variant: str = 'v1'
    max_iter: int = 1000
    tol: float = 1e-8
    rtol: float = 1e-8
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def solve(self, A, b, x0=None, *, dimension=None):
        """Solve SPD A x = b until ||Ax - b|| <= max(tol, rtol * ||b||).

        Version 0 evaluates the gradient at each new point. Version 1 uses
        a residual recurrence and checks the true residual before stopping.
        Dense matrices are checked for symmetry and each search direction
        must have positive curvature. A callable requires explicit dimension and
        the caller is responsible for its symmetry and positive definiteness.
        """
        configuration(self)
        positive_scalar(self.rtol, 'rtol', allow_zero=True)
        if self.variant not in ('v0', 'v1'):
            raise ValueError("variant must be 'v0' or 'v1'")
        b = initial_point(b)
        if b.ndim != 1:
            raise ValueError('b must be a vector')
        x0 = np.zeros_like(b) if x0 is None else initial_point(x0)
        if x0.shape != b.shape:
            raise ValueError('x0 and b must have matching shapes')
        run = Run(self, None, None, x0)
        matvec = _operator(A, b, dimension, run)
        threshold = max(self.tol, self.rtol * norm(b))
        try:
            _initialize(run, matvec, b)
            P_t = -run.grad  # P_0 = -r_0
            while run.residual > threshold and run.nit < self.max_iter:
                x_t, r_t = run.x, run.grad
                AP_t = matvec(P_t)
                curvature = inner(P_t, AP_t)
                if not np.isfinite(curvature) or curvature <= 0:
                    return run.finish('invalid_curvature', 'CG requires positive search curvature.')

                # Exact line search. In v1, orthogonality gives -r_t.T P_t = r_t.T r_t.
                if self.variant == 'v0':
                    alpha_t = -inner(r_t, P_t) / curvature
                else:
                    r_t_sq = inner(r_t, r_t)
                    alpha_t = r_t_sq / curvature
                x_next = x_t + alpha_t * P_t

                restart = False
                if self.variant == 'v0':
                    Ax_next = matvec(x_next)
                    r_next = Ax_next - b
                else:
                    r_next = r_t + alpha_t * AP_t
                    Ax_next = r_next + b
                    # Roundoff can make the recursive residual too small.
                    # Verify before recording the final point or restarting.
                    if norm(r_next) <= threshold or run.nit + 1 == self.max_iter:
                        Ax_next = matvec(x_next)
                        r_next = Ax_next - b
                        restart = True

                phi_next = _phi(x_next, Ax_next, b)
                run.accept(x_next, phi_next, r_next, alpha_t)
                run.residual = norm(r_next)
                run.record()
                if run.residual <= threshold or run.nit == self.max_iter:
                    break

                if restart:
                    P_t = -r_next
                    continue
                if self.variant == 'v0':
                    # A is symmetric, so P_t.T A r_next = (A P_t).T r_next.
                    beta_next = inner(AP_t, r_next) / curvature
                else:
                    beta_next = inner(r_next, r_next) / r_t_sq
                P_t = -r_next + beta_next * P_t
            if run.residual <= threshold:
                return run.finish('converged', 'Absolute/relative true residual tolerance reached.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))


def conjugate_directions(A, b, directions, x0=None, *, tol=1e-8,
                         max_iter=None, store_iterates=False, record_every=1,
                         check_conjugacy=True):
    """Minimize Phi along supplied A-conjugate row vectors P_t.

    The line search allows signed alpha_t because P_t can point uphill.
    Incomplete sets minimize over x0 + span(P_0, ..., P_{m-1}). Zero directions and
    non-conjugate direction sets (when checked) are rejected.
    """
    b = initial_point(b)
    if b.ndim != 1:
        raise ValueError('b must be a vector')
    P = np.asarray(directions, dtype=float)
    if P.ndim != 2 or P.shape[1] != b.size or not np.all(np.isfinite(P)):
        raise ValueError('directions must be a finite (number_of_directions, dimension) array')
    if P.shape[0] == 0 or np.any(np.linalg.norm(P, axis=1) == 0):
        raise ValueError('supply at least one nonzero direction')
    solver = ConjugateGradient(max_iter=len(P) if max_iter is None else max_iter,
                               tol=tol, rtol=0., store_iterates=store_iterates,
                               record_every=record_every)
    configuration(solver)
    x0 = np.zeros_like(b) if x0 is None else initial_point(x0)
    if x0.shape != b.shape:
        raise ValueError('x0 and b must have matching shapes')
    run = Run(solver, None, None, x0)
    matvec = _operator(A, b, None, run)
    try:
        _initialize(run, matvec, b)
        if run.residual <= tol:
            return run.finish('converged', 'Gradient norm reached tolerance.')
        AP = np.array([matvec(P_t) for P_t in P])
        gram = P @ AP.T  # Entry (i, j) is P_i.T A P_j.
        curvature = np.diag(gram)
        if not np.all(np.isfinite(curvature)) or np.any(curvature <= 0):
            return run.finish('invalid_curvature', 'Supplied directions require finite positive curvature.')
        if check_conjugacy:
            norms = np.sqrt(curvature)
            scaled = gram / np.outer(norms, norms)
            if not np.allclose(scaled, np.eye(len(P)), atol=1e-9, rtol=1e-9):
                raise ValueError('directions are not A-conjugate')
        for t, P_t in enumerate(P[:solver.max_iter]):
            x_t, r_t = run.x, run.grad
            alpha_t = -inner(r_t, P_t) / curvature[t]
            x_next = x_t + alpha_t * P_t
            Ax_next = matvec(x_next)
            r_next = Ax_next - b
            phi_next = _phi(x_next, Ax_next, b)
            run.accept(x_next, phi_next, r_next, alpha_t)
            run.residual = norm(r_next)
            run.record()
            if run.residual <= tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
        return run.finish('max_iter' if solver.max_iter < len(P) else 'directions_exhausted',
                          'Supplied directions or update budget exhausted before convergence.')
    except (NonFiniteError, OverflowError) as exc:
        return run.finish('nonfinite', str(exc))
