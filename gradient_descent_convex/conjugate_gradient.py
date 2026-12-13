"""Linear CG (both course recurrences), supplied directions, and nonlinear FR."""
from dataclasses import dataclass, field
import numpy as np
from .validation import (configuration, initial_point, Run, norm, inner,
                         NonFiniteError, select_step, finite_array, positive_scalar)
from .line_search import LineSearchError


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
        """Solve SPD A x=b; stop at ||Ax-b|| <= max(tol,rtol*||b||).

        Dense matrices are checked for symmetry, and every search direction
        must have positive curvature. A callable requires explicit dimension;
        the caller is responsible for its symmetry and positive definiteness.
        """
        configuration(self)
        positive_scalar(self.rtol, 'rtol', allow_zero=True)
        if self.variant not in ('v0', 'v1'):
            raise ValueError("variant must be 'v0' or 'v1'")
        b = initial_point(b)
        if b.ndim != 1:
            raise ValueError('b must be a vector')
        x = np.zeros_like(b) if x0 is None else initial_point(x0)
        if x.shape != b.shape:
            raise ValueError('x0 and b must have matching shapes')
        run = Run(self, None, None, x)
        matvec = _operator(A, b, dimension, run)
        threshold = max(self.tol, self.rtol*norm(b))
        try:
            Ax = matvec(x)
            g = Ax-b
            value = .5*inner(x, Ax)-inner(b, x)
            run.value, run.g, run.best_fun = value, g, value
            run.residual = norm(g)
            run.record()
            p = -g
            while run.residual > threshold and run.nit < self.max_iter:
                Ap = matvec(p)
                curvature = inner(p, Ap)
                if not np.isfinite(curvature) or curvature <= 0:
                    return run.finish('invalid_curvature', 'Nonpositive search curvature; CG requires an SPD operator.')
                gg = inner(g, g)
                alpha = -inner(g, p)/curvature if self.variant == 'v0' else gg/curvature
                new_x = run.x+alpha*p
                if self.variant == 'v0':
                    # Lecture version 0 recomputes g and uses A-conjugacy beta.
                    new_Ax = matvec(new_x)
                    new_g = new_Ax-b
                else:
                    new_g = g+alpha*Ap
                    new_Ax = new_g+b
                new_value = .5*inner(new_x, new_Ax)-inner(b, new_x)
                if not np.isfinite(new_value):
                    raise NonFiniteError('quadratic objective became nonfinite')
                run.accept(new_x, new_value, new_g, alpha)
                run.residual = norm(new_g)
                run.record()
                if run.residual <= threshold:
                    # Verify the true residual before claiming convergence.
                    actual_Ax = matvec(run.x)
                    actual_g = actual_Ax-b
                    run.g, run.residual = actual_g, norm(actual_g)
                    run.value = .5*inner(run.x, actual_Ax)-inner(b, run.x)
                    if run.residual <= threshold:
                        return run.finish('converged', 'Absolute/relative true residual tolerance reached.')
                    # Residual replacement: restart if recursive residual drifted.
                    g, p = actual_g, -actual_g
                    continue
                beta = inner(Ap, new_g)/curvature if self.variant == 'v0' else inner(new_g, new_g)/gg
                p = -new_g+beta*p
                g = new_g
            if run.residual <= threshold:
                return run.finish('converged', 'Absolute/relative residual tolerance reached.')
            # Publish the actual residual, even after an exhausted budget.
            actual_Ax = matvec(run.x)
            run.g = actual_Ax-b
            run.residual = norm(run.g)
            run.value = .5*inner(run.x, actual_Ax)-inner(b, run.x)
            return run.finish('max_iter', 'Maximum update budget reached.')
        except (NonFiniteError, OverflowError) as exc:
            return run.finish('nonfinite', str(exc))


def conjugate_directions(A, b, directions, x0=None, *, tol=1e-8,
                         max_iter=None, store_iterates=False, record_every=1,
                         check_conjugacy=True):
    """Minimize .5*x.T A*x-b.T*x along supplied A-conjugate row vectors.

    Signed alpha is allowed: caller-supplied vectors need not face downhill.
    Incomplete direction sets solve only over their span. Zero directions and
    non-conjugate direction sets (when checked) are rejected.
    """
    b = initial_point(b)
    if b.ndim != 1:
        raise ValueError('b must be a vector')
    D = np.asarray(directions, dtype=float)
    if D.ndim != 2 or D.shape[1] != b.size or not np.all(np.isfinite(D)):
        raise ValueError('directions must be a finite (number_of_directions, dimension) array')
    if D.shape[0] == 0 or np.any(np.linalg.norm(D, axis=1) == 0):
        raise ValueError('supply at least one nonzero direction')
    solver = ConjugateGradient(max_iter=len(D) if max_iter is None else max_iter,
                               tol=tol, rtol=0.,store_iterates=store_iterates,
                               record_every=record_every)
    configuration(solver)
    x = np.zeros_like(b) if x0 is None else initial_point(x0)
    if x.shape != b.shape:
        raise ValueError('x0 and b must have matching shapes')
    run = Run(solver, None, None, x)
    matvec = _operator(A, b, None, run)
    try:
        Ax = matvec(x)
        run.value, run.g = .5*inner(x,Ax)-inner(b,x), Ax-b
        run.best_fun = run.value
        run.residual = norm(run.g)
        run.record()
        if run.residual <= tol:
            return run.finish('converged', 'Gradient norm reached tolerance.')
        AD = np.array([matvec(p) for p in D])
        gram = D@AD.T
        if np.any(np.diag(gram) <= 0):
            return run.finish('invalid_curvature', 'Supplied directions have nonpositive curvature.')
        if check_conjugacy:
            scaled = gram/np.sqrt(np.outer(np.diag(gram),np.diag(gram)))
            if not np.allclose(scaled, np.eye(len(D)), atol=1e-9, rtol=1e-9):
                raise ValueError('directions are not A-conjugate')
        for p, Ap in zip(D[:solver.max_iter], AD[:solver.max_iter]):
            if run.residual <= tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            alpha = -inner(run.g,p)/inner(p,Ap)
            new_x = run.x+alpha*p
            Ax = matvec(new_x)
            value, g = .5*inner(new_x,Ax)-inner(b,new_x), Ax-b
            run.accept(new_x,value,g,alpha)
            run.residual = norm(g)
            run.record()
        if run.residual <= tol:
            return run.finish('converged', 'Gradient norm reached tolerance.')
        return run.finish('max_iter' if solver.max_iter < len(D) else 'directions_exhausted',
                          'Supplied direction/update budget exhausted; full gradient tolerance not reached.')
    except (NonFiniteError, OverflowError) as exc:
        return run.finish('nonfinite', str(exc))


@dataclass
class NonlinearConjugateGradient:
    step_size: object = 1.
    max_iter: int = 1000
    tol: float = 1e-6
    line_search: object = 'armijo'
    line_search_options: dict = field(default_factory=dict)
    restart_threshold: float = 1e-12
    store_iterates: bool = False
    record_every: int = 1
    average: bool = False

    def minimize(self, fun, grad, x0):
        """Fletcher-Reeves beta with an explicit descent-direction safeguard.

        Restart p=-g whenever g.T*p >= -restart_threshold*||g||*||p||.
        Armijo plus this safeguard is an implementation choice, not a general
        nonlinear-CG convergence theorem.
        """
        configuration(self)
        if not np.isfinite(self.restart_threshold) or not 0 <= self.restart_threshold < 1:
            raise ValueError('restart_threshold must be in [0, 1)')
        run = Run(self,fun,grad,initial_point(x0))
        try:
            run.initialize()
            run.record()
            p = -run.g
            while norm(run.g) > self.tol and run.nit < self.max_iter:
                if inner(run.g,p) >= -self.restart_threshold*norm(run.g)*norm(p):
                    p = -run.g
                alpha = select_step(self,run,run.x,p,run.g,run.value)
                x = run.x+alpha*p
                value, g = run.f(x),run.gradient(x)
                beta = inner(g,g)/inner(run.g,run.g)
                run.accept(x,value,g,alpha)
                p = -g+beta*p
                run.record()
            if norm(run.g) <= self.tol:
                return run.finish('converged', 'Gradient norm reached tolerance.')
            return run.finish('max_iter', 'Maximum update budget reached.')
        except LineSearchError as exc:
            return run.finish('line_search_failed',str(exc))
        except (NonFiniteError,OverflowError) as exc:
            return run.finish('nonfinite',str(exc))
