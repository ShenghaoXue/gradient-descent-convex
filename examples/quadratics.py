"""SPD quadratics, exact and Polyak steps, conjugate directions, and averaging."""
import numpy as np
import gradient_descent_convex as opt
from gradient_descent_convex._example import command, report, subplots

def summary(result, optimum):
    return report(result, distance=float(np.linalg.norm(result.x - optimum)), value=result.fun,
                  gradient_norm=result.history[-1].grad_norm, matrix_vector_products=result.nmatvec)

def run():
    all_runs, reports = {}, {}
    common = dict(tol=1e-10, store_iterates=True)
    for n in (20, 100):
        diagonal = np.arange(1., n + 1)
        problem = opt.Quadratic(np.diag(diagonal), np.ones(n))
        args = problem.fun, problem.grad, np.zeros(n)
        optimum, q = 1 / diagonal, (np.sqrt(n) - 1) / (np.sqrt(n) + 1)
        runs = {"GD": opt.GradientDescent(1 / n, **common).minimize(*args),
                "Heavy ball": opt.HeavyBall(4 / (np.sqrt(n) + 1)**2, q**2, **common).minimize(*args),
                "Nesterov": opt.Nesterov(1 / n, q, **common).minimize(*args),
                "Newton": opt.Newton(max_iter=5, **common).minimize(*args, hess=problem.hess)}
        for variant in ("v0", "v1"):
            runs["CG " + variant] = opt.ConjugateGradient(variant, n, rtol=0, **common).solve(problem.A, problem.b)
            np.testing.assert_allclose(runs["CG " + variant].x, optimum, atol=1e-9)
        reports[str(n)] = {name: summary(result, optimum) for name, result in runs.items()}
        all_runs[n] = diagonal, optimum, runs

    problem = opt.Quadratic([[4., 1.], [1., 3.]], [1., 2.])
    args = problem.fun, problem.grad, np.zeros(2)
    optimum = np.linalg.solve(problem.A, problem.b)
    f_star = problem.fun(optimum)
    search = lambda fun, x, p, grad, value: opt.exact_quadratic_step(grad, p, problem.A)
    polyak = lambda k, x, value, grad: opt.polyak_step(value, grad, f_star)
    directions = -np.linalg.eigh(problem.A)[1].T  # Orthogonal eigenvectors are A-conjugate.
    fr = opt.NonlinearConjugateGradient(line_search=search, tol=1e-10, max_iter=5)
    small = {"Exact l2": opt.GradientDescent(line_search=search, tol=1e-8).minimize(*args),
             "Polyak": opt.GradientDescent(polyak, max_iter=2000, tol=1e-7).minimize(*args),
             "Supplied conjugate directions": opt.conjugate_directions(problem.A, problem.b, directions, [2., -1.]),
             "Nonlinear FR with exact search": fr.minimize(*args)}
    for result in small.values():
        np.testing.assert_allclose(result.x, optimum, atol=1e-6)
    reports["small SPD"] = {name: summary(result, optimum) for name, result in small.items()}

    T = 400
    fun = lambda x: float(np.sqrt(1 + x[0]**2) - 1)  # Globally 1-Lipschitz, initial distance 2.
    solver = opt.GradientDescent(opt.fixed_horizon_step(2., 1., T), max_iter=T, tol=0., average=True)
    averaged = solver.minimize(fun, lambda x: x / np.sqrt(1 + x*x), [2.])
    assert fun(averaged.average_x) <= 2 / np.sqrt(T)
    reports["fixed horizon"] = dict(updates=averaged.nit, average_value=fun(averaged.average_x), best_value=averaged.best_fun,
                                    theoretical_gap_bound=2 / np.sqrt(T), average_convention="x0 through x_(T-1)")
    return dict(report=reports, diagonal_runs=all_runs, small_runs=small, averaged=averaged)

def plot(experiment):
    fig, axes = subplots(2, 2, (11, 7))
    for (gap_ax, distance_ax), (n, (diagonal, optimum, runs)) in zip(axes.T, experiment["diagonal_runs"].items()):
        for name, result in runs.items():
            errors = np.asarray(result.iterates) - optimum
            gaps = .5 * np.sum(diagonal * errors**2, axis=1)
            gap_ax.semilogy(np.maximum(gaps, 1e-16), label=name)
            distance_ax.semilogy(np.maximum(np.linalg.norm(errors, axis=1), 1e-16), label=name)
        gap_ax.set(title=f"A = diag(1,...,{n}); stopping at tolerance or budget", ylabel="Objective gap")
        distance_ax.set(xlabel="Updates", ylabel="Distance to minimizer")
        gap_ax.legend(fontsize=7)
    fig.suptitle("SPD quadratic benchmarks; display floor 1e-16, raw results unchanged", fontsize=11)
    return fig

main = command(run, plot, __doc__)
if __name__ == "__main__": main()
