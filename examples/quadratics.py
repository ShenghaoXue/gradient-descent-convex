"""SPD quadratics with exact, Polyak, conjugate-direction, and averaging rules."""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import (
    Quadratic, GradientDescent, HeavyBall, Nesterov, Newton,
    ConjugateGradient, NonlinearConjugateGradient, conjugate_directions,
    exact_quadratic_step, polyak_step, fixed_horizon_step,
)


def summary(result, optimum):
    return {"updates": result.nit, "distance": float(np.linalg.norm(result.x-optimum)),
            "value": result.fun, "status": result.status, "seconds": result.elapsed_time,
            "gradient_norm": result.history[-1].grad_norm,
            "matrix_vector_products": result.nmatvec}


def run():
    """Compute the quadratic benchmarks and return reports and solver results."""
    all_runs, reports = {}, {}
    for n in (20, 100):
        diagonal = np.arange(1., n+1)
        A, b = np.diag(diagonal), np.ones(n)
        objective = Quadratic(A, b)
        optimum = 1 / diagonal
        q = (np.sqrt(n)-1)/(np.sqrt(n)+1)
        common = dict(max_iter=1000, tol=1e-10, store_iterates=True)
        runs = {
            "GD": GradientDescent(step_size=1/n, **common).minimize(objective.fun, objective.grad, np.zeros(n)),
            "Heavy ball": HeavyBall(step_size=4/(np.sqrt(n)+1)**2, momentum=q*q, **common).minimize(objective.fun, objective.grad, np.zeros(n)),
            "Nesterov": Nesterov(step_size=1/n, momentum=q, **common).minimize(objective.fun, objective.grad, np.zeros(n)),
            "Newton": Newton(max_iter=5, tol=1e-10, store_iterates=True).minimize(objective.fun, objective.grad, np.zeros(n), hess=objective.hess),
        }
        for variant in ("v0", "v1"):
            runs["CG "+variant] = ConjugateGradient(variant=variant, max_iter=n, tol=1e-10, rtol=0, store_iterates=True).solve(A, b)
            np.testing.assert_allclose(runs["CG "+variant].x, optimum, atol=1e-9)
        reports[str(n)] = {name: summary(result, optimum) for name, result in runs.items()}
        all_runs[n] = (diagonal, optimum, runs)

    A = np.array([[4., 1.], [1., 3.]])
    objective = Quadratic(A, [1., 2.])
    optimum = np.linalg.solve(A, objective.b)
    search = lambda fun, x, p, g, value: exact_quadratic_step(g, p, A)
    small = {
        "Exact "+geometry: GradientDescent(geometry=geometry, line_search=search, max_iter=1000, tol=1e-8).minimize(
            objective.fun, objective.grad, np.zeros(2)) for geometry in ("l2", "l1", "linf")
    }
    small["Polyak"] = GradientDescent(step_size=lambda t, x, value, g: polyak_step(value, g, objective.fun(optimum)),
                                      max_iter=2000, tol=1e-7).minimize(objective.fun, objective.grad, np.zeros(2))
    # Eigenvectors are A-conjugate. Reverse their signs to exercise signed alpha.
    directions = -np.linalg.eigh(A)[1].T
    small["Supplied conjugate directions"] = conjugate_directions(A, objective.b, directions, x0=[2., -1.])
    small["Nonlinear FR with exact search"] = NonlinearConjugateGradient(line_search=search, tol=1e-10, max_iter=5).minimize(
        objective.fun, objective.grad, np.zeros(2))
    for result in small.values():
        np.testing.assert_allclose(result.x, optimum, atol=1e-6)
    reports["small SPD"] = {name: summary(result, optimum) for name, result in small.items()}

    # A globally 1-Lipschitz convex smooth function, unlike an unbounded quadratic.
    # x0=2, x*=0 => R=2. The theorem concerns the average of pre-update points.
    fun = lambda x: float(np.sqrt(1+x[0]**2)-1)
    grad = lambda x: x/np.sqrt(1+x*x)
    T = 400
    averaged = GradientDescent(step_size=fixed_horizon_step(2., 1., T), max_iter=T, tol=0., average=True).minimize(fun, grad, [2.])
    reports["fixed horizon"] = {"updates": averaged.nit, "average_value": fun(averaged.average_x),
                                 "best_value": averaged.best_fun, "theoretical_gap_bound": 2/np.sqrt(T),
                                 "average_convention": "x0 through x_(T-1)"}
    assert fun(averaged.average_x) <= 2/np.sqrt(T)
    return {"report": reports, "diagonal_runs": all_runs,
            "small_runs": small, "averaged": averaged}


def plot(experiment):
    """Return a figure comparing the diagonal quadratic runs."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for column, (n, (diagonal, optimum, runs)) in enumerate(experiment["diagonal_runs"].items()):
        for name, result in runs.items():
            errors = np.asarray(result.iterates)-optimum
            gaps = .5*np.sum(diagonal*errors**2, axis=1)
            distances = np.linalg.norm(errors, axis=1)
            iterations = [h.iteration for h in result.history]
            axes[0, column].semilogy(iterations, np.maximum(gaps, 1e-16), label=name)
            axes[1, column].semilogy(iterations, np.maximum(distances, 1e-16), label=name)
        axes[0, column].set(title=f"A = diag(1,...,{n}); stopping at tolerance or budget", ylabel="Objective gap")
        axes[1, column].set(xlabel="Updates", ylabel="Distance to minimizer")
        for row in (0, 1):
            axes[row, column].grid(alpha=.2)
            axes[row, column].legend(fontsize=7)
    fig.suptitle("SPD quadratic benchmarks; display floor 1e-16, raw results unchanged", fontsize=11)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    experiment = run()
    print(json.dumps(experiment["report"], indent=2))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plot(experiment)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
