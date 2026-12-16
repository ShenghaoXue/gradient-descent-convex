"""SPD quadratic benchmarks and a fixed-step averaging example."""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import (
    Quadratic, GradientDescent, HeavyBall, Nesterov, Newton,
    ConjugateGradient, conjugate_directions, fixed_step,
)


def summary(result, x_star):
    return {"updates": result.nit, "distance": float(np.linalg.norm(result.x - x_star)),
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
        x_star = 1 / diagonal
        # Lecture 23, §4. Here the eigenvalues are exactly the diagonal entries.
        lambda_min, lambda_max = diagonal[0], diagonal[-1]
        kappa = lambda_max / lambda_min
        q_HB = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
        mu_HB = 4 / (np.sqrt(lambda_max) + np.sqrt(lambda_min))**2
        beta_HB = q_HB**2
        mu_N, beta_N = 1 / lambda_max, q_HB

        x0 = np.zeros(n)
        common = dict(max_iter=1000, tol=1e-10, store_iterates=True)
        runs = {
            "GD": GradientDescent(step_size=1 / lambda_max, **common).minimize(
                objective.fun, objective.grad, x0),
            "Heavy ball": HeavyBall(step_size=mu_HB, momentum=beta_HB, **common).minimize(
                objective.fun, objective.grad, x0),
            "Nesterov": Nesterov(step_size=mu_N, momentum=beta_N, **common).minimize(
                objective.fun, objective.grad, x0),
            "Newton": Newton(max_iter=5, tol=1e-10, store_iterates=True).minimize(
                objective.fun, objective.grad, x0, hess=objective.hess),
        }
        assert runs["Newton"].nit == 1
        np.testing.assert_allclose(runs["Newton"].x, x_star, atol=1e-12)
        for variant in ("v0", "v1"):
            runs["CG "+variant] = ConjugateGradient(variant=variant, max_iter=n, tol=1e-10, rtol=0, store_iterates=True).solve(A, b)
            np.testing.assert_allclose(runs["CG "+variant].x, x_star, atol=1e-9)
        reports[str(n)] = {name: summary(result, x_star) for name, result in runs.items()}
        all_runs[n] = (diagonal, x_star, runs)

    A = np.array([[4., 1.], [1., 3.]])
    b = np.array([1., 2.])
    x_star = np.linalg.solve(A, b)
    small = {
        "CG v0": ConjugateGradient(variant="v0", max_iter=2).solve(A, b)
    }
    # P_0.T @ A @ P_1 = 0. The first direction points uphill, so alpha_0 < 0.
    P = np.array([[1., 0.], [-1., 4.]])
    small["Supplied conjugate directions"] = conjugate_directions(A, b, P, x0=[2., -1.])
    for result in small.values():
        np.testing.assert_allclose(result.x, x_star, atol=1e-6)
    reports["small SPD"] = {name: summary(result, x_star) for name, result in small.items()}

    # A globally 1-Lipschitz convex smooth function, unlike an unbounded quadratic.
    # x0=2, x*=0 => R=2. The theorem concerns the average of pre-update points.
    fun = lambda x: float(np.sqrt(1+x[0]**2)-1)
    grad = lambda x: x/np.sqrt(1+x*x)
    R, L, T = 2., 1., 400
    mu = fixed_step(R, L, T)
    averaged = GradientDescent(step_size=mu, max_iter=T, tol=0., average=True).minimize(
        fun, grad, [2.])
    reports["fixed horizon"] = {"updates": averaged.nit, "average_value": fun(averaged.average_x),
                                 "best_value": averaged.best_fun, "theoretical_gap_bound": R * L / np.sqrt(T),
                                 "average_convention": "x^(0) through x^(T-1)"}
    assert fun(averaged.average_x) <= R * L / np.sqrt(T)
    return {"report": reports, "diagonal_runs": all_runs,
            "small_runs": small, "averaged": averaged}


def plot(experiment):
    """Return a figure comparing the diagonal quadratic runs."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for column, (n, (diagonal, x_star, runs)) in enumerate(experiment["diagonal_runs"].items()):
        for name, result in runs.items():
            errors = np.asarray(result.iterates) - x_star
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
