"""Nonconvex Rosenbrock problem with coefficient 200."""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import GradientDescent, Newton


def fun(x):
    return 200 * (x[1] - x[0]**2)**2 + (1 - x[0])**2


def grad(x):
    return np.array([-800*x[0]*(x[1]-x[0]**2) + 2*(x[0]-1), 400*(x[1]-x[0]**2)])


def hess(x):
    return np.array([[2400*x[0]**2-800*x[1]+2, -800*x[0]], [-800*x[0], 400.]])


def run():
    """Compare solvers and return their reports and optimization results."""
    common = dict(max_iter=20000, tol=1e-8)
    x0 = np.array([-1.2, 1.])
    runs = {
        "Full Newton": Newton(**common).minimize(fun, grad, x0, hess=hess),
        "Fixed-damped Newton (0.5)": Newton(step_size=.5, **common).minimize(fun, grad, x0, hess=hess),
        "Armijo Newton": Newton(line_search="armijo", **common).minimize(fun, grad, x0, hess=hess),
        "Fixed GD (0.001)": GradientDescent(step_size=.001, **common).minimize(fun, grad, x0),
        "Armijo GD": GradientDescent(line_search="armijo", line_search_options={"initial_step": 1., "shrink": .5, "c": .2}, **common).minimize(fun, grad, x0),
    }
    report = {name: {"updates": r.nit, "value": r.fun, "distance_to_1_1": float(np.linalg.norm(r.x-1)),
                     "gradient_norm": r.history[-1].grad_norm, "seconds": r.elapsed_time,
                     "function_evaluations": r.nfev, "gradient_evaluations": r.njev,
                     "hessian_evaluations": r.nhev, "status": r.status}
              for name, r in runs.items()}
    assert runs["Full Newton"].success
    np.testing.assert_allclose(runs["Full Newton"].x, np.ones(2), atol=1e-8)
    return {"report": report, "runs": runs}


def plot(experiment):
    """Return convergence plots without rerunning the experiment."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, result in experiment["runs"].items():
        iterations = [h.iteration for h in result.history]
        axes[0].semilogy(iterations, np.maximum([h.value for h in result.history], 1e-16), label=name)
        axes[1].semilogy(iterations, np.maximum([h.grad_norm for h in result.history], 1e-16), label=name)
    for ax, ylabel in zip(axes, ("Objective (display floor 1e-16)", "Gradient norm (display floor 1e-16)")):
        ax.set(xlabel="Updates", ylabel=ylabel, xscale="symlog")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    experiment = run()
    print("Nonconvex objective: stationarity alone does not certify a global optimum.")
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
