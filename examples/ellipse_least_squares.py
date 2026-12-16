"""Least-squares ellipse fitting; use --data for a two-column CSV.

Without --data, generate a seeded noisy ellipse rather than redistributing the
reference dataset. The objective is the unnormalized sum of squared residuals.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import GradientDescent, LeastSquares


def run(data=None):
    """Fit the ellipse and return its report, samples, and optimization result."""
    if data is not None:
        points = np.loadtxt(data, delimiter=",")
        source = str(data)
    else:
        rng = np.random.default_rng(123)
        angle = rng.uniform(0, 2 * np.pi, 1000)
        points = np.column_stack((np.sqrt(2) * np.cos(angle), np.sin(angle) / np.sqrt(2)))
        points += rng.normal(0, .01, points.shape)
        source = "generated ellipse; seed=123"
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("ellipse data must contain two columns: x,y")
    design = points**2
    objective = LeastSquares(design, np.ones(len(points)))
    # LeastSquares uses a mean half loss; multiply by 2N to obtain a sum of squares.
    fun = lambda w: 2 * len(points) * objective.fun(w)
    grad = lambda w: 2 * len(points) * objective.grad(w)
    eta = 1 / (2 * np.linalg.norm(design.T @ design, 2))
    result = GradientDescent(step_size=eta, tol=1e-8, max_iter=100000).minimize(fun, grad, np.zeros(2))
    reference = np.linalg.lstsq(design, np.ones(len(points)), rcond=None)[0]
    np.testing.assert_allclose(result.x, reference, atol=1e-9)
    report = {"data": source, "coefficients": result.x.tolist(), "sum_squared_residual": result.fun,
              "updates": result.nit, "status": result.status, "seconds": result.elapsed_time}
    return {"report": report, "points": points, "result": result}


def plot(experiment):
    """Return a figure for an existing experiment without rerunning the solver."""
    import matplotlib.pyplot as plt

    points, result = experiment["points"], experiment["result"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(*points.T, s=4, alpha=.35, label="Samples")
    theta = np.linspace(0, 2*np.pi, 400)
    if np.all(result.x > 0):
        ax.plot(np.cos(theta)/np.sqrt(result.x[0]), np.sin(theta)/np.sqrt(result.x[1]), label="Least-squares ellipse")
    ax.set(xlabel="x", ylabel="y", title="Ellipse equation: a₁x² + a₂y² ≈ 1", aspect="equal")
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--plot", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    experiment = run(data=args.data)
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
