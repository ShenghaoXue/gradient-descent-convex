"""Two-dimensional hinge SVM; optionally supply a CSV with x1,x2,label columns."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from gradient_descent_convex import HingeSVM, classification_error
from gradient_descent_convex.validation import (
    NonFiniteError, Run, configuration, initial_point, norm, step_value,
)


@dataclass
class SubgradientDescent:
    """Fit the hinge-loss SVM in this example and the MNIST notebook."""
    step_size: object = 1e-4
    max_iter: int = 1000
    tol: float = 0.
    store_iterates: bool = True
    record_every: int = 1
    average: bool = False

    def minimize(self, objective: HingeSVM, x0):
        configuration(self)
        run = Run(self, objective.fun, objective.subgrad, initial_point(x0))
        try:
            run.initialize()
            run.record()
            while norm(run.grad) > self.tol and run.nit < self.max_iter:
                w, subgrad = run.x, run.grad
                alpha = step_value(self.step_size, run.nit, w, run.value, subgrad)
                w_next = w - alpha * subgrad
                run.accept(w_next, run.f(w_next), run.eval_grad(w_next), alpha)
                run.record()
            if norm(run.grad) <= self.tol:
                return run.finish("stationary", "Selected subgradient norm reached tolerance.")
            return run.finish("max_iter", "Maximum update budget reached. Hinge loss can increase between updates.")
        except (NonFiniteError, OverflowError) as exc:
            return run.finish("nonfinite", str(exc))


def run(data=None):
    """Fit the 2D SVM and return its report, samples, and recorded trajectories."""
    if data is not None:
        samples = np.loadtxt(data, delimiter=",")
        if samples.ndim != 2 or samples.shape[1] != 3:
            raise ValueError("SVM CSV must have three columns: x1,x2,label")
        X, y = samples[:, :2], samples[:, 2]
        source = str(data)
    else:
        rng = np.random.default_rng(123)
        X = np.vstack((rng.normal([.5, 1.5], .7, (100, 2)), rng.normal([-.5, -1.5], .7, (100, 2))))
        y = np.r_[np.ones(100), -np.ones(100)]
        source = "generated Gaussian fixture; seed=123 (not the reference CSV data)"
    objective = HingeSVM(X, y, penalty=1., reduction="sum")
    result = SubgradientDescent().minimize(objective, [-1., 1.])
    errors = np.array([classification_error(X, y, w) for w in result.iterates])
    norms = np.linalg.norm(result.iterates, axis=1)
    margins = np.divide(2., norms, out=np.full_like(norms, np.inf), where=norms > 0)
    report = {"data": source, "objective": "0.5||w||^2 + sum hinge", "weights": result.x.tolist(),
              "updates": result.nit, "value": result.fun, "best_value": result.best_fun,
              "initial_error": errors[0], "final_error": errors[-1], "margin": margins[-1],
              "status": result.status, "seconds": result.elapsed_time}
    assert result.nit <= 1000 and np.isfinite(result.fun)
    return {"report": report, "X": X, "y": y, "result": result,
            "errors": errors, "margins": margins}


def plot(experiment):
    """Return error, margin, and sample plots without rerunning the solver."""
    import matplotlib.pyplot as plt

    X, y, result = experiment["X"], experiment["y"], experiment["result"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    iterations = [h.iteration for h in result.history]
    axes[0].plot(iterations, experiment["errors"])
    axes[0].set(xlabel="Updates", ylabel="Classification error")
    axes[1].plot(iterations, experiment["margins"])
    axes[1].set(xlabel="Updates", ylabel="Margin 2 / ||w||")
    scatter = axes[2].scatter(*X.T, c=1-y*(X@result.x), cmap="coolwarm", s=12)
    axes[2].set(xlabel="x₁", ylabel="x₂", title="Final margin residual")
    fig.colorbar(scatter, ax=axes[2])
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV with x1,x2,label columns")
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
