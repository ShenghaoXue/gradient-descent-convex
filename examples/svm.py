"""Two-dimensional hinge SVM; optionally supply a CSV with x1,x2,label columns."""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import HingeSVM, SubgradientDescent, classification_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV with x1,x2,label columns")
    parser.add_argument("--plot", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    if args.data:
        data = np.loadtxt(args.data, delimiter=",")
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError("SVM CSV must have three columns: x1,x2,label")
        X, y = data[:, :2], data[:, 2]
        source = str(args.data)
    else:
        rng = np.random.default_rng(123)
        X = np.vstack((rng.normal([.5, 1.5], .7, (100, 2)), rng.normal([-.5, -1.5], .7, (100, 2))))
        y = np.r_[np.ones(100), -np.ones(100)]
        source = "generated Gaussian fixture; seed=123 (not the reference CSV data)"
    objective = HingeSVM(X, y, penalty=1., reduction="sum")
    result = SubgradientDescent(step_size=1e-4, max_iter=1000, store_iterates=True).minimize(
        objective.fun, objective.subgrad, [-1., 1.])
    errors = np.array([classification_error(X, y, w) for w in result.iterates])
    norms = np.linalg.norm(result.iterates, axis=1)
    margins = np.divide(2., norms, out=np.full_like(norms, np.inf), where=norms > 0)
    print(json.dumps({"data": source, "objective": "0.5||w||^2 + sum hinge", "weights": result.x.tolist(),
                      "updates": result.nit, "value": result.fun, "best_value": result.best_fun,
                      "initial_error": errors[0], "final_error": errors[-1], "margin": margins[-1],
                      "status": result.status, "seconds": result.elapsed_time}, indent=2))
    assert result.nit <= 1000 and np.isfinite(result.fun)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        iterations = [h.iteration for h in result.history]
        axes[0].plot(iterations, errors)
        axes[0].set(xlabel="Updates", ylabel="Classification error")
        axes[1].plot(iterations, margins)
        axes[1].set(xlabel="Updates", ylabel="Margin 2 / ||w||")
        scatter = axes[2].scatter(*X.T, c=1-y*(X@result.x), cmap="coolwarm", s=12)
        axes[2].set(xlabel="x₁", ylabel="x₂", title="Final margin residual")
        fig.colorbar(scatter, ax=axes[2])
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
