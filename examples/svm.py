"""Two-dimensional hinge SVM with an optional x1,x2,label CSV."""
from dataclasses import dataclass
import numpy as np
from gradient_descent_convex import HingeSVM, classification_error
from gradient_descent_convex._example import command, report, samples, subplots
from gradient_descent_convex.gradient_descent import FixedStepOptions, gradient_step, minimize

@dataclass
class SubgradientDescent(FixedStepOptions):
    step_size: object = 1e-4
    tol: float = 0.
    store_iterates: bool = True

    def minimize(self, objective: HingeSVM, x0):
        stationary = "stationary", "Selected subgradient norm reached tolerance."
        return minimize(self, objective.fun, objective.subgrad, x0, gradient_step, success=stationary)

def _gaussian(rng):
    labels = np.repeat([1., -1.], 100)
    return np.column_stack((rng.normal(labels[:, None] * [.5, 1.5], .7), labels))

def run(data=None):
    rows, source = samples(data, 3, _gaussian, "generated Gaussian fixture; seed=123 (not the reference CSV data)")
    X, y = rows[:, :2], rows[:, 2]
    result = SubgradientDescent().minimize(HingeSVM(X, y), [-1., 1.])
    errors = np.array([classification_error(X, y, w) for w in result.iterates])
    norms = np.linalg.norm(result.iterates, axis=1)
    margins = np.divide(2., norms, out=np.full_like(norms, np.inf), where=norms > 0)
    stats = report(result, data=source, objective="0.5||w||^2 + sum hinge", weights=result.x.tolist(),
                   value=result.fun, best_value=result.best_fun, initial_error=errors[0],
                   final_error=errors[-1], margin=margins[-1])
    assert result.nit <= 1000 and np.isfinite(result.fun)
    return dict(report=stats, X=X, y=y, result=result, errors=errors, margins=margins)

def plot(experiment):
    X, y, result = experiment["X"], experiment["y"], experiment["result"]
    fig, axes = subplots(1, 3, (12, 3.5))
    for ax, key, label in zip(axes, ("errors", "margins"), ("Classification error", "Margin 2 / ||w||")):
        ax.plot(experiment[key])
        ax.set(xlabel="Updates", ylabel=label)
    scatter = axes[2].scatter(*X.T, c=1 - y * (X @ result.x), cmap="coolwarm", s=12)
    axes[2].set(xlabel="x₁", ylabel="x₂", title="Final margin residual")
    fig.colorbar(scatter, ax=axes[2])
    return fig

main = command(run, plot, __doc__, data=True)
if __name__ == "__main__": main()
