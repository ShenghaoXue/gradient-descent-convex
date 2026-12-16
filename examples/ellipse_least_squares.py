"""Fit an ellipse by least squares with an optional two-column CSV."""
import numpy as np
from gradient_descent_convex import GradientDescent, LeastSquares
from gradient_descent_convex._example import command, report, samples, subplots

def _ellipse(rng):
    t = rng.uniform(0, 2 * np.pi, 1000)
    return np.c_[np.sqrt(2) * np.cos(t), np.sin(t) / np.sqrt(2)] + rng.normal(0, .01, (len(t), 2))

def run(data=None):
    points, source = samples(data, 2, _ellipse, "generated ellipse; seed=123")
    design, scale = points**2, 2 * len(points)  # Scale the mean half loss to a sum of squares.
    loss = LeastSquares(design, np.ones(len(points)))
    alpha = 1 / (2 * np.linalg.norm(design.T @ design, 2))
    solver = GradientDescent(step_size=alpha, tol=1e-8, max_iter=100000)
    result = solver.minimize(lambda w: scale * loss.fun(w), lambda w: scale * loss.grad(w), np.zeros(2))
    np.testing.assert_allclose(result.x, np.linalg.lstsq(design, loss.y, rcond=None)[0], atol=1e-9)
    stats = report(result, data=source, coefficients=result.x.tolist(), sum_squared_residual=result.fun)
    return dict(report=stats, points=points, result=result)

def plot(experiment):
    weights = experiment["result"].x
    fig, ax = subplots(1, 1, (6, 4))
    ax.scatter(*experiment["points"].T, s=4, alpha=.35, label="Samples")
    if np.all(weights > 0):
        theta = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(theta) / np.sqrt(weights[0]), np.sin(theta) / np.sqrt(weights[1]), label="Least-squares ellipse")
    ax.set(xlabel="x", ylabel="y", title="Ellipse equation: a₁x² + a₂y² ≈ 1", aspect="equal")
    ax.legend()
    return fig

main = command(run, plot, __doc__, data=True)
if __name__ == "__main__": main()
