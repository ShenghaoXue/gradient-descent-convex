"""Convex box/ball/halfspace and explicitly nonconvex sphere/sparse/rank PGD."""
import argparse
import json
from pathlib import Path
import numpy as np
from gradient_descent_convex import (
    ProjectedGradientDescent, Quadratic, project_box, project_ball,
    project_coordinate_halfspace, project_sphere, project_sparse, project_low_rank,
)


def run():
    """Compute constrained examples and return reports and solver results."""
    box = Quadratic([[2., -1.], [-1., 2.]], [4., 4.], constant=8.)
    mu = .001
    result = ProjectedGradientDescent(step_size=mu, max_iter=175, tol=1e-12, store_iterates=True).minimize(
        box.fun, box.grad, [.5, .5], project=project_box)
    np.testing.assert_allclose(result.x, [1., 1.], atol=0)
    iterations = np.array([h.iteration for h in result.history])
    expected = np.minimum(1., 4 - 3.5 * (1 - mu)**iterations)
    np.testing.assert_allclose(result.iterates, np.column_stack((expected, expected)), atol=1e-13)
    runs = {"Convex box": result}
    target = np.array([1., 2., -3., 4.])  # Lecture 27, §5.2
    square_fun = lambda x: .5 * np.sum((x-target)**2)
    square_grad = lambda x: x-target
    projections = {
        "Convex unit ball": (project_ball, True),
        "Convex halfspace x_3 >= 0": (lambda x: project_coordinate_halfspace(x, index=2), True),
        "Nonconvex unit sphere": (project_sphere, False),
        "Nonconvex two-sparse set": (lambda x: project_sparse(x, s=2), False),
    }
    for name, (projection, convex) in projections.items():
        runs[name] = ProjectedGradientDescent(step_size=.5, max_iter=500, tol=1e-9).minimize(
            square_fun, square_grad, np.zeros(4), project=projection, convex=convex)
        np.testing.assert_allclose(projection(runs[name].x), runs[name].x, atol=1e-12)
    np.testing.assert_allclose(runs["Convex halfspace x_3 >= 0"].x, [1., 2., 0., 4.])
    np.testing.assert_allclose(runs["Nonconvex two-sparse set"].x, [0., 0., -3., 4.])
    M = np.diag([4., 2., 1.])
    runs["Nonconvex rank-one matrices"] = ProjectedGradientDescent(step_size=.5, max_iter=500, tol=1e-9).minimize(
        lambda X: .5 * np.sum((X - M)**2), lambda X: X - M,
        np.zeros((3, 3)), project=lambda X: project_low_rank(X, r=1), convex=False)
    assert np.linalg.matrix_rank(runs["Nonconvex rank-one matrices"].x) <= 1
    report = {name: {"solution": r.x.tolist(), "value": r.fun, "updates": r.nit,
                     "projected_mapping_norm": r.history[-1].projected_grad_norm,
                     "status": r.status, "message": r.message} for name, r in runs.items()}
    return {"report": report, "runs": runs}


def plot(experiment):
    """Return the box-constrained objective history figure."""
    import matplotlib.pyplot as plt

    result = experiment["runs"]["Convex box"]
    iterations = [h.iteration for h in result.history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(iterations, [h.value for h in result.history])
    ax.axhline(1., color="gray", linestyle="--", label="Constrained minimum")
    ax.set(xlabel="Updates", ylabel="Quadratic objective", title="Box PGD reaches (1,1) at update 155")
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    experiment = run()
    print(json.dumps(experiment["report"], indent=2))
    print("Nonconvex statuses report a projected fixed point, without a global guarantee.")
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
