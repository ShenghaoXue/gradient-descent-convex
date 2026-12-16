"""Convex and nonconvex projected gradient descent."""
import numpy as np
import gradient_descent_convex as opt
from gradient_descent_convex._example import command, subplots

def run():
    box = opt.Quadratic([[2., -1.], [-1., 2.]], [4., 4.], constant=8.)
    solver = opt.ProjectedGradientDescent(step_size=.001, max_iter=175, tol=1e-12, store_iterates=True)
    result = solver.minimize(box.fun, box.grad, [.5, .5], project=opt.project_box)
    runs = {"Convex box": result}
    expected = np.minimum(1., 4 - 3.5 * .999**np.arange(result.nit + 1))
    np.testing.assert_allclose(result.iterates, np.column_stack((expected, expected)), atol=1e-13)
    np.testing.assert_allclose(result.x, [1., 1.])
    target = np.array([2., -3., .5, 1.])
    solver = opt.ProjectedGradientDescent(step_size=.5, max_iter=500, tol=1e-9)
    for name, center, project, convex in [
        ("Convex unit ball", target, opt.project_ball, True),
        ("Convex x[1]>=0 halfspace", target, lambda x: opt.project_coordinate_halfspace(x, 1), True),
        ("Nonconvex unit sphere", target, opt.project_sphere, False),
        ("Nonconvex two-sparse set", target, lambda x: opt.project_sparse(x, 2), False),
        ("Nonconvex rank-one matrices", np.diag([4., 2., 1.]), lambda x: opt.project_low_rank(x, 1), False),
    ]:
        runs[name] = solver.minimize(lambda x, c=center: .5 * np.sum((x - c)**2), lambda x, c=center: x - c,
                                     np.zeros_like(center), project=project, convex=convex)
        np.testing.assert_allclose(project(runs[name].x), runs[name].x, atol=1e-12)
    assert np.linalg.matrix_rank(runs["Nonconvex rank-one matrices"].x) <= 1
    report = {name: dict(solution=r.x.tolist(), value=r.fun, updates=r.nit, status=r.status,
                         projected_mapping_norm=r.history[-1].projected_grad_norm, message=r.message)
              for name, r in runs.items()}
    return dict(report=report, runs=runs)

def plot(experiment):
    result = experiment["runs"]["Convex box"]
    fig, ax = subplots(1, 1, (7, 4))
    ax.plot([h.value for h in result.history])
    ax.axhline(1., color="gray", linestyle="--", label="Constrained minimum")
    ax.set(xlabel="Updates", ylabel="Quadratic objective", title=f"Box PGD reaches (1,1) at update {result.nit}")
    ax.legend()
    return fig

main = command(run, plot, __doc__, after="\nNonconvex statuses report a projected fixed point, without a global guarantee.")
if __name__ == "__main__": main()
