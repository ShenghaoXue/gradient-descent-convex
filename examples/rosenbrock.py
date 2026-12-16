"""Nonconvex Rosenbrock problem with coefficient 200."""
import numpy as np
from gradient_descent_convex import GradientDescent, Newton
from gradient_descent_convex._example import command, report, subplots

def fun(x):
    return 200 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def grad(x):
    residual = x[1] - x[0]**2
    return np.array([-800 * x[0] * residual + 2 * (x[0] - 1), 400 * residual])

def hess(x):
    return np.array([[2400 * x[0]**2 - 800 * x[1] + 2, -800 * x[0]], [-800 * x[0], 400.]])

def run():
    common = dict(max_iter=20000, tol=1e-8)
    args = fun, grad, [-1.2, 1.]
    runs = {"Full Newton": Newton(**common).minimize(*args, hess=hess),
            "Fixed-damped Newton (0.5)": Newton(.5, **common).minimize(*args, hess=hess),
            "Armijo Newton": Newton(line_search="armijo", **common).minimize(*args, hess=hess),
            "Fixed GD (0.001)": GradientDescent(.001, **common).minimize(*args),
            "Armijo GD": GradientDescent(line_search="armijo", line_search_options={"c": .2}, **common).minimize(*args)}
    assert runs["Full Newton"].success
    np.testing.assert_allclose(runs["Full Newton"].x, np.ones(2), atol=1e-8)
    stats = {name: report(r, value=r.fun, distance_to_1_1=float(np.linalg.norm(r.x - 1)),
                          gradient_norm=r.history[-1].grad_norm, function_evaluations=r.nfev,
                          gradient_evaluations=r.njev, hessian_evaluations=r.nhev) for name, r in runs.items()}
    return dict(report=stats, runs=runs)

def plot(experiment):
    fig, axes = subplots(1, 2, (10, 4))
    for ax, field, label in zip(axes, ("value", "grad_norm"), ("Objective", "Gradient norm")):
        for name, result in experiment["runs"].items():
            ax.semilogy(np.maximum([getattr(h, field) for h in result.history], 1e-16), label=name)
        ax.set(xlabel="Updates", ylabel=f"{label} (display floor 1e-16)", xscale="symlog")
    axes[0].legend(fontsize=7)
    return fig

main = command(run, plot, __doc__, before="Nonconvex objective: stationarity alone does not certify a global optimum.\n")
if __name__ == "__main__": main()
