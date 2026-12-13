"""Regenerate the import-based notebook; execution is a separate release check."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))
def code(text): cells.append(nbf.v4.new_code_cell(dedent(text).strip()))

md(r"""
# MNIST: handwritten optimization algorithms

This notebook compares the course algorithms using reusable NumPy implementations
from `gradient_descent_convex`. The first two sections preserve the homework's
mean, unregularized logistic objective and zero initialization, without an intercept.
Later sections explicitly change the objective or feasible set.

The saved notebook uses the **quick** profile: the first 500 examples of each digit
from each official split, with smaller iteration budgets. It is not a reproduction
of the full homework budgets. Set `MNIST_PROFILE=homework` before launching Jupyter
for those budgets. Full release measurements are also saved in
[`docs/homework_results.json`](../docs/homework_results.json).
Install with `python -m pip install -e '.[notebooks,dev]'`; obtain data with
`python scripts/download_mnist.py`. See [data documentation](../docs/data.md).
""")
code(r"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import importlib.metadata
import json
import platform
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from gradient_descent_convex.datasets import load_mnist, select_binary_digits, sample_digit_indices, feature_image
from gradient_descent_convex.objectives import LogisticRegression, LeastSquares, HingeSVM, classification_error
from gradient_descent_convex.gradient_descent import GradientDescent
from gradient_descent_convex.momentum import HeavyBall, Nesterov
from gradient_descent_convex.newton import Newton
from gradient_descent_convex.projected_gradient import ProjectedGradientDescent
from gradient_descent_convex.conjugate_gradient import ConjugateGradient, NonlinearConjugateGradient
from gradient_descent_convex.subgradient import SubgradientDescent
from gradient_descent_convex.projections import project_ball

PROFILE = os.environ.get("MNIST_PROFILE", "quick")
PROFILES = {
    "quick": dict(baseline=200, comparison=200, smooth=150, newton=8, projected=200, cg=100, svm=500, record_every=5),
    "homework": dict(baseline=100000, comparison=10000, smooth=2000, newton=25, projected=3000, cg=300, svm=5000, record_every=100),
}
if PROFILE not in PROFILES:
    raise ValueError("MNIST_PROFILE must be quick or homework")
BUDGET = PROFILES[PROFILE]
SEED, PER_CLASS = 123, 500
L2_LOGISTIC, BALL_RADIUS, L2_RIDGE = 0.01, 1.0, 0.1
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = Path(os.environ.get("MNIST_DATA_DIR", str(ROOT / "data/mnist")))
plt.rcParams.update({"figure.dpi": 90, "font.size": 10})
print(json.dumps({"profile": PROFILE, "budgets": BUDGET, "seed": SEED,
                  "examples_per_digit_per_split": PER_CLASS, "initialization": "zeros, no intercept",
                  "python": platform.python_version(), "numpy": np.__version__,
                  "matplotlib": importlib.metadata.version("matplotlib"),
                  "package": importlib.metadata.version("gradient-descent-convex")}, indent=2))
""")
md(r"""
## Data: preserved train/test partitions and image orientation

Each task selects the first 500 negative-class images and then the first 500
positive-class images, independently in training and test files. Digit mappings
are `0 -> -1, 1 -> +1` and `4 -> -1, 9 -> +1`. Pixels are scaled to `[0,1]`,
then vectorized by columns. The sample display uses original row-major images;
weights/counts use `feature_image`, the inverse column-major mapping.
No test examples influence parameter choices. `sign(Xw)` is used throughout:
zero scores count as classification errors for either binary label.
""")
code(r"""
train, test = load_mnist(DATA_DIR, download=True)
pairs = {digits: (select_binary_digits(train, digits, per_class=PER_CLASS),
                  select_binary_digits(test, digits, per_class=PER_CLASS))
         for digits in ((0, 1), (4, 9))}
print(f"Official split sizes: train={len(train.labels):,}; test={len(test.labels):,}")
for digits, (a, b) in pairs.items():
    print(f"{digits}: train={len(a.y)}, test={len(b.y)}, features={a.X.shape[1]}, labels={np.unique(a.y)}")
indices = sample_digit_indices(train, seed=SEED)
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for digit, index, ax in zip(range(10), indices, axes.flat):
    ax.imshow(train.images[index], cmap="gray")
    ax.set_title(f"{digit}: train index {index}"); ax.axis("off")
fig.tight_layout(); plt.show()
""")
code(r"""
# Reporting helpers contain no optimization updates.
def table(rows):
    columns = list(rows[0])
    def format_value(value):
        return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
    text = "| " + " | ".join(columns) + " |\n| " + " | ".join(["---"] * len(columns)) + " |\n"
    text += "\n".join("| " + " | ".join(format_value(row[col]) for col in columns) + " |" for row in rows)
    display(Markdown(text))

def metrics(name, result, objective, a, b):
    return {"method": name, "objective": objective.fun(result.x),
            "train error": classification_error(a.X, a.y, result.x),
            "test error": classification_error(b.X, b.y, result.x),
            "updates": result.nit, "seconds": result.elapsed_time,
            "f/g/H/matvec": f"{result.nfev}/{result.njev}/{result.nhev}/{result.nmatvec}",
            "status": result.status}

def curves(results, *, field="value", time=False, ax=None):
    if ax is None: _, ax = plt.subplots(figsize=(7, 3.5))
    for name, result in results.items():
        horizontal = [point.elapsed_time if time else point.iteration for point in result.history]
        values = np.array([getattr(point, field) for point in result.history], dtype=float)
        ax.plot(horizontal, values, label=name)
    ax.set_xlabel("Elapsed solver time (s)" if time else "Updates")
    ax.set_ylabel(field.replace("_", " ")); ax.grid(alpha=.25); ax.legend(fontsize=8)
    return ax
""")
md(r"""
## 1. Homework baseline: 0/1 and 4/9 logistic regression

The loss is $F(w)=N^{-1}\sum_i\log(1+\exp(-y_i x_i^T w))$.
Fixed Euclidean GD uses step `1e-4`, with the profile's stated budget.
Gradient tolerance is zero so these comparisons exercise the entire budget
unless a numerical failure occurs. A budget limit is reported honestly; it is
not a claim of convergence. Potential separability means a finite unregularized
minimizer need not exist.
""")
code(r"""
baseline, baseline_rows = {}, []
for digits, (a, b) in pairs.items():
    objective = LogisticRegression(a.X, a.y)
    result = GradientDescent(step_size=1e-4, max_iter=BUDGET["baseline"], tol=0,
                             record_every=BUDGET["record_every"]).minimize(objective.fun, objective.grad, np.zeros(784))
    baseline[str(digits)] = result
    row = metrics(str(digits), result, objective, a, b)
    row["gradient norm"] = np.linalg.norm(objective.grad(result.x))
    baseline_rows.append(row)
table(baseline_rows)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
curves(baseline, ax=axes[0])
for (name, result), ax in zip(baseline.items(), axes[1:]):
    im = ax.imshow(feature_image(result.x), cmap="coolwarm")
    ax.set_title(f"Weights: {name}"); fig.colorbar(im, ax=ax, shrink=.75)
fig.tight_layout(); plt.show()
""")
md(r"""
## 2. Homework optimizer comparison on the same 4/9 loss

Every method starts at zero and uses the same unregularized mean logistic loss.
Fixed and $\ell_1$ GD use `1e-4`; $\ell_\infty$ uses `1e-8` with the
course direction $-\|g\|_1\operatorname{sign}(g)$ (including its scale).
Armijo resets its initial step to `0.1` every update, shrinks by `0.8`, and uses
constant `0.5`. Momentum methods use `beta=0.9` and
$\eta=1/L_{bound}$, $L_{bound}=\|X\|_F^2/(4N)$.
The homework profile uses 10,000 updates here; the baseline above uses 100,000.
Scalar history sampling changes reporting frequency, not the update budget.
""")
code(r"""
a, b = pairs[(4, 9)]
logistic = LogisticRegression(a.X, a.y)
x0 = np.zeros(784)
L_BOUND = float(np.sum(a.X**2) / (4 * len(a.y)))
common = dict(max_iter=BUDGET["comparison"], tol=0, record_every=BUDGET["record_every"])
solvers = {
    "Fixed GD": GradientDescent(step_size=1e-4, **common),
    "Armijo GD": GradientDescent(line_search="armijo", line_search_options={"initial_step": .1, "shrink": .8, "c": .5}, **common),
    "l1 GD": GradientDescent(geometry="l1", step_size=1e-4, **common),
    "linf GD": GradientDescent(geometry="linf", step_size=1e-8, **common),
    "Heavy ball": HeavyBall(step_size=1/L_BOUND, momentum=.9, **common),
    "Nesterov": Nesterov(step_size=1/L_BOUND, momentum=.9, **common),
}
comparison = {name: solver.minimize(logistic.fun, logistic.grad, x0) for name, solver in solvers.items()}
print(f"L_bound={L_BOUND:.9f}; momentum step={1/L_BOUND:.9f}; beta=0.9")
comparison_rows = []
for name, result in comparison.items():
    row = metrics(name, result, logistic, a, b)
    row["gradient norm"] = np.linalg.norm(logistic.grad(result.x))
    comparison_rows.append(row)
table(comparison_rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
curves(comparison, ax=axes[0]); curves(comparison, time=True, ax=axes[1])
fig.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(4.5, 3.5))
im = ax.imshow(feature_image(comparison["l1 GD"].coordinate_counts), cmap="magma")
ax.set_title("l1 coordinate-selection counts"); fig.colorbar(im, ax=ax)
fig.tight_layout(); plt.show()
print("Total coordinate selections:", int(comparison["l1 GD"].coordinate_counts.sum()))
""")
md(r"""
## 3. Additional smooth methods: regularized logistic regression

This section changes the objective to $F(w)+\lambda\|w\|^2/2$ with
**lambda = 0.01**, penalizing all 784 weights. The same loss and zero start are
used for GD, damped Newton, and Fletcher–Reeves nonlinear CG. This positive
regularization makes the logistic Hessian positive definite. Newton uses a
linear solve and Armijo damping; it has a small explicit solve budget in quick
mode. Nonlinear CG uses Armijo plus the documented descent-direction restart;
the course does not supply a general convergence theorem for this choice.
""")
code(r"""
regularized = LogisticRegression(a.X, a.y, l2=L2_LOGISTIC)
smooth = {
    "GD": GradientDescent(step_size=1/(L_BOUND + L2_LOGISTIC), max_iter=BUDGET["smooth"], tol=1e-7,
                          record_every=BUDGET["record_every"]).minimize(regularized.fun, regularized.grad, x0),
    "Damped Newton": Newton(line_search="armijo", max_iter=BUDGET["newton"], tol=1e-7).minimize(
        regularized.fun, regularized.grad, x0, hess=regularized.hess),
    "Nonlinear FR CG": NonlinearConjugateGradient(line_search="armijo", max_iter=BUDGET["smooth"], tol=1e-7,
                          record_every=BUDGET["record_every"]).minimize(regularized.fun, regularized.grad, x0),
}
table([dict(metrics(name, result, regularized, a, b), **{"gradient norm": np.linalg.norm(regularized.grad(result.x))})
       for name, result in smooth.items()])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
curves(smooth, ax=axes[0]); curves(smooth, field="grad_norm", ax=axes[1])
axes[1].set_yscale("symlog", linthresh=1e-9)
fig.tight_layout(); plt.show()
""")
md(r"""
## 4. Constrained extension: logistic regression in a Euclidean ball

We now minimize the unregularized mean logistic loss subject to
$\|w\|_2\leq 1$. This is a different convex optimization problem.
Projected GD uses step $1/L_{bound}$ and stops using the projected-gradient
mapping $\|w-P_C(w-\eta\nabla F(w))\|/\eta$, rather than the raw gradient norm.
""")
code(r"""
projected = ProjectedGradientDescent(step_size=1/L_BOUND, max_iter=BUDGET["projected"], tol=1e-7,
                                     record_every=BUDGET["record_every"], store_iterates=True).minimize(
    logistic.fun, logistic.grad, x0, project=lambda w: project_ball(w, radius=BALL_RADIUS), convex=True)
projected_row = metrics("Ball PGD", projected, logistic, a, b)
projected_row.update({"weight norm": np.linalg.norm(projected.x), "radius": BALL_RADIUS,
                      "projected-gradient norm": projected.history[-1].projected_grad_norm})
table([projected_row])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
curves({"Ball PGD": projected}, ax=axes[0])
curves({"Ball PGD": projected}, field="projected_grad_norm", ax=axes[1])
axes[2].plot([h.iteration for h in projected.history], [np.linalg.norm(w) for w in projected.iterates])
axes[2].axhline(BALL_RADIUS, color="black", linestyle="--", label="radius")
axes[2].set(xlabel="Updates", ylabel="Weight norm"); axes[2].legend()
fig.tight_layout(); plt.show()
assert np.linalg.norm(projected.x) <= BALL_RADIUS + 1e-10
""")
md(r"""
## 5. Linear CG extension: MNIST ridge least squares

Linear CG solves an SPD linear system, so this section uses the quadratic
$\frac{1}{2N}\|Xw-y\|^2+\frac{\lambda}{2}\|w\|^2$ with **lambda = 0.1**.
The normal equations are $Aw=b$, with
$A=X^TX/N+\lambda I$ and $b=X^Ty/N$. Positive regularization ensures SPD,
including redundant or zero pixel columns. We pass the equivalent matvec to
both course CG recurrences; GD uses the same ridge objective. The table reports
the full ridge objective, including its constant term, and the true residual.
""")
code(r"""
ridge = LeastSquares(a.X, a.y, l2=L2_RIDGE)
normal_matvec = lambda w: a.X.T @ (a.X @ w) / len(a.y) + L2_RIDGE * w
normal_rhs = a.X.T @ a.y / len(a.y)
ridge_results = {
    variant: ConjugateGradient(variant=variant, max_iter=BUDGET["cg"], tol=1e-9, rtol=1e-8).solve(
        normal_matvec, normal_rhs, dimension=784)
    for variant in ("v0", "v1")
}
ridge_results["GD"] = GradientDescent(step_size=1/(4*L_BOUND + L2_RIDGE), max_iter=BUDGET["smooth"], tol=1e-8,
                                      record_every=BUDGET["record_every"]).minimize(ridge.fun, ridge.grad, x0)
table([dict(metrics(name, result, ridge, a, b), **{"normal-equation residual": np.linalg.norm(normal_matvec(result.x)-normal_rhs)})
       for name, result in ridge_results.items()])
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, result in ridge_results.items():
    residuals = [h.residual_norm if h.residual_norm is not None else h.grad_norm for h in result.history]
    ax.plot([h.iteration for h in result.history], residuals, label=name)
ax.set(xlabel="Updates", ylabel="Normal-equation residual norm", yscale="log"); ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); plt.show()
""")
md(r"""
## 6. Nonsmooth extension: hinge-loss SVM

The homework convention is preserved:
$\frac12\|w\|^2+\sum_i\max(0,1-y_i x_i^Tw)$ (sum, penalty 1).
This is nonsmooth and uses a valid subgradient, with the inactive hinge branch
chosen at an exact margin of 1. The practical step schedule is
`2e-4 / sqrt(t+1)`, and this MNIST extension is separate from HW7's 2D example.
Loss need not decrease on every update. We show the objective and classification
error at recorded iterates; the budget limit is not an optimality certificate.
""")
code(r"""
svm = HingeSVM(a.X, a.y, penalty=1.0, reduction="sum")
svm_result = SubgradientDescent(step_size=lambda t, x, value, g: 2e-4/np.sqrt(t+1),
                               max_iter=BUDGET["svm"], tol=0, average=True, store_iterates=True,
                               record_every=BUDGET["record_every"]).minimize(svm.fun, svm.subgrad, x0)
table([metrics("Hinge subgradient", svm_result, svm, a, b)])
print("Best observed objective:", svm_result.best_fun,
      "; averaged-iterate objective:", svm.fun(svm_result.average_x),
      "; selected subgradient norm:", np.linalg.norm(svm.subgrad(svm_result.x)))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
curves({"SVM": svm_result}, ax=axes[0])
updates = [h.iteration for h in svm_result.history]
axes[1].plot(updates, [classification_error(a.X, a.y, w) for w in svm_result.iterates], label="Train")
axes[1].plot(updates, [classification_error(b.X, b.y, w) for w in svm_result.iterates], label="Test")
axes[1].set(xlabel="Updates", ylabel="Classification error"); axes[1].legend(); axes[1].grid(alpha=.25)
fig.tight_layout(); plt.show()
""")
md(r"""
## Interpreting the results

All tables report the actual objective, error, accepted update count, solver
runtime, evaluation counts and stopping reason. The evaluation-count column is
`objective / gradient-or-subgradient / Hessian / matvec`; final reporting calls
are outside the solver counts. Curves include the initial state at update 0.
Elapsed time depends on hardware, BLAS threading and diagnostic overhead.
Stationarity is reported separately for smooth, constrained and linear-system
problems; a small raw SVM subgradient is not required for this demonstration.

The quick profile uses the homework's unusually small fixed steps on purpose,
so limited improvement is expected in those rows. It does not select parameters
using test error. Compare algorithms only within a matched-objective section.
The measured full-budget homework evidence is in
[`docs/homework_reproduction.md`](../docs/homework_reproduction.md).
Known-optimum Polyak steps, exact quadratic line search, supplied conjugate
directions, fixed-horizon averaging, and nonconvex sphere/sparse/low-rank
projection examples live in `examples/` and the [course coverage table](../docs/course_coverage.md).
""")
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
})
root = Path(__file__).resolve().parents[1]
nbf.write(nb, root / "notebooks/mnist_optimization.ipynb")
print(f"Wrote {len(cells)} cells")
