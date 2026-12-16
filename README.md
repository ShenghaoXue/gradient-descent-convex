# gradient-descent-convex

NumPy implementations of optimization methods, connecting their mathematical
assumptions and convergence guarantees to working experiments. The scope covers
convexity and smoothness, Euclidean gradient descent, line search, momentum,
Newton's method, linear conjugate gradients, and constrained optimization, with
explicit limits for nonconvex problems.

- [Mathematical theory](docs/theory.md): definitions, update rules, convergence
  rates, and their assumptions, including local quadratic convergence of Newton's
  method near nondegenerate stationary points.
- [Reproducibility](docs/reproducibility.md): requirements, data, solver results,
  experiment settings, and recorded numerical evidence.
- [Examples and MNIST notebook](examples/mnist_optimization.ipynb): small
  demonstrations followed by classification and least-squares experiments.

Python modules live directly in [`src/`](src/). Installation maps this folder to
the `gradient_descent_convex` package.

## Install and run

Use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks]'
python -m unittest discover -s tests -v
python examples/quadratics.py
```

```python
import numpy as np
from gradient_descent_convex import GradientDescent, Quadratic

A, b = np.diag([1.0, 4.0]), np.ones(2)
problem = Quadratic(A, b)
x0 = np.zeros(2)
mu = 1 / 4  # 1 / lambda_max(A)
result = GradientDescent(step_size=mu).minimize(problem.fun, problem.grad, x0)
print(result.x, result.status, result.fun)  # approximately [1, 0.25]
```

[`pyproject.toml`](pyproject.toml) declares all direct dependencies. Installing
`.[notebooks]` includes plotting and notebook execution; installing only `.`
provides the NumPy package and examples without plots. Pandas, SciPy,
scikit-learn, and PyTorch are not required. Dependency ranges are not an
environment lock; see [requirements and recorded environments](docs/reproducibility.md).

## Reading the updates

The [notation table](docs/theory.md) maps DSC 123A / MATH 173A symbols to
the solver variables. At update `t`, `x_t` is the current point, `grad_t` its
gradient and `x_next` the proposed iterate. Configure a fixed step with
`step_size=mu` and momentum with `momentum=beta`.

For `GradientDescent(line_search="armijo")`, each search starts at `mu0=1`.
Lecture 13's example uses `beta=0.8` to reduce the step and `gamma=0.5`
to test sufficient decrease. These are now the defaults. Linear CG uses
its own exact step `alpha_t` along `P_t`, with residual `r_t = A @ x_t - b`.

The [lecture checks](tests/test_lecture_updates.py) compare intermediate
iterates, step sizes, conjugacy and projections against worked examples.
They require only the installed package and NumPy.

## Combined notebook

The notebook first calls the five example modules' reusable `run()` and
`plot(experiment)` functions. It then compares optimizers on MNIST logistic
regression, including GD and full Newton on the regularized objective.
It also covers ball constraints, ridge least squares with linear CG, and
hinge-loss SVM. Both SVM experiments use the subgradient solver defined in
[`examples/svm.py`](examples/svm.py).

```bash
jupyter notebook examples/mnist_optimization.ipynb
```

To execute all cells and save fresh outputs:

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 examples/mnist_optimization.ipynb
```

[`examples/mnist_data.py`](examples/mnist_data.py) loads MNIST and downloads
missing files on the first run. Set `MNIST_DATA_DIR` for cached IDX gzip files
or paired CSV files. Section B0 of the notebook shows how to select digit pairs,
scale the pixels, and build the feature matrices and binary labels.

The default `quick` profile uses short MNIST update budgets. Prefix either
command with `MNIST_PROFILE=full` for full budgets.
The five small examples retain their own fixed settings.

The setup cell accepts `ELLIPSE_DATA` and `SVM_DATA` CSV paths; `None` uses seeded
synthetic data. Optional `FIGURE_DIR` saves the five small-example figures;
MNIST figures remain inline. Relative paths resolve from the repository root.
See [data and execution details](docs/reproducibility.md) for offline inputs,
exact budgets, and the distinction between fresh outputs and historical results.

## Standalone examples

```bash
python examples/quadratics.py
python examples/ellipse_least_squares.py
python examples/rosenbrock.py
python examples/constrained_optimization.py
python examples/svm.py
```

Each script accepts `--plot output.png`. Ellipse and SVM also accept
`--data input.csv`. For reuse, `run()` returns an experiment dictionary containing
a `report`; `plot(experiment)` returns a Matplotlib figure without rerunning the
solver. Ellipse and SVM additionally expose `run(data=...)`.

Smooth solvers use `minimize(fun, grad, x0)`. For full Newton, call
`Newton().minimize(fun, grad, x0, hess=hess)`. Every update takes the entire
Newton step. Gradient descent supports Armijo backtracking.
Projected GD takes `project=`. Linear CG uses `solve(A, b, x0=None)`.
Read each result's `status` and `message`: exhausting an update budget does not
establish convergence. The [theory](docs/theory.md) distinguishes stationarity,
local convergence, and global guarantees for each method.
