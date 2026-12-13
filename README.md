# gradient-descent-convex

Handwritten NumPy optimization algorithms from DSC 123A / MATH 173A, with small examples and an executed MNIST notebook. The package separates reusable algorithms from experiment configuration. [Course coverage](docs/course_coverage.md) identifies refactored homework code and newly implemented lecture methods.

Python modules live directly in [`src/`](src/). Installing the project maps this folder to the `gradient_descent_convex` package, so existing imports remain valid.

## Install and run

Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks]'
python examples/quadratics.py
```

```python
import numpy as np
from gradient_descent_convex import GradientDescent, Quadratic

problem = Quadratic(np.diag([1.0, 4.0]), np.ones(2))
result = GradientDescent(step_size=0.2, max_iter=1000).minimize(
    problem.fun, problem.grad, np.zeros(2)
)
print(result.x, result.status, result.fun)  # approximately [1, 0.25]
```

## Algorithms

| Algorithm | API | Typical problem |
| --- | --- | --- |
| l2, l1, linf steepest descent | `GradientDescent(geometry=...)` | Smooth objective; optional Armijo/exact search |
| Heavy ball / Nesterov lookahead | `HeavyBall`, `Nesterov` | Smooth objective, constant momentum |
| Projected gradient descent | `ProjectedGradientDescent` | Convex box, ball, halfspace; explicitly nonconvex sphere/sparsity/rank extensions |
| Full / fixed-damped / Armijo Newton | `Newton` | Supplied gradient and Hessian |
| Linear conjugate gradients v0 / v1 | `ConjugateGradient(variant=...)` | Symmetric positive-definite linear systems |
| Supplied conjugate directions | `conjugate_directions` | SPD quadratics, signed exact steps |
| Nonlinear Fletcher–Reeves CG | `NonlinearConjugateGradient` | Smooth objective; descent restart safeguard |
| Subgradient descent | `SubgradientDescent` | Hinge-loss SVM and other supplied subgradients |
| Step rules | `armijo_backtracking`, `exact_quadratic_step`, `polyak_step`, `fixed_horizon_step` | Assumptions and formulas in [algorithm notes](docs/algorithms.md) |

Smooth methods use `minimize(fun, grad, x0)`; Newton also takes `hess=`, and projected GD takes `project=`. Linear CG uses `solve(A, b, x0=None)`; the callable-matvec form also requires `dimension=` in that call. A result records the accepted solution, objective, updates, stopping reason, runtime, evaluation counts, and scalar history beginning at update zero. Set `record_every` to reduce history size and `store_iterates=True` to retain the recorded iterates. `average=True` returns the average of pre-update iterates; best-iterate information includes the final iterate. Reusing a solver starts a fresh run.

## MNIST notebook

The [executed MNIST notebook](notebooks/mnist_optimization.ipynb) covers 0/1 and 4/9 logistic regression, the homework optimizer comparison, regularized Newton and nonlinear CG, ball constraints, ridge least squares with both linear-CG variants, and a nonsmooth SVM extension.

Open the notebook from the repository root and run its cells. It downloads the official train/test IDX data automatically and verifies their published checksums:

```bash
jupyter notebook notebooks/mnist_optimization.ipynb
```

To execute all cells and save fresh outputs from the command line, use the activated environment:

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/mnist_optimization.ipynb
```

Alternatively, set `MNIST_DATA_DIR` to a directory containing the existing headerless `mnist_train.csv` and `mnist_test.csv`. The notebook preserves the official split, selects the first 500 examples of each digit independently within each split, normalizes pixels, and uses column-major image vectors with matching weight displays. See [data documentation](docs/data.md).

The default `quick` profile reduces update budgets, while `MNIST_PROFILE=homework` selects the original long homework budgets. Both profiles state their settings and measured results in the output. Long reproduction measurements and source-output comparisons are recorded in [validation](docs/validation.md). These measurements are hardware-dependent; the quick notebook is not a full-budget homework reproduction.

## Examples

```bash
python examples/quadratics.py
python examples/ellipse_least_squares.py
python examples/rosenbrock.py
python examples/constrained_optimization.py
python examples/svm.py
```

The ellipse and SVM examples support optional original CSV inputs; their defaults use reproducible synthetic data so a fresh clone is runnable without course files. The full original datasets and lecture PDFs are not redistributed.

## Interpretation and limits

- Unregularized logistic regression may have no finite minimizer on separable data. A budget-limited run is reported as such. No unknown MNIST optimum is used in Polyak steps.
- The regularized logistic, constrained logistic, ridge, and SVM sections solve distinct problems; their objective values are not interchangeable.
- Linear CG assumes SPD curvature and is used for ridge least squares, not directly for logistic regression. Newton uses a linear solve and reports singular Hessians or non-descent damped directions without silently changing the objective.
- Projected stopping uses the projected-gradient mapping. Nonconvex projections and the Rosenbrock example do not carry convex global-optimality guarantees.
- Hinge SVM uses a subgradient and may have nonmonotone objective history. Its default objective is `0.5 * ||w||² + sum(hinge)` with no intercept.
- Homework classification uses `sign(X @ w)`: zero scores count as errors against either binary label. Test data are used for evaluation, never parameter selection.

See [algorithm details](docs/algorithms.md), the [course coverage table](docs/course_coverage.md), and [recorded validation results](docs/validation.md).
