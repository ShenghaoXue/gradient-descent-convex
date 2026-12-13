# gradient-descent-convex

Handwritten NumPy optimization algorithms for smooth, constrained, and nonsmooth problems, with reusable example modules and a combined optimization notebook. The package separates reusable algorithms from experiment configuration. [Theory coverage](docs/theory_coverage.md) summarizes the implemented methods, their assumptions, and their mathematical scope.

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

## Requirements and reproducibility

[`pyproject.toml`](pyproject.toml) declares all direct Python dependencies. Install
`.[notebooks]` as above to run the package, all examples (including `--plot`), and
the MNIST notebook. Installing only `.` provides the package and examples without
plots. Pip resolves and installs the supporting dependencies automatically.

| Requirement | Used for |
| --- | --- |
| Python >=3.10 | Interpreter and standard-library data loading |
| NumPy >=1.24 | Arrays, numerical algorithms, and CSV input |
| Matplotlib >=3.7 | Notebook figures and example `--plot` outputs |
| IPython >=8.0 | Notebook Markdown/table display |
| ipykernel >=6.0 | Python notebook kernel |
| notebook >=7.0 | `jupyter notebook` interface |
| nbconvert >=7.0 | Command-line notebook execution |
| nbclient >=0.8, nbformat >=5.9 | Notebook execution and file-format support |
| setuptools >=68 | Build backend; pip installs it in its isolated build environment |

Pandas, SciPy, scikit-learn, and PyTorch are not required. CSV files use
`numpy.loadtxt`; MNIST downloads and gzip/IDX parsing use the Python standard
library. The MNIST mirror's host does not require installing PyTorch.

Reproducing the experiments also requires their inputs:

- The notebook downloads checksum-verified MNIST files on its first run, which
  requires internet access and valid HTTPS certificates. For offline runs, supply
  the four cached IDX `.gz` archives or the paired MNIST CSVs described in
  [data documentation](docs/data.md).
- The ellipse and 2D SVM examples run with seeded synthetic data by default.
  Matching their recorded reference results requires the reference CSVs via `--data`
  or the notebook’s `ELLIPSE_DATA` and `SVM_DATA` settings; those files are not distributed here.
- Use `MNIST_PROFILE=full` for the full benchmark iteration budgets. The
  notebook displays new results; recreating the historical JSON export and its
  reference-output assertions requires the archived exporter linked in
  [benchmark reproduction](docs/benchmark_reproduction.md).

These dependency ranges are not an environment lock. Exact package versions,
Python, platform, and NumPy/BLAS can affect floating-point results and timings.
The [validation report](docs/validation.md) records the original tested versions;
installing the current requirements does not guarantee byte-identical outputs.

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

## Combined examples notebook

The [optimization notebook](examples/mnist_optimization.ipynb) lives alongside the
five example modules in `examples/`. After shared setup, it runs the quadratic,
ellipse, Rosenbrock, projection, and 2D SVM demonstrations through each module’s
`run()` and `plot(experiment)` functions. Their computations are shared with the
standalone commands below.

It then applies the package to MNIST: 0/1 and 4/9 logistic regression, a
matched-objective optimizer comparison, regularized Newton and nonlinear CG,
ball constraints, ridge least squares with both linear-CG variants, and a
nonsmooth SVM extension.

Open the notebook from the repository root and run its cells. The MNIST data section downloads the official train/test IDX data automatically and verifies their published checksums:

```bash
jupyter notebook examples/mnist_optimization.ipynb
```

To execute all cells and save fresh outputs from the command line, use the activated environment:

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 examples/mnist_optimization.ipynb
```

The setup cell provides optional `ELLIPSE_DATA` and `SVM_DATA` CSV paths; `None`
uses each example’s seeded synthetic data. Relative paths resolve from the
repository root. Set `FIGURE_DIR` to save PNGs from the five small demonstrations;
its default `None` displays them inline only. MNIST figures remain inline.

For existing MNIST CSV data, set `MNIST_DATA_DIR` to a directory containing the headerless `mnist_train.csv` and `mnist_test.csv`; relative paths resolve from the repository root. The notebook preserves the official split, selects the first 500 examples of each digit independently within each split, normalizes pixels, and uses column-major image vectors with matching weight displays. See [data documentation](docs/data.md).

For the MNIST sections, the default `quick` profile reduces update budgets, while `MNIST_PROFILE=full` selects the full benchmark budgets. The five small demonstrations use their own fixed settings. Both profiles state their settings and measured results in the output. Full-budget measurements and reference-output comparisons are recorded in [validation](docs/validation.md). These measurements are hardware-dependent; the quick notebook is not a full-budget benchmark reproduction.

## Standalone examples

The same example modules remain runnable separately. Each exposes `run()` to
return an experiment dictionary containing a `report`, and `plot(experiment)`
to create a Matplotlib figure without rerunning the optimization. The ellipse
and SVM modules additionally accept `run(data=...)` for CSV input.

```bash
python examples/quadratics.py
python examples/ellipse_least_squares.py
python examples/rosenbrock.py
python examples/constrained_optimization.py
python examples/svm.py
```

The ellipse and SVM examples support optional reference CSV inputs; their defaults use reproducible synthetic data so a fresh clone is runnable without external files. The reference datasets are not redistributed.

## Interpretation and limits

- Unregularized logistic regression may have no finite minimizer on separable data. A budget-limited run is reported as such. No unknown MNIST optimum is used in Polyak steps.
- The regularized logistic, constrained logistic, ridge, and SVM sections solve distinct problems; their objective values are not interchangeable.
- Linear CG assumes SPD curvature and is used for ridge least squares, not directly for logistic regression. Newton uses a linear solve and reports singular Hessians or non-descent damped directions without silently changing the objective.
- Projected stopping uses the projected-gradient mapping. Nonconvex projections and the Rosenbrock example do not carry convex global-optimality guarantees.
- Hinge SVM uses a subgradient and may have nonmonotone objective history. Its default objective is `0.5 * ||w||² + sum(hinge)` with no intercept.
- Binary classification uses `sign(X @ w)`: zero scores count as errors against either binary label. Test data are used for evaluation, never parameter selection.

See [algorithm details](docs/algorithms.md), the [theory coverage table](docs/theory_coverage.md), and [recorded validation results](docs/validation.md).
