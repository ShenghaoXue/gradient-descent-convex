# Reproducibility

The [theory guide](theory.md) states mathematical guarantees; this page covers execution and numerical evidence.

## Environment

In an activated virtual environment, run `python -m pip install -e '.[notebooks]'` from the repository root.
[`pyproject.toml`](../pyproject.toml) covers every direct Python dependency:

| Requirement | Purpose |
| --- | --- |
| Python >=3.10 | Interpreter and standard-library data loading |
| NumPy >=1.24 | Numerical algorithms, arrays, and CSV input |
| Matplotlib >=3.7 | Notebook and example figures |
| IPython >=8.0; ipykernel >=6.0 | Notebook display and Python kernel |
| notebook >=7.0 | Interactive notebook interface |
| nbconvert >=7.0; nbclient >=0.8; nbformat >=5.9 | Notebook execution and format support |
| setuptools >=68 | Build backend, installed by pip's isolated build environment |

Installing only `.` supports the package and examples without plotting. Pip
installs transitive dependencies automatically. Pandas, SciPy, scikit-learn, and
PyTorch are unnecessary: CSV input uses `numpy.loadtxt`; downloads and gzip/IDX
parsing use Python's standard library. Version ranges are not a lockfile.
Python, dependency versions, platform, and BLAS affect numerical results and timing.

## Data

MNIST support now lives in `examples/`. The package no longer exports the
MNIST helpers or provides `gradient_descent_convex.datasets`. After the
[notebook](../examples/mnist_optimization.ipynb) setup cell adds `examples/`
to the import path, section B0 imports `load_mnist` from `mnist_data` and
defines the binary tasks, pixel transformations, and display sampling.

The notebook defaults to `data/mnist` and downloads missing files from the
[MNIST mirror](https://ossci-datasets.s3.amazonaws.com/mnist/) over HTTPS.
Set `MNIST_DATA_DIR` to use another directory. For an offline run, supply all four
archives: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`,
`t10k-images-idx3-ubyte.gz`, and `t10k-labels-idx1-ubyte.gz`.
Their published MD5 checksums are recorded in [`examples/mnist_data.py`](../examples/mnist_data.py).
Downloads are staged and verified before use; cached gzip files are rechecked,
and a corrupted cache raises an error. Uncompressed IDX files alone do not
prevent downloads with the notebook's `download=True` setting.

Alternatively supply **both** `mnist_train.csv` and `mnist_test.csv`: headerless
rows containing an integer digit label followed by 784 integer pixels in
`[0,255]`, in row-major image order. The loader prefers a complete CSV pair and
rejects a partial pair. No dataset files are committed. Initial downloading
requires internet access and valid HTTPS certificates; offline input avoids it.

The official 60,000/10,000 train/test split stays separate. Each binary task
(0/1 or 4/9) selects the first 500 examples of each digit independently in each
split, with the lower digit labeled -1 and grouped first. Features are divided
by 255 and vectorized by image columns; `feature_image(w)` restores image layout.
Each task has 1,000 training and 1,000 test samples, 784 weights, zero initialization,
and no intercept. `sign(X @ w)` classifies samples; zero scores count as errors.
Parameters are chosen independently of test error. Seed 123 controls display
sampling and synthetic examples; MNIST selection and solver updates are deterministic.

Ellipse and 2D SVM examples use seeded synthetic data by default. To reproduce
reference-data results, provide undistributed CSVs with `--data` or notebook
settings `ELLIPSE_DATA` and `SVM_DATA`: headerless `x,y` and `x1,x2,label` columns,
respectively, with SVM labels -1/+1. Relative notebook paths resolve from the
repository root. `FIGURE_DIR` optionally exports the five small-example plots;
MNIST plots remain inline.

## Execution and budgets

Open `examples/mnist_optimization.ipynb` from the root or `examples/`; execute and save outputs from the root with:

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 examples/mnist_optimization.ipynb
```

Prefix the command with `MNIST_PROFILE=full` for full budgets. The default is
`quick`; both profiles use 500 examples per digit per split. Budgets are maximum
accepted updates, so a stopping criterion may end a run earlier.

| Profile | Baseline | Comparison | Smooth | Full Newton | Projected | CG | SVM | Record every |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| quick | 200 | 200 | 150 | 8 | 200 | 100 | 500 | 5 |
| full | 100,000 | 10,000 | 2,000 | 25 | 3,000 | 300 | 5,000 | 100 |

The five small examples have fixed settings. [Rosenbrock](../examples/rosenbrock.py)
uses a coefficient of 200 and compares full Newton with fixed-step GD and
Armijo GD. MNIST extensions use logistic regularization 0.01, ball radius 1,
and ridge regularization 0.1.
Regularized logistic, constrained logistic, ridge, and hinge SVM are distinct
objectives; compare losses only for matching problems. Unregularized logistic
regression on separable data may lack a finite minimizer.

## Solver results

Smooth methods use `minimize(fun, grad, x0)`, with `hess=` for Newton and
`project=` for projected GD. Linear CG uses `solve(A, b, x0=None)`. Callable
matrix products also require `dimension=`. Reusing a solver starts a fresh run.

`Newton` takes its configuration by keyword, for example `Newton(max_iter=8, tol=1e-7)`.
Each update solves one Hessian system and records `step_size=1.0`. The initial
record has `step_size=0.0`. An uninterrupted run of `T` updates uses `T` Hessian
evaluations and `T + 1` evaluations each of the objective and gradient.

Armijo GD defaults to `mu0=1`, `beta=0.8` and `gamma=0.5`. To reproduce
the previous defaults, set `line_search_options` to
`dict(mu0=1, beta=0.5, gamma=1e-4, max_backtracks=50)`. The default
`max_backtracks=170` allows up to 170 reductions after the initial trial.
The search stops before testing a step below `min_step=1e-16`.
The Rosenbrock example uses `beta=0.5` and `gamma=0.2`. The MNIST
comparison uses `mu0=0.1` with the default `beta` and `gamma`.
The historical benchmark keys `initial_step`, `shrink` and `c` remain aliases
for `mu0`, `beta` and `gamma`, respectively.

Use `project_sparse(x, s=2)` to keep the two largest magnitudes or
`project_low_rank(X, r=1)` for a rank-one approximation. The previous
keywords `k` and `rank` still work. A matrix coordinate halfspace accepts
a flat index or a single `(row, column)` pair.

The 2D and MNIST hinge-loss experiments share the subgradient solver in
[`examples/svm.py`](../examples/svm.py). Its `minimize(objective, x0)` method
takes a `HingeSVM` objective and uses its `subgrad` method for each update.

`OptimizeResult.x` is the last accepted point, `fun` its objective, and `nit` the
accepted update count. Read `status` and `message` with `success`: `max_iter`
means the budget was exhausted; `stationary` is not a global-optimality certificate.
Invalid configuration raises `ValueError`; numerical failures have distinct statuses.
Smooth methods stop on gradient norm, CG on true residual norm at most
`max(tol, rtol * ||b||)`, and projected GD on its projected-gradient mapping.
A nonzero selected subgradient does not exclude nonsmooth optimality.

History includes the initial and final points. Each record's `step_size` is zero
at the start and then gives the step that reached that point. For CG this is
the signed step along the search direction. CG records `residual_norm` and
projected GD records the mapping norm in `projected_grad_norm`.

`record_every` samples intermediate records without changing updates.
`store_iterates=True` retains aligned iterates.
`best_x`/`best_fun` include initial and final points. `average=True` averages
pre-update points through update `nit - 1` (or returns the initial point if no
update occurs), independently of history sampling. Evaluation counters include
rejected line-search trials and stopping diagnostics; CG counts matrix products.
Solver timing includes diagnostics, excluding data loading and final reporting.

## Recorded validation

Run `python -m unittest discover -s tests -v` from the repository root.
The [optimizer tests](../tests/test_optimizer_updates.py) cover Armijo
backtracking, Newton steps, momentum, CG and projections. They also check
that projected GD stops at a constrained boundary with a nonzero gradient.

Both notebook profiles ran with cached IDX archives after the notation
update. Each executed 18 code cells and generated 12 figures. Full Newton
converged in six updates on regularized logistic regression. On ridge
regression both CG versions reached an objective of 0.116307 to six decimals.

### Earlier validation and benchmark data

The original December 12, 2026 release passed **78 numerical tests** in an isolated Python
3.13.1 environment with NumPy 2.5.5 and pytest 9.2.0 (also checked with NumPy 2.4.1).
Checks covered derivatives, extreme logistic margins, all solver families,
projections, failure statuses, and MNIST fixtures. That suite was later removed.
The [archived suite](https://github.com/ShenghaoXue/gradient-descent-convex/tree/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests)
and [previous Python 3.10/3.13 workflow](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/.github/workflows/tests.yml) remain in Git history.

Both profiles completed **18 code cells** and produced **12 figures** with
Python 3.13.1, NumPy 2.4.1, and Matplotlib 3.10.8. The saved quick run used
cached IDX archives. The full run used paired CSVs. Both formats produced
identical feature matrices, labels, and row indices for each task and split.
The 2D and MNIST SVM runs reproduced the same weights at every
recorded update after the solver moved into the example.

Earlier checks covered optional CSVs, figure export, and setup from both
supported directories. All four IDX checksums passed, and all 70,000
image/label pairs matched reference CSVs.

The six retained full-budget logistic runs used Python 3.13.1, NumPy 2.4.1,
package 0.1.0, and one BLAS thread. Each reached its update budget (`max_iter`).

| Digits | Method | Updates | Loss | Train error | Test error | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0/1 | Fixed GD baseline | 100,000 | 0.021076926 | 0.002 | 0.000 | 11.099 |
| 4/9 | Fixed GD baseline | 100,000 | 0.170152602 | 0.035 | 0.065 | 11.142 |
| 4/9 | Fixed GD comparison | 10,000 | 0.446269001 | 0.081 | 0.126 | 1.108 |
| 4/9 | Armijo GD | 10,000 | 0.018918837 | 0.002 | 0.064 | 1.571 |
| 4/9 | Heavy ball | 10,000 | 0.004715455 | 0.000 | 0.066 | 1.127 |
| 4/9 | Nesterov | 10,000 | 0.004716443 | 0.000 | 0.066 | 1.803 |

Available reference metrics matched displayed precision (loss tolerance `5e-6`,
error tolerance `1e-12`). [benchmark_results.json](benchmark_results.json) retains
exact parameters, gradient norms, evaluation counts, timings, and sampled histories.
The notebook displays fresh results; it **does not regenerate this historical JSON**
or run its original reference assertions. [Archived export tools](https://github.com/ShenghaoXue/gradient-descent-convex/tree/ffdf5af7263916375093853c902a1fa26f5e00c9/scripts)
remain available. Timings depend on hardware, numerical libraries, and diagnostics.
