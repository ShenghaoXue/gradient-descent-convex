# Release validation

This report records validation of the original release on December 12, 2026.
Test files and the GitHub Actions workflow were subsequently removed during
workspace cleanup; the
[original test suite](https://github.com/ShenghaoXue/gradient-descent-convex/tree/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests)
remains available in Git history.

## Installation and numerical checks

- Created an isolated Python 3.13.1 virtual environment without system site packages.
- Installed the package with notebook dependencies and pytest.
- **78 tests passed**, including finite-difference gradients/Hessians, extreme
  logistic margins, all solver families, both CG recurrences, exact-search FR/CG
  agreement, signed conjugate directions, projection feasibility, large finite
  projection inputs, hinge subgradient inequalities, failure statuses, and MNIST
  fixture preprocessing. The suite did not download MNIST.
- The isolated environment used NumPy 2.5.5 and pytest 9.2.0. The original
  development environment used NumPy 2.4.1; its numerical tests also passed.
- Executed all five example scripts with the isolated installation. Separately
  generated and visually inspected each example's PNG output with Matplotlib's
  noninteractive Agg backend.
- GitHub Actions passed the numerical suite and all five data-independent
  examples on Python 3.10 and 3.13 before the original merge. The
  [original workflow](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/.github/workflows/tests.yml)
  is retained in Git history; it is no longer active.

## MNIST notebook and data

The quick notebook from the original release ran from a fresh kernel using the isolated
environment's interpreter, NumPy 2.5.5 and Matplotlib 3.11.2. All **9 code cells**
executed without error, with **8 embedded figures**. The figures and result
tables were inspected. The six required experiment sections use imported
package solvers; notebook helpers only configure experiments, summarize results,
and plot. The current [combined notebook](../examples/mnist_optimization.ipynb)
also calls the five small example modules before these MNIST sections; the cell
and figure counts above describe the original release.

The combined notebook subsequently completed all **15 code cells** with **13
embedded figures** in the quick profile. All five reusable example APIs and
their standalone commands matched the earlier numerical reports, excluding
elapsed times. Setup was checked from both the repository root and `examples/`,
including optional CSV paths and saving example figures.

All four downloaded IDX archives passed their published MD5 checksums. Their
60,000 training images/labels and 10,000 test images/labels exactly matched the
local reference CSVs, row for row. Downloads and CSVs are excluded from Git.
The notebook uses the first 500 images per digit independently in each split.

Quick-run extension checks included:

- Regularized logistic Newton reached gradient norm approximately `4.22e-9`
  in 6 updates; the regularization is `lambda=0.01` on every weight.
- Both ridge-CG variants reached the configured relative residual tolerance;
  true residual norms were approximately `1.08e-8` (v0) and `9.00e-9` (v1).
- Ball-constrained GD reached the radius-1 boundary, remained feasible, and
  reported its projected mapping norm separately from the raw gradient.
- Budget-limited methods report `max_iter`, not an unsupported convergence claim.

The quick notebook is deliberately a short demonstration. The separate full
benchmark reproduction ran both 100,000-update logistic baselines and all six
10,000-update 4/9 comparisons. **All eight runs matched the available saved
reference metrics** within their printed precision. See
[the measured table](benchmark_reproduction.md) and
[parameters, timings, evaluation counts and sampled scalar histories](benchmark_results.json).

## Original-data example checks

The ellipse and SVM checks used reference CSVs that are not redistributed:

| Example | Independently reproduced result |
| --- | --- |
| Ellipse least squares | Coefficients `(0.5001246291, 1.9946352865)`, squared-error loss `0.4641019944`, 406 updates |
| Convex box | Solution `(1,1)`, objective 1, projected stationarity at update 155 despite nonzero gradient |
| Rosenbrock | Full Newton: 6 updates; original Armijo GD: 5,964; fixed GD: original 20,000-update cap |
| 2D SVM | Weights `(0.2531426600, 1.2569306948)`, error `0.005`, margin `1.5598574224`, 1,000 updates |

The default ellipse and SVM examples use labeled seeded fixtures when original
CSVs are unavailable. Their optional `--data` arguments reproduce these checks.

## Re-run

From the repository root with the installed virtual environment activated:

```sh
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 examples/mnist_optimization.ipynb
```

The notebook downloads and verifies missing MNIST data automatically. This
command saves fresh notebook outputs. Prefix it with `MNIST_PROFILE=full`
to select the full budgets. It displays new measurements without regenerating
the historical JSON export or repeating the original reference-output assertions;
the [archived export tools](https://github.com/ShenghaoXue/gradient-descent-convex/tree/ffdf5af7263916375093853c902a1fa26f5e00c9/scripts)
are preserved in Git history.
Runtime varies with hardware, NumPy/BLAS versions, threading, and diagnostics.
