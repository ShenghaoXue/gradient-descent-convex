# Full-budget benchmark reproduction

Executed on December 12, 2026 from a clean process using the package solvers,
the local reference MNIST CSVs, and the first 500 images per digit independently
from each official split. The 0/1 and 4/9 tasks each have 1,000 training and
1,000 test examples, 784 column-vectorized normalized pixels and no intercept.
All runs start at zero. No test error was used to choose parameters.

Environment: Python 3.13.1, NumPy 2.4.1, package 0.1.0;
BLAS thread limits set to 1. Elapsed time measures each solver call and its
diagnostics; it excludes loading and final reporting. Timings are hardware dependent.

| Digits | Method | Updates | Loss | Train error | Test error | Seconds | f / g evaluations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0/1 | Fixed GD baseline | 100,000 | 0.021076926 | 0.002 | 0.000 | 11.099 | 100001 / 100001 |
| 4/9 | Fixed GD baseline | 100,000 | 0.170152602 | 0.035 | 0.065 | 11.142 | 100001 / 100001 |
| 4/9 | Fixed GD comparison | 10,000 | 0.446269001 | 0.081 | 0.126 | 1.108 | 10001 / 10001 |
| 4/9 | Armijo GD | 10,000 | 0.018918837 | 0.002 | 0.064 | 1.571 | 20001 / 10001 |
| 4/9 | l1 GD | 10,000 | 0.665960190 | 0.525 | 0.536 | 1.110 | 10001 / 10001 |
| 4/9 | linf GD | 10,000 | 0.685492538 | 0.210 | 0.283 | 1.141 | 10001 / 10001 |
| 4/9 | Heavy ball | 10,000 | 0.004715455 | 0.000 | 0.066 | 1.127 | 10001 / 10001 |
| 4/9 | Nesterov | 10,000 | 0.004716443 | 0.000 | 0.066 | 1.803 | 10001 / 20001 |

All runs completed their requested budget and report `max_iter`, not convergence.
Final gradient norms, full parameters, evaluation counts and compact scalar
histories are recorded in [benchmark_results.json](benchmark_results.json).

Every available saved reference loss and classification error matched at its
displayed precision (loss tolerance 5e-6; error tolerance 1e-12). The stable
`logaddexp`/sigmoid implementation matches the saved values while avoiding
overflow-prone exponential expressions. No material differences were found.

The l1 run chose feature 427 for all 10,000 updates: with column-major feature
order this is image row 7, column 15 (zero based), matching the saved heatmap.
The 4/9 smoothness bound is 20.124556551, so momentum step size is
0.049690535911, with beta 0.9.

Reference outputs were retained from earlier local experiment notebooks.
This rerun independently checked those measurements using the reusable package
solvers.

To run the same baseline and comparison budgets in the notebook, launch it from
the repository root and run all cells:

```sh
MNIST_PROFILE=full jupyter notebook notebooks/mnist_optimization.ipynb
```

The notebook displays new measurements; it does not regenerate the historical
JSON export or run the original reference-output assertions. The
[archived export tools](https://github.com/ShenghaoXue/gradient-descent-convex/tree/ffdf5af7263916375093853c902a1fa26f5e00c9/scripts)
remain available in Git history.
