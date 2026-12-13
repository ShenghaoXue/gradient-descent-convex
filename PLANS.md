# Plan: organize and publish gradient-descent-convex

## Goal and current state

Turn the optimization code from the DSC 123A / MATH 173A homework into a reusable Python package in [ShenghaoXue/gradient-descent-convex](https://github.com/ShenghaoXue/gradient-descent-convex). Implement algorithms in `.py` files and demonstrate them through an import-based MNIST `.ipynb` notebook. Include every optimization method taught in the available course materials, including methods discussed in lectures but not implemented in the homework notebooks.

This document is the planning deliverable. Implementation, notebook execution, and GitHub publication are subsequent work; they have not been performed by writing this plan.

Inspected on December 12, 2026:

- The remote repository uses `main` and currently contains a title-only `README.md` and a Python `.gitignore`.
- The local course folder is not a Git checkout. Keep the original homework files intact and build in a separate checkout of the target repository.
- Completed implementations exist in `hw2.ipynb`, `HW3_Coding.ipynb`, `HW4/HW4_Q3.ipynb`, `HW4/HW4_Q4.ipynb`, `HW4/HW4_Optional_Q7.ipynb`, and `HW5_Coding.ipynb` through `HW7_Coding.ipynb`.
- The top-level `HW4_Q4.ipynb` is an incomplete starter. Use the completed notebook inside `HW4/` as the MNIST source.
- Local MNIST training and test CSVs exist in `HW4/`. Treat them as local data, not repository contents.

## Architecture decision

**Use lightweight classes for distinct iterative solvers.** Each class owns its configuration and exposes a consistent entry point. Keep iteration state local to each run so reusing a solver cannot accidentally carry momentum, directions, or history into another experiment.

Use one `GradientDescent` class with an explicit `geometry="l2" | "l1" | "linf"` option because these methods share the same loop and differ in their steepest-descent direction. Give `HeavyBall`, `Nesterov`, `ProjectedGradientDescent`, `Newton`, `ConjugateGradient`, `NonlinearConjugateGradient`, and `SubgradientDescent` separate classes because their updates, inputs, or stopping rules differ. Implement the supplied-direction conjugate method as a small educational function.

Keep line searches, step-size rules, and projections as reusable functions. Backtracking selects a step size; it is not a separate optimizer. Avoid a deep inheritance hierarchy: share validation, result/history dataclasses, and small helpers without hiding the update equations behind a general framework.

Use NumPy for the numerical implementations. Use Matplotlib and Jupyter for demonstrations, and pytest for numerical correctness checks. Package plotting and notebook dependencies as optional extras. Keep handwritten optimization loops; library solvers may be used as validation references only.

## Course coverage and source map

Notebook cell numbers below are zero-based JSON cell indices. Lecture references refer to the local `MATH_173A_2026_lecNN.pdf` files. These local references document provenance; the public repository should include written descriptions and references rather than copies of all course PDFs.

| Method or supporting algorithm | Existing source / course evidence | Planned implementation and demonstration |
| --- | --- | --- |
| Fixed-step Euclidean GD | `hw2.ipynb` cell 3; `HW3_Coding.ipynb` cell 2; HW4 Q4; lectures 9-13 | `GradientDescent(geometry="l2")`; ellipse least squares, quadratics, MNIST logistic regression |
| Armijo backtracking | `HW3_Coding.ipynb` cell 3; `HW5_Coding.ipynb` cells 5, 16; lecture 13 pp. 1-2 | Standalone `armijo_backtracking`; compose with GD, damped Newton, and nonlinear CG |
| Exact quadratic line search | `HW4/HW4_Optional_Q7.ipynb` cell 3; HW4 Q6-Q7; lecture 25 | `exact_quadratic_step`; compare all three GD geometries on SPD quadratics |
| Polyak step size | HW3 Q2, theoretical derivation; no notebook implementation found | `polyak_step` requiring a supplied true optimum value; demonstrate on a quadratic with known minimum |
| Lipschitz-convex fixed-horizon step and iterate averaging | Lectures 10 pp. 3-4 and 12 p. 1 | Support `eta=R/(L*sqrt(T))`; expose best and averaged iterates when requested, with the relevant assumptions documented |
| l1 steepest descent / greedy coordinate descent | `HW5_Coding.ipynb` cell 21; lecture 15 p. 3 | `GradientDescent(geometry="l1")`; MNIST loss and coordinate-selection heatmap |
| linf steepest descent | `HW5_Coding.ipynb` cell 19; lecture 15 p. 3 | `GradientDescent(geometry="linf")`; MNIST comparison |
| Projected GD with convex constraints | `HW4/HW4_Q3.ipynb` cell 1; lectures 17 and 27 | `ProjectedGradientDescent`; box, Euclidean-ball, and coordinate-halfspace projection helpers; HW4 box problem and constrained MNIST logistic loss |
| Heavy-ball momentum | `HW6_Coding.ipynb` cell 4 and quadratic loop in cell 9 | `HeavyBall`; MNIST and HW6 diagonal quadratics |
| Nesterov accelerated GD | `HW6_Coding.ipynb` cell 5 and quadratic loop in cell 9 | `Nesterov`; preserve the course's lookahead-gradient update and configurable constant momentum |
| Newton, full-step and damped | `HW5_Coding.ipynb` cell 2 implements full-step Newton; lecture 21 pp. 1, 5 covers damping/backtracking | `Newton` with full, fixed-damped, and Armijo modes; HW5 Rosenbrock example and regularized MNIST logistic loss |
| Conjugate-direction method | Lecture 25 pp. 1-2; no notebook implementation found | `conjugate_directions(A, b, directions, x0, ...)`; supplied A-conjugate directions and exact line searches on a small SPD quadratic |
| Linear conjugate gradients, versions 0 and 1 | `HW7_Coding.ipynb` cell 2 implements version 1 for diagonal A; lecture 25 p. 3 defines both | `ConjugateGradient(variant="v0")` and `variant="v1"`; general SPD matrix or matvec, arbitrary b and x0; HW7 quadratics and MNIST ridge least squares |
| Nonlinear Fletcher-Reeves CG | Lecture 26 p. 5; no notebook implementation found | `NonlinearConjugateGradient`; gradient-norm-ratio beta, line search, and documented descent-direction restart; MNIST logistic loss |
| Subgradient descent / hinge-loss SVM | `HW7_Coding.ipynb` cells 10, 12; HW7 Q5 | `SubgradientDescent`; preserve HW7's hinge-loss convention and reproduce its two-dimensional SVM example; add a labeled MNIST SVM experiment |
| Projected GD with nonconvex constraints | HW4 Q2: unit sphere; lecture 27 pp. 5-8: sparsity and low rank | Reuse `ProjectedGradientDescent` with sphere, hard-threshold, and truncated-SVD projections; small runnable examples and feasibility checks |

Do not omit the lecture-only rows simply because there is no existing homework implementation. Record newly implemented methods separately from refactored homework code in `docs/course_coverage.md`.

SGD is explicitly deferred to the next course in lecture 19 p. 3. BFGS/Broyden are mentioned but explicitly not covered in lecture 21 p. 5. No implemented course algorithm for Adam or proximal gradient was found. These are outside the required initial release. Reconcile the final inventory against all available notes before declaring coverage complete.

## Target repository layout

```text
gradient-descent-convex/
  README.md
  PLANS.md
  pyproject.toml
  .gitignore
  src/gradient_descent_convex/
    __init__.py
    results.py                 # OptimizeResult and scalar iteration records
    validation.py              # Shared input and numerical checks
    gradient_descent.py         # l2, l1, and linf directions
    momentum.py                 # HeavyBall and Nesterov
    projected_gradient.py
    newton.py
    conjugate_gradient.py       # Linear v0/v1, nonlinear FR, conjugate directions
    subgradient.py
    line_search.py              # Armijo and exact quadratic line search
    step_sizes.py               # Polyak and fixed-horizon rule
    projections.py             # Convex and explicitly nonconvex projections
    objectives.py              # Quadratic, least squares, logistic, hinge SVM
    datasets.py                 # MNIST loading, selection, and preprocessing
  notebooks/
    mnist_optimization.ipynb
  examples/
    quadratics.py
    ellipse_least_squares.py
    rosenbrock.py
    constrained_optimization.py
    svm.py
  scripts/
    download_mnist.py
  docs/
    course_coverage.md
    algorithms.md
    data.md
  tests/
    test_derivatives.py
    test_solvers.py
    test_line_search.py
    test_projections.py
    test_mnist_preprocessing.py
  .github/workflows/
    tests.yml
```

Preserve and extend the existing `.gitignore`. Ignore local datasets, download caches, environments, checkpoints, and bulky experiment output. Commit the executed demonstration notebook with compact plots and summaries. Keep full trajectories optional and out of version control.

## API and mathematical requirements

- Smooth solvers expose `minimize(fun, grad, x0, ...) -> OptimizeResult`. Newton additionally requires `hess`; projected GD requires `project`; subgradient descent takes a `subgrad` callable. Configuration such as step size, momentum, tolerance, and maximum iterations lives on the solver.
- Linear CG exposes `solve(A, b, x0=None) -> OptimizeResult`. Accept a dense matrix or a matrix-vector callable with an explicit dimension. Document the SPD requirement; check symmetry for matrix inputs and detect nonpositive search curvature during iteration. Do not present it as a generic logistic-loss optimizer.
- Results contain the solution, objective value when applicable, update count, success/status/message, elapsed time, evaluation counts, and a scalar history that includes cumulative elapsed time for each recorded point. Record the initial state at index 0. Full iterate storage is opt-in; record coordinate counts for the l1 heatmap without storing every weight vector.
- Set a hard iteration budget and detect nonfinite values. Distinguish convergence, iteration limit, failed line search, and invalid curvature. Smooth methods use gradient-based stopping; CG uses an absolute/relative residual tolerance. Convex projected GD uses the projected-gradient mapping, not raw gradient norm. For nonsmooth or nonconvex projected cases, report the actual stopping criterion without claiming a global optimum.
- Preserve the course directions: l2 is `-g`; l1 is `-g[j] * e_j` with `j=argmax(abs(g))`; linf is `-norm(g, 1) * sign(g)`. Break coordinate ties by the smallest index. linf descent is not unscaled sign descent.
- Heavy ball evaluates the gradient at the current point. Nesterov first forms `z=x+beta*(x-x_previous)` and then updates `x_next=z-eta*grad(z)`. Initialize `x_previous=x0` and do not silently substitute another acceleration variant.
- Armijo accepts a descent direction p and checks `f(x+alpha*p) <= f(x)+c*alpha*dot(g,p)`. Validate parameters, cap reductions, enforce a minimum step, reset the initial trial step as configured, and report failure explicitly. A zero gradient should stop before line search.
- Exact quadratic line search uses `alpha=-dot(g,p)/dot(p,A@p)`. Check denominators. The supplied-conjugate-direction method minimizes over a signed scalar; do not incorrectly require its caller-supplied directions to already point downhill.
- Polyak uses `(f(x)-f_star)/dot(g,g)` with a known optimum value, checking stationary points first. Do not substitute a guessed MNIST optimum. Distinguish an L-Lipschitz function from an L-smooth function when documenting step rules.
- Preserve both linear-CG recurrences from lecture 25. For nonlinear FR, use the ratio of successive squared gradient norms. With Armijo, restart to `-g` if a direction fails a documented descent check. State this safeguard as an implementation choice; the lecture does not establish a general nonlinear-CG convergence theorem.
- Newton solves `H p = -g` with a linear solver rather than forming an inverse. Surface singular-Hessian failures in the faithful full-step mode. Document any curvature regularization or fallback in safeguarded modes; never silently change the objective or claim such a fallback is an exact Newton step.
- Use stable logistic loss (`logaddexp`) and stable sigmoid/gradient calculations from HW5. Remove HW6's overflow-prone exponential formulas. Implement and verify a matching Hessian for the Newton demonstration.
- For SVM, distinguish a valid hinge subgradient from an everywhere-defined smooth gradient. Preserve the homework objective `0.5*||w||^2 + sum(max(0, 1-y*(X@w)))`; explicitly document any alternative averaging or penalty parameter.
- Separate convex projections from nonconvex ones in documentation. Define deterministic choices at the sphere origin and sparse ties, and test rank-cutoff behavior. Low-rank projection uses truncated SVD and the Frobenius metric. Generic projected code should support matrix-shaped iterates or an explicit reshape adapter.

## MNIST notebook specification

The notebook imports every reusable algorithm, objective, loader, and projection from the package. Its cells contain experiment configuration, calls, plots, tables, and explanation; they do not duplicate optimization loops.

### Data and reproducibility

1. Load the existing headerless CSV format (label plus 784 pixels) from a configurable data directory. Provide a downloader for the published MNIST IDX train/test files so a fresh clone does not depend on this machine. Record the verified source URLs, checksum verification, format, and conversion in `docs/data.md`; cache downloads locally.
2. Preserve the official training/test split. Select the first 500 examples per digit independently from the training and test files. Do not merge the files and repartition them.
3. Reproduce both tasks: digits 0 versus 1 (`0 -> -1`, `1 -> +1`) and digits 4 versus 9 (`4 -> -1`, `9 -> +1`). Normalize pixels to floating point values in `[0,1]` and preserve column-major vectorization. Display weights/counts with the matching inverse reshape.
4. Show one seeded sample of each digit and its original index. Initialize homework comparison weights to zero, without an intercept. Derive label array lengths from the selected data and reject insufficient class counts.
5. Add a small default quick-run profile and an explicit homework profile. Record dataset counts, parameters, seed, package versions, and run profile in output. Do not describe a truncated quick run as a reproduction of the homework iteration budget.

### Experiment sections

| Section | Objective and methods | Required output |
| --- | --- | --- |
| Homework baseline | Mean unregularized logistic loss; 0/1 and 4/9 fixed GD | Loss curves, training/test classification errors, weight images |
| Homework optimizer comparison | Same 4/9 logistic objective; fixed GD, Armijo GD, l1 GD, linf GD, heavy ball, Nesterov | Loss versus updates and elapsed time; runtime/evaluation counts; coordinate-selection heatmap |
| Additional smooth methods | Explicitly L2-regularized 4/9 logistic loss; GD reference, damped Newton, nonlinear FR CG | Matched objective/initialization, loss and gradient norm, errors, update and evaluation counts; disclose regularization strength |
| Constrained extension | Logistic loss constrained to a stated Euclidean ball; projected GD | Loss, feasibility, projected-gradient norm, classification error; clearly identify the changed optimization problem |
| Linear-CG extension | MNIST ridge least squares: `0.5*norm(Xw-y)^2/N + lambda*norm(w)^2/2`, `lambda>0` | Linear CG v0/v1 and GD; normal-equation residual, objective, runtime, classification error; explain why this is a quadratic instead of logistic regression |
| Nonsmooth extension | MNIST hinge-loss SVM with the documented penalty convention | Subgradient objective/error histories and final metrics; avoid assuming monotone loss |

Use the HW6/HW7 synthetic quadratics to demonstrate supplied conjugate directions, known-optimum Polyak steps, and exact line searches. Use the small constrained example script for sphere/sparse/low-rank PGD. These remain part of the package and coverage checklist even though they do not belong in a single logistic-loss comparison chart.

For the MNIST ridge experiment, pass `A=X.T@X/N + lambda*I` and `b=X.T@y/N` to linear CG, or use the equivalent matrix-vector product. Positive regularization ensures SPD even when pixel columns are redundant or zero. Keep the original Rosenbrock example explicitly labeled nonconvex despite the repository's name.

The homework profile should preserve the original settings:

- Fixed logistic GD: step `1e-4`; the completed HW4/HW5 notebooks use 100,000 updates.
- Armijo logistic GD: 10,000 updates, initial step `0.1` each iteration, shrink factor `0.8`, Armijo constant `0.5`.
- linf GD: step `1e-8`, 10,000 updates; l1 GD: step `1e-4`, 10,000 updates.
- Heavy ball and Nesterov: 10,000 updates, `beta=0.9`, `eta=1/L_bound` with `L_bound=||X||_F^2/(4N)`.

Record any practical settings separately. Regularization for Newton makes its Hessian positive definite when applied to every optimized weight; it changes the objective, so comparisons in that section must use the same regularized loss. Include a bounded quick profile for its more expensive solves.

Report loss, train/test classification error, relevant stationarity/residual metric, updates, elapsed time, evaluation counts, and stopping reason. Preserve `sign(Xw)` in the homework profile, documenting that a zero score gives 0 and counts as an error against either binary label. Select parameters using training or a training-derived validation split, never the held-out test data. Do not invent a known optimum or claim a finite minimizer for potentially separable unregularized logistic regression. Clip only displayed log-scale values, not raw metrics or iterates.

## Validation and acceptance criteria

Numerical correctness checks are necessary for this refactor; merely importing the modules is insufficient.

- Check analytic gradients/Hessians against finite differences on small inputs, including extreme-margin stability checks for logistic loss.
- Compare GD, momentum, Newton, both linear-CG variants, and supplied conjugate directions with known SPD-quadratic solutions. Include the HW6/HW7 `A=diag(1,...,n), b=1` cases for `n=20,100`. Test the two-step momentum/Nesterov examples from HW6 Q2 to catch lookahead mistakes.
- Check linear CG against a direct linear solve on a small dense SPD system, stopping at tolerance rather than exact zero. Verify nonlinear FR agrees with linear CG on an SPD quadratic under exact line search, within numerical tolerance.
- Verify accepted Armijo steps satisfy the condition; test invalid directions and exhausted searches. Verify exact-search and Polyak formulas on problems with known answers, including initialization at the optimum.
- Validate box/ball/halfspace projection feasibility and idempotence; reproduce HW4's box-constrained solution `(1,1)`. Check sphere-origin handling, sparse cardinality/ties, and low-rank rank/error against a known SVD example. Do not apply convex convergence guarantees to the nonconvex sets.
- Verify the hinge subgradient at active/inactive margins and a valid choice at the kink. Test update budgets and honest status reporting rather than requiring nonsmooth loss to decrease at every step.
- Test MNIST label mappings, per-class selection, normalization, vectorization round trips, and split separation with tiny fixtures. Keep tests independent of downloading the full dataset.
- Execute every example and run the MNIST notebook from a fresh kernel in the quick profile after installation. Run the longer homework comparisons as a release reproduction step, record actual timings/results, and investigate material differences from the saved source notebook outputs.
- Run unit tests in GitHub Actions without a full MNIST download. Before publication, inspect notebook outputs for errors and ensure all reusable optimization code is imported from `.py` files.
- Complete a coverage table linking every required method to its source, implementation, mathematical assumptions, test, and runnable demonstration. Existing HW source outputs are reference evidence, not independently verified results until rerun.

## Implementation and upload sequence

### 1. Establish the repository and source mapping

- [ ] Clone the existing remote into a dedicated checkout and create a working branch such as `publish-course-algorithms`; preserve the existing history. Do not initialize or upload the entire course directory.
- [ ] Copy this `PLANS.md` into the repository root and create `docs/course_coverage.md` from the inventory above.
- [ ] Consolidate duplicate homework functions, retaining attribution to the original assignment and identifying newly implemented lecture methods.

### 2. Build reusable modules

- [ ] Add packaging, shared results, objective functions, stable derivatives, step rules, and projections.
- [ ] Refactor existing GD, projected GD, momentum, Newton, CG, and SVM implementations into the chosen API.
- [ ] Add lecture-only methods and variants: Polyak, fixed-horizon/averaging support, damped Newton, CG v0, supplied conjugate directions, nonlinear FR, and nonconvex projections.
- [ ] Add the numerical tests and small homework-based example scripts; make examples accept data paths where necessary instead of relying on this folder's working directory.

### 3. Build and run the demonstrations

- [ ] Add MNIST loading/downloading, data documentation, and reproducible run profiles.
- [ ] Build `notebooks/mnist_optimization.ipynb` around package imports and the experiment sections above.
- [ ] Execute the notebook and example scripts, inspect plots, and record measured results. Preserve the distinction between faithful homework runs and additional experiments.
- [ ] Write the README with setup (`python -m pip install -e '.[notebooks,dev]'`), one short API example, the algorithm table, notebook instructions, and limitations of each objective/constraint setting.

### 4. Publish to GitHub and verify

- [ ] Run the numerical checks and fresh-kernel notebook validation; finish `docs/course_coverage.md` before marking the implementation complete.
- [ ] Review the staged changes. Include source `.py` files, the demonstration `.ipynb`, documentation, tests, and package configuration. Exclude MNIST CSV/IDX caches, course PDFs, generated homework submissions, environments, and temporary results.
- [ ] Commit the package and documentation, then the examples/notebook and validation in understandable commits. Push `publish-course-algorithms` to `ShenghaoXue/gradient-descent-convex` and open a pull request against `main` with the final algorithm inventory and measured validation results.
- [ ] Verify the remote branch/commit and changed-file list, check that the notebook renders on GitHub, and confirm CI passes. Report the commit and pull-request URLs. A pushed branch is uploaded; report whether it has also been merged into `main` accurately.

The implementation is ready for publication when every in-scope algorithm has a reusable Python implementation, a numerical check, and a runnable demonstration; the MNIST notebook reproduces the homework setup and labels extensions clearly; and a clean installation can run without depending on absolute paths from the original course folder.
