# Course coverage and provenance

This package reorganizes the author's completed DSC 123A / MATH 173A homework code and implements the additional algorithms described in the supplied Fall 2026 notes by Lijun Ding. The original notebooks and course PDFs are provenance references; they are not redistributed. Notebook cell numbers below use zero-based JSON indices.

The inventory was reconciled against the available lecture files (01, 03, 05, 06, 07, 09, 10, 12, 13, 15, 17, 19, 21, 23, 25, 26, 27), the compiled `MATH_173A_2026_Note.pdf`, homework PDFs, and all nine local notebooks. **Refactored** means the update already appeared in a completed homework notebook. **New** means the supplied material described the method but no completed notebook implementation was found. Validation/status handling, stable derivatives, general matrix support, and the common API are new throughout.

The validation column records checks performed for the original release. The test
files have since been removed from the current workspace; linked test references
point to the preserved release commit. See the [validation report](validation.md)
for the measured results.

| Method | Source and provenance | Implementation | Assumptions / interpretation | Original release validation | Runnable demonstration |
| --- | --- | --- | --- | --- | --- |
| Fixed Euclidean GD | Refactored: `hw2.ipynb` cell 3, `HW3_Coding.ipynb` cell 2, HW4 Q4; lectures 7, 9–13 | [`GradientDescent`](../src/gradient_descent.py), `geometry="l2"` | Smooth gradient criterion; convex objective needed for global-minimum interpretation | [`test_solvers.py`](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests/test_solvers.py): course diagonal quadratics, HW6 two-step answer | [`quadratics.py`](../examples/quadratics.py), [`ellipse_least_squares.py`](../examples/ellipse_least_squares.py), MNIST baseline |
| Armijo backtracking | Refactored: HW3 cell 3, HW5 cells 5/16; lecture 13 pp. 1–2 | [`armijo_backtracking`](../src/line_search.py) and solver composition | Requires a strict descent direction; finite reductions and minimum step | [`test_line_search.py`](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests/test_line_search.py): acceptance, reset, invalid direction, exhaustion; solver trial rejection | MNIST comparison; [`rosenbrock.py`](../examples/rosenbrock.py) |
| Exact quadratic line search | Refactored: `HW4/HW4_Optional_Q7.ipynb` cell 3; lecture 25 pp. 1–2 | [`exact_quadratic_step`](../src/line_search.py) | Positive directional curvature; signed line scalar is permitted | `test_line_search.py`: derivative vanishes along the line, signed steps, invalid curvature | `quadratics.py`, all three geometries |
| Polyak step | New: HW3 Q2 | [`polyak_step`](../src/step_sizes.py) | Requires the **true** optimum value; convex-distance argument; no guessed MNIST optimum | `test_line_search.py`: exact formula and stationary cases | `quadratics.py`, known-optimum SPD example |
| Lipschitz fixed-horizon step and averaging | New: lecture 10 pp. 3–4, lecture 12 p. 1, HW3 Q3/Q6 | [`fixed_horizon_step`](../src/step_sizes.py), solver `average=True`, `best_x` | Function-Lipschitz bound `L`, initial distance bound `R`; average pre-update iterates | `test_line_search.py`: step formula; `test_solvers.py`: averaging range and best iterate | `quadratics.py`, separate globally Lipschitz function `sqrt(1+x²)-1` |
| l1 steepest descent | Refactored: HW5 cell 21; lecture 15 p. 3 | `GradientDescent(geometry="l1")` | One largest-gradient coordinate; ties choose first index | `test_solvers.py`: direction scaling, tie and counts | MNIST comparison/count heatmap; `quadratics.py` |
| linf steepest descent | Refactored: HW5 cell 19; lecture 15 p. 3 | `GradientDescent(geometry="linf")` | Direction is `-||g||₁ sign(g)` with the course scaling | `test_solvers.py`: exact scaled direction | MNIST comparison; `quadratics.py` |
| Convex projected GD | Refactored: `HW4/HW4_Q3.ipynb` cell 1; lecture 17 | [`ProjectedGradientDescent`](../src/projected_gradient.py) | Convex set and convex smooth loss for global guarantees; stop on projected mapping | `test_solvers.py`: HW4 solution `(1,1)` with nonzero raw gradient | [`constrained_optimization.py`](../examples/constrained_optimization.py); MNIST ball constraint |
| Box, ball, coordinate-halfspace projections | Box refactored; ball/halfspace new from lecture 17 pp. 1–3 | [`projections.py`](../src/projections.py) | Closed convex sets; Euclidean/Frobenius distance | [`test_projections.py`](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests/test_projections.py): feasibility and idempotence | `constrained_optimization.py` |
| Heavy-ball momentum | Refactored: HW6 cells 4/9; lecture 23, lecture 26 p. 4 | [`HeavyBall`](../src/momentum.py) | Current-point gradient; tuned quadratic rates do not imply a universal theorem | `test_solvers.py`: HW6 two-step `(0.35,1.2)`, diagonal quadratics, fresh state | MNIST comparison; `quadratics.py` |
| Nesterov lookahead update | Refactored: HW6 cells 5/9; lecture 23, lecture 26 p. 4 | [`Nesterov`](../src/momentum.py) | Gradient at extrapolated point; constant configurable momentum | `test_solvers.py`: HW6 two-step `(0.5,1.225)` and quadratics | MNIST comparison; `quadratics.py` |
| Full, fixed-damped, Armijo Newton | Full-step refactored from HW5 cell 2; damping new from lecture 21 pp. 1/5 | [`Newton`](../src/newton.py) | Linear solve, no hidden curvature modification; singular/non-descent failures explicit | `test_solvers.py`: exact quadratic step, damping, singular and non-descent failure; derivative tests | `rosenbrock.py`; regularized MNIST section |
| Supplied conjugate directions | New: lecture 25 pp. 1–2 | [`conjugate_directions`](../src/conjugate_gradient.py) | SPD matrix and nonzero A-conjugate directions; a complete set spans the solution | `test_solvers.py`: signed steps, direct solve, incomplete directions | `quadratics.py` |
| Linear CG v0 | New: lecture 25 p. 3; HW7 Q1 | `ConjugateGradient(variant="v0")` | SPD; conjugacy-ratio recurrence; dense matrix or dimensioned matvec | `test_solvers.py`: dense/direct solve, callable, HW6/7 diagonals and curvature failures | `quadratics.py`; MNIST ridge least squares |
| Linear CG v1 | Refactored/generalized: HW7 cell 2; lecture 25 p. 3 | `ConjugateGradient(variant="v1")` | SPD; recursive residual, verified against actual residual at convergence | Same checks as v0, plus residual diagnostic | `quadratics.py`; MNIST ridge least squares |
| Nonlinear Fletcher–Reeves CG | New: lecture 26 p. 5 | `NonlinearConjugateGradient` | FR beta and documented descent restart; no general theorem claimed for Armijo safeguard | `test_solvers.py`: exact-search trajectory agrees with linear CG; safeguarded run | `quadratics.py`; regularized MNIST section |
| Hinge SVM / subgradient descent | Refactored: HW7 cells 10/12, HW7 Q5 | [`SubgradientDescent`](../src/subgradient.py), [`HingeSVM`](../src/objectives.py) | Nonsmooth convex objective; selected subgradient can jump, loss need not be monotone | [`test_derivatives.py`](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests/test_derivatives.py): hinge active/inactive/kink; `test_solvers.py`: honest budget and nonmonotonic loss | [`svm.py`](../examples/svm.py); labeled MNIST SVM extension |
| Nonconvex sphere projection/PGD | New: HW4 Q2 | `project_sphere`; PGD with `convex=False` | At origin choose first axis; small mapping only identifies projected fixed point | `test_projections.py`: origin, norm, shape; nonconvex PGD status check | `constrained_optimization.py` |
| Nonconvex sparse projection/PGD | New: lecture 27 pp. 5–6 | `project_sparse`; PGD with `convex=False` | Retain signed largest magnitudes; stable first-index ties | `test_projections.py`: cardinality, ties, zero budget | `constrained_optimization.py` |
| Nonconvex low-rank projection/PGD | New: lecture 27 pp. 7–8 | `project_low_rank`; matrix PGD | Truncated SVD in Frobenius norm; repeated cutoff singular values can be nonunique | `test_projections.py`: rank, tail error and cutoff; `test_solvers.py`: matrix iterates | `constrained_optimization.py` |

The [MNIST notebook](../notebooks/mnist_optimization.ipynb) imports the package. Data handling was validated with separate fixture checks in [`test_mnist_preprocessing.py`](https://github.com/ShenghaoXue/gradient-descent-convex/blob/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests/test_mnist_preprocessing.py); those checks did not download MNIST. Objective derivatives, including logistic extreme-margin stability and its Hessian, were checked in `test_derivatives.py` during that release.

## Scope exclusions

SGD is explicitly left to MATH 173B in lecture 19 p. 3. BFGS and Broyden are mentioned but not developed in lecture 21 p. 5. No course algorithm for Adam or proximal gradient was found. Strong convexity and the Polyak–Łojasiewicz condition describe assumptions and convergence results, not additional update rules. The package does not claim to implement those deferred methods.

## Reproduction conventions

The completed MNIST source is `HW4/HW4_Q4.ipynb`; the top-level `HW4_Q4.ipynb` is a starter. Original saved outputs are reference evidence until rerun. The notebook separates a quick profile from the original homework budgets and separates changed objectives (regularization, constraints, ridge regression, hinge SVM). For independent small examples, use:

```sh
python examples/quadratics.py --plot results/quadratics.png
python examples/rosenbrock.py --plot results/rosenbrock.png
python examples/constrained_optimization.py --plot results/constraints.png
python examples/ellipse_least_squares.py --data /path/to/HW2_ellipse.csv
python examples/svm.py --data /path/to/HW7SVM.csv
```

The last two scripts run seeded generated fixtures if `--data` is omitted. They label that choice and never present generated samples as the original homework data. The HW2 objective is the sum of squared residuals, preserving its step size and gradient tolerance; the shared `LeastSquares` class uses a mean half loss, so the example explicitly scales it by `2N`. The HW7 example preserves the summed hinge penalty, initialization `(-1,1)`, step `1e-4`, and 1,000-update budget. PGD stops at update 155 when it reaches the box solution, rather than storing 20 duplicate stationary updates from the original 175-update run.
