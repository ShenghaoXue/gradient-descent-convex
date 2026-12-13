# Theory coverage

This project implements deterministic optimization algorithms in NumPy and
demonstrates their behavior on explicit objectives. The table connects each
method to its assumptions, implementation, numerical checks, and runnable
examples. See [algorithm details](algorithms.md) for update formulas, stopping
criteria, and result semantics.

The validation column summarizes checks performed for the original release.
The [archived test suite](https://github.com/ShenghaoXue/gradient-descent-convex/tree/29e561f7fbb377d083df6ca4a99f87c4fd09353f/tests)
is preserved in Git history; the [validation report](validation.md) records its
measured results. These numerical checks support the implementation but do not
replace the assumptions required by convergence results.

| Method | Implementation | Assumptions / interpretation | Original release validation | Runnable demonstration |
| --- | --- | --- | --- | --- |
| Fixed Euclidean GD | [`GradientDescent`](../src/gradient_descent.py), `geometry="l2"` | Smooth gradient criterion; for differentiable convex objectives, stationary points are global minima | Diagonal quadratics, analytic two-step updates | [`quadratics.py`](../examples/quadratics.py), [`ellipse_least_squares.py`](../examples/ellipse_least_squares.py), MNIST baseline |
| Armijo backtracking | [`armijo_backtracking`](../src/line_search.py) and solver composition | Requires a strict descent direction; finite reductions and minimum step | Acceptance, reset, invalid direction, exhaustion, solver trial rejection | MNIST comparison; [`rosenbrock.py`](../examples/rosenbrock.py) |
| Exact quadratic line search | [`exact_quadratic_step`](../src/line_search.py) | Positive directional curvature; signed line scalar is permitted | Vanishing directional derivative, signed steps, invalid curvature | `quadratics.py`, all three geometries |
| Polyak step | [`polyak_step`](../src/step_sizes.py) | Requires the **true** optimum value and convexity for the distance argument; no guessed MNIST optimum | Exact formula and stationary cases | `quadratics.py`, known-optimum SPD example |
| Lipschitz fixed-horizon step and averaging | [`fixed_horizon_step`](../src/step_sizes.py), solver `average=True`, `best_x` | Function-Lipschitz bound `L`, initial distance bound `R`; average pre-update iterates | Step formula, averaging range, best iterate | `quadratics.py`, separate globally Lipschitz function `sqrt(1+x²)-1` |
| l1 steepest descent | `GradientDescent(geometry="l1")` | One largest-gradient coordinate; ties choose the first index | Direction scaling, ties, coordinate counts | MNIST comparison/count heatmap; `quadratics.py` |
| linf steepest descent | `GradientDescent(geometry="linf")` | Direction is `−‖g‖₁ sign(g)`; its scale affects fixed-step updates | Exact scaled direction | MNIST comparison; `quadratics.py` |
| Convex projected GD | [`ProjectedGradientDescent`](../src/projected_gradient.py) | Convex set and convex smooth loss for global guarantees; stop on projected mapping | Box solution `(1,1)` with nonzero raw gradient | [`constrained_optimization.py`](../examples/constrained_optimization.py); MNIST ball constraint |
| Box, ball, coordinate-halfspace projections | [`projections.py`](../src/projections.py) | Closed convex sets; Euclidean/Frobenius distance | Feasibility and idempotence | `constrained_optimization.py` |
| Heavy-ball momentum | [`HeavyBall`](../src/momentum.py) | Current-point gradient; tuned quadratic rates do not imply a universal theorem | Analytic two-step update `(0.35,1.2)`, diagonal quadratics, fresh state | MNIST comparison; `quadratics.py` |
| Nesterov lookahead update | [`Nesterov`](../src/momentum.py) | Gradient at extrapolated point; constant configurable momentum | Analytic two-step update `(0.5,1.225)`, diagonal quadratics | MNIST comparison; `quadratics.py` |
| Full, fixed-damped, Armijo Newton | [`Newton`](../src/newton.py) | Linear solve, no hidden curvature modification; singular/non-descent failures explicit | Exact quadratic step, damping, singular and non-descent failures, derivatives | `rosenbrock.py`; regularized MNIST section |
| Supplied conjugate directions | [`conjugate_directions`](../src/conjugate_gradient.py) | SPD matrix and nonzero A-conjugate directions; a complete set spans the solution | Signed steps, direct solve, incomplete directions | `quadratics.py` |
| Linear CG v0 | [`ConjugateGradient`](../src/conjugate_gradient.py), `variant="v0"` | SPD; conjugacy-ratio recurrence; dense matrix or dimensioned matvec | Dense/direct solve, callable, diagonal systems, curvature failures | `quadratics.py`; MNIST ridge least squares |
| Linear CG v1 | `ConjugateGradient(variant="v1")` | SPD; recursive residual, checked against the actual residual at convergence | Same checks as v0, plus residual diagnostic | `quadratics.py`; MNIST ridge least squares |
| Nonlinear Fletcher–Reeves CG | `NonlinearConjugateGradient` | FR beta and documented descent restart; no general theorem claimed for the Armijo safeguard | Exact-search trajectory agrees with linear CG; safeguarded run | `quadratics.py`; regularized MNIST section |
| Hinge SVM / subgradient descent | [`SubgradientDescent`](../src/subgradient.py), [`HingeSVM`](../src/objectives.py) | Nonsmooth convex objective; selected subgradient can jump, loss need not be monotone | Active/inactive/kink subgradients, budget status, nonmonotonic loss | [`svm.py`](../examples/svm.py); MNIST SVM extension |
| Nonconvex sphere projection/PGD | `project_sphere`; PGD with `convex=False` | At the origin choose the first axis; a small mapping only identifies a projected fixed point | Origin convention, norm, shape, nonconvex PGD status | `constrained_optimization.py` |
| Nonconvex sparse projection/PGD | `project_sparse`; PGD with `convex=False` | Retain signed largest magnitudes; stable first-index ties | Cardinality, ties, zero budget | `constrained_optimization.py` |
| Nonconvex low-rank projection/PGD | `project_low_rank`; matrix PGD | Truncated SVD in Frobenius norm; repeated cutoff singular values can be nonunique | Rank, tail error, cutoff, matrix iterates | `constrained_optimization.py` |

The [combined examples notebook](../examples/mnist_optimization.ipynb) first calls
the five example modules’ `run()` and `plot(experiment)` functions, then applies
these package implementations to MNIST. This keeps the notebook and standalone
demonstrations on the same computation paths. Separate fixture checks validated
preprocessing without downloading MNIST. Derivative checks covered logistic extreme-margin stability
and its Hessian as well as the other differentiable objectives.

## Scope exclusions

The package does not implement stochastic gradient descent, Adam, BFGS, Broyden,
or proximal gradient. Strong convexity and the Polyak–Łojasiewicz condition
describe assumptions and convergence results rather than additional update
rules. Nonconvex demonstrations do not claim convex global-optimality guarantees.

## Reproduction conventions

The notebook’s MNIST sections have a `quick` profile and a `full` profile with
longer iteration budgets; the five small demonstrations retain their own fixed
settings. It reports changed objectives separately: regularized logistic
regression, constraints, ridge regression, and hinge SVM. Compare
methods within a matched-objective section. Full-budget reference measurements
are recorded in [benchmark reproduction](benchmark_reproduction.md) and
[benchmark_results.json](benchmark_results.json).

For independent small examples, use:

```sh
python examples/quadratics.py --plot results/quadratics.png
python examples/rosenbrock.py --plot results/rosenbrock.png
python examples/constrained_optimization.py --plot results/constraints.png
python examples/ellipse_least_squares.py --data /path/to/ellipse.csv
python examples/svm.py --data /path/to/svm.csv
```

The last two examples use labeled seeded fixtures if `--data` is omitted.
The ellipse objective is the sum of squared residuals; the shared `LeastSquares`
class uses a mean half loss, so the example explicitly scales it by `2N`.
The 2D SVM example uses a summed hinge penalty, initialization `(-1,1)`, step
`1e-4`, and a 1,000-update budget. Projected GD stops at update 155 when it reaches
the box solution, avoiding duplicate stationary updates after that point.
