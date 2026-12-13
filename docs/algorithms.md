# Algorithms and numerical contracts

All optimizers use handwritten NumPy update loops. Configuration belongs to a lightweight solver object; previous iterates, momentum, directions and diagnostics are created afresh for each call. Smooth solvers expose `minimize(fun, grad, x0)`. Newton additionally accepts `hess=...`, projected GD accepts `project=...`, and subgradient descent takes `subgrad` instead of a smooth gradient. Linear CG exposes `solve(A, b, x0=None, dimension=None)`.

## Results and stopping

`OptimizeResult.x` is the last accepted point, `fun` its objective and `nit` the number of accepted updates. Read `status` and `message` alongside `success`: reaching a hard budget is not convergence, and `stationary` for nonsmooth/nonconvex examples is not a global-minimum certificate. Numerical failures such as nonfinite values, exhausted line searches, singular Hessians, or nonpositive CG curvature have distinct statuses. Invalid configuration raises `ValueError`.

Scalar `IterationRecord` entries include `iteration`, `value`, `grad_norm`, `step_size`, cumulative `elapsed_time`, and relevant `residual_norm` or `projected_grad_norm`. The initial point is index 0; the final point is always recorded. `record_every` controls intermediate sampling. `store_iterates=True` stores arrays aligned with those records; otherwise full trajectories are omitted. `coordinate_counts` tracks l1 coordinate choices without saving weight vectors. Timings include evaluation and bookkeeping overhead. Evaluation counters include rejected line-search trials and stopping diagnostics; CG counts matrix-vector calls separately.

`best_x`/`best_fun` cover accepted iterates including the initial and final points. `average=True` averages the pre-update points `x0,...,x_(T-1)` after `T` actual updates; if no update occurs it returns `x0`. This is the pre-update averaging convention used in the fixed-horizon bound. It is independent of history sampling. Smooth solvers stop on the Euclidean gradient norm, CG on a residual, and projected GD on a projected mapping. With `tol=0`, a numerically zero derivative can still stop before the budget.

## Descent directions and step rules

For `g = grad(x)`, `GradientDescent` updates `x_next = x + alpha*p`:

| Geometry | Direction |
| --- | --- |
| `l2` | `p = -g` |
| `l1` | `p[j] = -g[j]`, all other entries zero, `j = argmax(abs(g))` |
| `linf` | `p = -sum(abs(g))*sign(g)` |

The smallest index resolves l1 ties. The linf direction includes the gradient's l1 norm as a scale factor. Exact line search makes positive rescaling irrelevant to the accepted point, but fixed step sizes do not.

Use a positive scalar `step_size` or a callable `step_size(iteration, x, value, gradient)`. A custom line search has signature `search(fun, x, direction, gradient, value)` and returns a positive step. For example:

```python
solver = GradientDescent(
    line_search=lambda fun, x, p, g, value: exact_quadratic_step(g, p, A)
)
```

`armijo_backtracking` accepts `alpha` if

```text
f(x + alpha*p) <= f(x) + c*alpha*dot(g,p),  with dot(g,p) < 0.
```

It starts at `initial_step` on each call, multiplies rejected trials by `shrink`, and checks at most `max_backtracks+1` trial points above `min_step`. Both `c` and `shrink` lie strictly between zero and one. Nonfinite trial values are rejected. It raises `LineSearchError` if no acceptable step is found. Solvers check stationarity before asking for a line search. `line_search="armijo"` and `line_search_options={...}` compose this rule with GD, Newton or nonlinear CG.

For a quadratic Hessian `A`, `exact_quadratic_step(g,p,A)` returns `-dot(g,p)/dot(p,A@p)` and requires finite positive directional curvature. It allows a signed scalar for the supplied-direction algorithm. Generic descent solvers require a positive returned step.

`polyak_step(value,g,f_star)` returns `(value-f_star)/dot(g,g)`. Supply a true optimum value, not an empirical lower guess. At a stationary optimum it returns zero; a stationary point with a positive gap is invalid. Solvers stop before using the zero step. Unregularized, potentially separable MNIST logistic regression does not supply a known finite minimizer or a known optimum to this rule.

`fixed_horizon_step(R,L,T)` returns `R/(L*sqrt(T))`. Here `L` bounds the function's Lipschitz constant (and gradient/subgradient norms), and `R` bounds the initial distance to an existing optimizer. For convex differentiable globally Lipschitz objectives, the fixed-horizon bound on the average/pre-update-best objective gap is `R*L/sqrt(T)`. This differs from the smoothness constant bounding gradient variation and the `1/L` smooth-GD step. The example uses `sqrt(1+x²)-1`, whose global function-Lipschitz constant is one; an unbounded quadratic would not meet that assumption.

## Momentum

Both classes initialize `previous=x0`. Heavy ball uses

```text
x_next = x - eta*grad(x) + beta*(x-previous).
```

Nesterov first forms `z=x+beta*(x-previous)` and then takes `x_next=z-eta*grad(z)`. Momentum is constant and configurable in `[0,1)`. The implementation does not replace this lookahead formula with another acceleration schedule. The SPD-quadratic examples use explicitly tuned parameters; their ranking and rates are not universal guarantees for every smooth objective.

## Projections

PGD computes `proposal=project(x-eta*grad(x))` and stops on `||x-proposal||/eta`. It projects the initial point as well. A constrained optimizer can have a nonzero raw gradient: in the box-constrained example the solution `(1,1)` has gradient `(-3,-3)` and zero projected mapping. For a convex loss with Lipschitz-continuous gradient over a nonempty closed convex set, suitable step sizes yield convergence to a global optimum when one exists.

| Projection | Set and deterministic choices |
| --- | --- |
| `project_box` | Elementwise closed lower/upper bounds; clipping |
| `project_ball` | Origin-centered Euclidean ball; radial clipping; matrices use Frobenius norm |
| `project_coordinate_halfspace` | One coordinate above/below a bound |
| `project_sphere` | Norm equals radius; at zero choose the first flattened axis |
| `project_sparse` | At most `k` nonzero entries; retain signed largest magnitudes, first flattened index wins ties |
| `project_low_rank` | Rank at most `rank`; truncate SVD in Frobenius metric |

The last three sets are nonconvex for nontrivial parameters. Pass `convex=False` to label their fixed-point stopping reason correctly. A cutoff tie in singular values can make low-rank projection nonunique; the NumPy SVD basis chooses a valid result and is not promised to be identical across all numerical libraries. Generic PGD preserves matrix-shaped iterates. Feasibility and a small mapping do not prove global optimality on these nonconvex sets.

## Newton

Newton solves `H*p=-g` with `numpy.linalg.solve`; it never forms a matrix inverse. The full-step default uses `alpha=1`; a fixed scalar supplies damping, or Armijo chooses a step. Singular Hessians fail explicitly in every mode. A non-descent Newton direction in line-search mode reports `invalid_curvature`. There is no hidden Hessian shift or fallback to GD. For MNIST, positive L2 regularization of every weight is part of the stated objective and supplies positive curvature; it changes the optimization problem. The Rosenbrock example is explicitly nonconvex, and full Newton need not decrease its loss at every update.

## Linear and nonlinear conjugate gradients

For `f(x)=0.5*x.T@A@x-b.T@x`, both linear variants require SPD `A`. Dense inputs are checked for symmetry; callable operators require `dimension=len(b)` and their SPD property remains the caller's responsibility. Nonpositive search curvature fails explicitly. Let `g=Ax-b`, with initial `p=-g`:

| Variant | Step / next direction |
| --- | --- |
| `v0` | `alpha=-dot(g,p)/dot(p,Ap)`; recompute `g_next=A*x_next-b`; `beta=dot(Ap,g_next)/dot(p,Ap)`; `p_next=-g_next+beta*p` |
| `v1` | `alpha=dot(g,g)/dot(p,Ap)`; `g_next=g+alpha*Ap`; `beta=dot(g_next,g_next)/dot(g,g)`; `p_next=-g_next+beta*p` |

The stopping threshold is `max(tol, rtol*||b||)`. Before reporting convergence after an update, the implementation verifies the true residual `Ax-b`; if the recursive residual has drifted, it replaces the residual and restarts the direction. Finite termination in at most `n` steps is an exact-arithmetic theorem; floating-point runs use tolerances and an explicit budget. Linear CG is used for MNIST ridge normal equations, not logistic regression. Ridge strength greater than zero ensures SPD despite redundant or zero pixel columns.

`conjugate_directions` accepts directions as **rows**. It checks A-conjugacy by default and minimizes along each signed line. A complete basis solves the SPD problem in exact arithmetic; an incomplete set can finish with `directions_exhausted` without reaching a stationary point.

Nonlinear Fletcher–Reeves uses `beta=||g_next||²/||g||²`. It restarts to `-g` when `dot(g,p) >= -restart_threshold*||g||*||p||`. Armijo is the default line search. This descent safeguard is an implementation choice; the package does not claim a general nonlinear-CG convergence theorem for this particular rule. On an SPD quadratic with exact line searches, it agrees with linear CG up to numerical error.

## Objectives and nonsmooth optimization

`LogisticRegression` uses mean `logaddexp(0,-y*(X@w))` with labels `-1,+1`, plus optional `l2*||w||²/2`. Its gradient and Hessian use stable sigmoid calculations, including extreme margins. `LeastSquares` uses `||Xw-y||²/(2N)+l2*||w||²/2`. Neither adds an intercept. `classification_error` preserves `sign(Xw)`; a zero score counts as an error against either binary label.

`HingeSVM` defaults to the summed hinge objective `0.5*||w||² + sum(max(0,1-y*(X@w)))`. `penalty` multiplies the hinge term. Choosing `reduction="mean"` divides that term by `N` and therefore changes the objective. The valid selected subgradient is `w-penalty*X[active].T@y[active]`, with the corresponding mean scaling when requested, where `active` means margin strictly below one. At the kink the hinge contribution is zero.

`SubgradientDescent` uses the selected subgradient and a positive fixed or scheduled step. It reports the actual budget/selected-subgradient criterion, plus the best point seen and optional pre-update average. The nonsmooth objective need not decrease on every step. A nonzero selected subgradient does not rule out nonsmooth optimality; do not treat its norm as an ordinary smooth stationarity test.
