# Optimization theory

This guide connects the implemented optimization methods to their mathematical
assumptions, convergence rates, and limits. A numerical run illustrates a theorem;
it does not establish its assumptions. Unless stated otherwise, norms are
Euclidean for vectors, spectral for linear operators, and Frobenius for matrix
iterates. Write $`g_k=\nabla f(x_k)`$, $`H_k=\nabla^2 f(x_k)`$, and
$`f^\star=f(x^\star)`$ when a minimizer $`x^\star`$ exists. Unconstrained global
rates assume the stated properties on $`\mathbb R^n`$; local results and
constraints are identified explicitly.

| Theory | Implementation | Demonstration |
| --- | --- | --- |
| Gradient descent, norm geometry, step selection | [GD](../src/gradient_descent.py), [line search](../src/line_search.py), [step sizes](../src/step_sizes.py) | [Quadratics](../examples/quadratics.py), MNIST logistic regression |
| Subgradients and averaging | [Subgradient descent](../src/subgradient.py) | [SVM](../examples/svm.py), MNIST hinge loss |
| Convex and nonconvex constraints | [Projected GD](../src/projected_gradient.py), [projections](../src/projections.py) | [Constraints](../examples/constrained_optimization.py), MNIST ball constraint |
| Newton and momentum | [Newton](../src/newton.py), [momentum](../src/momentum.py) | [Rosenbrock](../examples/rosenbrock.py), quadratics, MNIST |
| Conjugate directions and gradients | [CG](../src/conjugate_gradient.py) | Quadratics, MNIST ridge regression |
| Least squares, logistic regression, hinge loss | [Objectives](../src/objectives.py) | [Ellipse fitting](../examples/ellipse_least_squares.py), SVM, MNIST |

The [combined notebook](../examples/mnist_optimization.ipynb) calls the five
example modules before applying the solvers to MNIST. See
[reproducibility](reproducibility.md) for dependencies, data, budgets, stopping
criteria, and recorded numerical evidence.

## Convexity, optimality, and smoothness

Write $`R=\|x_0-x^\star\|`$, and use distinct constants $`L`$ for smoothness, $`G`$ for bounded subgradients, and $`\mu`$ for strong convexity or the PL inequality. Feasible points satisfy the specified constraint set $`C`$; convex combinations of feasible points remain feasible when $`C`$ is convex, and intersections of convex sets are convex.

For a scalar function, the gradient collects first partial derivatives and the Hessian collects second partial derivatives. For $`C^2`$ maps $`F:\mathbb R^n\to\mathbb R^m`$ and $`h:\mathbb R^m\to\mathbb R`$, with Jacobian $`(J_F)_{ij}=\partial F_i/\partial x_j`$, the chain rules are

```math
\begin{aligned}
\nabla(h\circ F)&=J_F^\top\nabla h(F),\\
\nabla^2(h\circ F)&=J_F^\top\nabla^2h(F)J_F
+\sum_{i=1}^m\frac{\partial h}{\partial u_i}(F)\nabla^2F_i.
\end{aligned}
```

Second-order Taylor expansion gives the local quadratic model

```math
f(x+s)=f(x)+\nabla f(x)^\top s+
\frac12s^\top\nabla^2f(x)s+o(\|s\|^2).
```

This model explains why curvature determines both the character of stationary points and the scaling of optimization steps.

A function on a convex domain is convex when

```math
f((1-t)x+ty)\le (1-t)f(x)+tf(y),\qquad 0\le t\le1.
```

For differentiable $`f`$, this is equivalent to the supporting-hyperplane inequality

```math
f(y)\ge f(x)+\nabla f(x)^\top(y-x).
```

For twice continuously differentiable $`f`$ on an open convex domain, convexity is equivalent to $`\nabla^2f(x)\succeq0`$ everywhere. Strong convexity replaces the first-order bound by

```math
f(y)\ge f(x)+\nabla f(x)^\top(y-x)+\frac{\mu}{2}\|y-x\|^2,
\qquad \mu\gt 0,
```

or, equivalently in the $`C^2`$ case, $`\nabla^2f(x)\succeq\mu I`$. Strict convexity makes the convex-combination inequality strict for distinct points and $`0\lt t\lt 1`$; it gives at most one minimizer, but does not by itself ensure existence. Strong convexity implies strict convexity. Every local minimizer of a convex objective on a convex feasible set is global.

Continuity on a nonempty compact feasible set guarantees an attained minimum.
A differentiable strongly convex function on all of $`\mathbb R^n`$ also attains
its unique minimum: its quadratic lower bound makes it coercive.

An unconstrained differentiable local minimizer satisfies $`\nabla f(x^\star)=0`$. For $`C^2`$ functions its Hessian must also be positive semidefinite. These conditions alone are not sufficient: $`f(x_1,x_2)=x_1^3+2x_2^2`$ satisfies both at the origin without having a local minimum there. A stationary point with positive definite Hessian is a strict local minimum; for convex $`f`$, every stationary point is a global minimum.

An $`L`$-smooth function satisfies $`\|\nabla f(x)-\nabla f(y)\|\le L\|x-y\|`$. Integrating the gradient along the segment from $`x`$ to $`y`$ gives the descent lemma:

```math
f(y)\le f(x)+\nabla f(x)^\top(y-x)+\frac L2\|y-x\|^2.
```

For $`C^2`$ functions on an open convex domain, $`L`$-smoothness is equivalent to $`\|\nabla^2f(x)\|_2\le L`$ throughout the domain. Convexity additionally gives $`0\preceq\nabla^2f(x)\preceq LI`$. A $`G`$-Lipschitz objective instead satisfies $`|f(x)-f(y)|\le G\|x-y\|`$. On the full space, this bounds gradient norms for differentiable functions and all subgradient norms for convex functions.

## Gradient descent and its convergence guarantees

The Euclidean update implemented by `GradientDescent(geometry="l2")` is

```math
x_{k+1}=x_k-\eta g_k.
```

Equivalently, it minimizes the quadratic surrogate $`f(x_k)+g_k^\top s+\|s\|^2/(2\eta)`$ over $`s`$. Its isotropic curvature $`I/\eta`$ approximates the Hessian; the descent lemma makes this surrogate an upper bound when $`\eta\le1/L`$.

Substitution into the descent lemma yields

```math
f(x_{k+1})\le f(x_k)-\eta\left(1-\frac{L\eta}{2}\right)\|g_k\|^2.
```

Thus $`0\lt \eta\lt 2/L`$ gives strict descent when $`g_k\ne0`$. The following bounds use the simpler range $`0\lt \eta\le1/L`$.

**Convex objectives.** If $`f`$ is convex, $`L`$-smooth, and has a minimizer, then for $`k\ge1`$,

```math
f(x_k)-f^\star\le\frac{R^2}{2\eta k}.
```

The proof combines convexity, smoothness, and the squared-distance identity to obtain

```math
f(x_{j+1})-f^\star\le
\frac{\|x_j-x^\star\|^2-\|x_{j+1}-x^\star\|^2}{2\eta}.
```

Summing telescopes the distances; monotonicity bounds the last objective gap by the average of the preceding gaps. At $`\eta=1/L`$, the rate is $`LR^2/(2k)`$.

**Nonconvex objectives.** Convexity is unnecessary for a stationarity bound. If $`f`$ is $`L`$-smooth and bounded below by a finite $`f_{\inf}`$, summing sufficient decrease gives

```math
\min_{0\le j\lt k}\|\nabla f(x_j)\|^2
\le\frac{2(f(x_0)-f_{\inf})}{\eta k}.
```

Reaching a gradient norm at most $`\varepsilon`$ therefore takes $`O(\varepsilon^{-2})`$ iterations under these assumptions. A small gradient can occur near a minimum, maximum, or saddle; this bound does not establish a global minimum or convergence of the iterates themselves.

**Strong convexity and the Polyak–Łojasiewicz inequality.** Strong convexity implies the PL condition

```math
\frac12\|\nabla f(x)\|^2\ge\mu(f(x)-f^\star).
```

Combining this condition directly with sufficient decrease gives

```math
f(x_k)-f^\star\le(1-\mu\eta)^k(f(x_0)-f^\star),
\qquad 0\lt \eta\le1/L.
```

At $`\eta=1/L`$, the factor is $`1-\mu/L`$; the condition number $`\kappa=L/\mu`$ measures the resulting difficulty. PL is weaker than strong convexity: it allows nonunique minimizers and even some nonconvex objectives, while ensuring that every stationary point is globally optimal.

Rank-deficient least squares provides a convex PL example without strong convexity; its constant is derived below. A nonconvex example is $`f(x)=x^2+2\sin^2x`$: it satisfies PL with $`\mu=1/24`$, yet $`f''(\pi/2)=-2`$. To see the PL bound, use $`f(x)\le3x^2`$ and $`|f'(x)|\ge|x|/2`$: for $`|x|\le\pi/2`$ the sine term has the same sign as $`x`$, while outside that interval $`2|x|-2\ge|x|/2`$. Existence of a minimizer and valid constants must be checked for the actual objective; they do not follow from a solver's stopping status.

For an SPD quadratic with eigenvalues in $`[\mu,L]`$, GD has the exact error recurrence

```math
e_{k+1}=(I-\eta A)e_k,\qquad
\|e_k\|\le\left(\max_i|1-\eta\lambda_i(A)|\right)^k\|e_0\|.
```

The best constant step for the worst-case spectrum in $`[\mu,L]`$ is $`\eta=2/(L+\mu)`$,
giving $`(\kappa-1)/(\kappa+1)`$. This quadratic calculation explains the
slowing effect of poor conditioning and provides a baseline for momentum and CG.

## Descent geometry and step selection

For any norm $`\|\cdot\|`$, its dual is $`\|g\|_*=\max_{\|u\|\le1}g^\top u`$. A steepest unit direction minimizes $`g^\top u`$ over the unit ball, attaining $`-\|g\|_*`$. The implementation scales this direction by $`\|g\|_*`$:

```math
g^\top p=-\|g\|_*^2,\qquad \|p\|=\|g\|_*.
```

| Geometry | Dual norm | Implemented direction $`p`$ |
| --- | --- | --- |
| `l2` | $`\ell_2`$ | $`-g`$ |
| `l1` | $`\ell_\infty`$ | $`-g_j e_j`$, where $`j\in\arg\max_i\lvert g_i\rvert`$ |
| `linf` | $`\ell_1`$ | $`-\lVert g\rVert_1\mathop{\mathrm{sign}}(g)`$ |

The `l1` choice updates one coordinate, with ties resolved by the first flattened index. The `linf` choice updates every nonzero-gradient coordinate with equal magnitude. These directions are not all normalized to unit length.

If the descent lemma holds in the chosen norm with constant $`L_{\|\cdot\|}`$, then $`x^+=x+\eta p`$ satisfies

```math
f(x^+)\le f(x)-\eta\left(1-\frac{L_{\|\cdot\|}\eta}{2}\right)\|g\|_*^2.
```

A Euclidean smoothness constant $`L_2`$ gives safe constants $`L_{\ell_1}=L_2`$ and $`L_{\ell_\infty}=nL_2`$ in dimension $`n`$. Consequently, a Euclidean step bound cannot be reused unchanged for every geometry. The solver nevertheless measures its stopping gradient in the Euclidean norm.

### Armijo backtracking

Given a strict descent direction $`g^\top p\lt 0`$, Armijo accepts a trial step when

```math
f(x+\alpha p)\le f(x)+c\alpha g^\top p,
\qquad 0\lt c\lt 1.
```

Differentiability and strict descent ensure acceptance for sufficiently small $`\alpha\gt 0`$. Backtracking starts each search at $`\alpha_0\gt 0`$ and repeatedly multiplies by $`\rho\in(0,1)`$. For $`p=-g`$ and $`L`$-smooth $`f`$, every step at most $`2(1-c)/L`$ is acceptable, so the ideal search returns

```math
\alpha_k\ge\underline\alpha
=\min\left\{\alpha_0,\frac{2\rho(1-c)}L\right\}.
```

For lower-bounded $`f`$, this gives $`\min_{j\lt k}\|g_j\|^2\le(f(x_0)-f_{\inf})/(c\underline\alpha k)`$. If $`f`$ is also convex and $`c=1/2`$, the distance-telescoping argument gives

```math
f(x_k)-f^\star\le\frac{R^2}{2\underline\alpha k},
\qquad \underline\alpha=\min\{\alpha_0,\rho/L\}.
```

`armijo_backtracking` defaults to `c=1e-4`, so this particular convex constant is not its default guarantee. It rejects nonfinite trial objectives and has finite `max_backtracks` and `min_step` limits; reaching those limits raises `LineSearchError`. A zero or non-descent direction is rejected before searching.

### Exact search for a quadratic

For $`q(x)=\tfrac12x^\top Ax-b^\top x+d`$ with symmetric $`A`$, expanding along $`p`$ gives

```math
q(x+\alpha p)=q(x)+\alpha g^\top p+\frac{\alpha^2}{2}p^\top Ap,
\qquad
\alpha^\star=-\frac{g^\top p}{p^\top Ap}.
```

Positive directional curvature $`p^\top Ap\gt 0`$ is required for a unique line minimizer. `exact_quadratic_step` accepts a dense Hessian or a Hessian-vector callable and may return a negative scalar if the supplied direction is not descending. Exact line search reaches the same point after positive rescaling of $`p`$; a fixed numerical step does not have that invariance.

## Subgradient methods, averaging, and Polyak steps

A subgradient $`g\in\partial f(x)`$ of a convex function satisfies $`f(y)\ge f(x)+g^\top(y-x)`$ for all $`y`$. `SubgradientDescent` uses $`x_{k+1}=x_k-\eta_k g_k`$. Its objective values need not decrease at each iteration.

Suppose a minimizer exists, $`\|x_0-x^\star\|\le R`$, and the chosen subgradients satisfy $`\|g_k\|\le G`$ along the iterates. Expanding the squared distance gives

```math
\|x_{k+1}-x^\star\|^2
\le\|x_k-x^\star\|^2-2\eta_k(f(x_k)-f^\star)+\eta_k^2G^2.
```

For a constant step $`\eta`$ and $`T`$ updates, telescoping and convexity yield

```math
f(\bar x_T)-f^\star
\le\frac{R^2}{2\eta T}+\frac{\eta G^2}{2},
\qquad \bar x_T=\frac1T\sum_{k=0}^{T-1}x_k.
```

The best objective among those same pre-update iterates obeys the same bound. Setting $`\eta=R/(G\sqrt T)`$ gives $`RG/\sqrt T`$. This is an average/best-iterate guarantee, not a general last-iterate guarantee.

The API `fixed_horizon_step(R, L, T)` calls this subgradient bound `L`; its meaning here is $`G`$, not the smoothness constant. It requires $`R,G\gt 0`$ and an integer $`T\ge1`$. With `average=True`, the result's `average_x` averages exactly $`x_0,\ldots,x_{T-1}`$ after $`T`$ accepted updates, independently of history subsampling.

For arbitrary positive steps, the corresponding best-iterate bound is

```math
\min_{0\le k\lt T}(f(x_k)-f^\star)
\le\frac{R^2+G^2\sum_{k=0}^{T-1}\eta_k^2}
{2\sum_{k=0}^{T-1}\eta_k}.
```

It also bounds the objective gap of the step-weighted average $`\sum_k\eta_kx_k/\sum_k\eta_k`$. The solver's uniform `average_x` is not this weighted average when steps vary. For the regularized hinge objective, the quadratic term makes subgradients globally unbounded; a valid bound along the iterates or on a bounded domain is needed before applying these results.

When the **true** optimal value is known, the Polyak step is

```math
\eta_k=\frac{f(x_k)-f^\star}{\|g_k\|^2}.
```

For convex $`f`$ away from optimality, its defining subgradient inequality implies

```math
\|x_{k+1}-x^\star\|^2
\le\|x_k-x^\star\|^2-
\frac{(f(x_k)-f^\star)^2}{\|g_k\|^2}.
```

Thus $`\min_{k\lt T}(f(x_k)-f^\star)\le GR/\sqrt T`$ when the same subgradient bound holds. Distance decreases, but the objective need not decrease monotonically. `polyak_step` checks finite inputs and a nonnegative gap, but cannot verify that the supplied value is the true optimum. A zero gradient with a positive gap is invalid. At optimality the step is zero, so callers must stop before passing it to a solver interface requiring a positive step. A zero selected subgradient proves convex optimality, but a nonzero selection does not exclude $`0\in\partial f(x)`$. The `stationary` status concerns the chosen subgradient; it is not a prescribed objective-gap tolerance.

## Projection methods and constrained optimality

For a nonempty closed convex set $`C`$, the Euclidean projection $`P_C(z)=\arg\min_{y\in C}\|y-z\|^2`$ is unique. It is characterized by

```math
\begin{aligned}
\langle z-P_C(z),y-P_C(z)\rangle&\le0\quad(y\in C),\\
\|P_C(z)-y\|^2+\|z-P_C(z)\|^2&\le\|z-y\|^2.
\end{aligned}
```

Projection is firmly nonexpansive: $`\|P_C(u)-P_C(v)\|^2\le\langle P_C(u)-P_C(v),u-v\rangle`$, which also implies nonexpansiveness. Projected gradient descent uses

```math
\begin{aligned}
x_{k+1}&=P_C(x_k-\eta\nabla f(x_k)),\\
G_\eta(x)&=\frac{x-P_C(x-\eta\nabla f(x))}{\eta}.
\end{aligned}
```

For feasible $`x`$ and $`\eta\gt 0`$, $`G_\eta(x)=0`$ is equivalent to $`\nabla f(x)^\top(y-x)\ge0`$ for every $`y\in C`$. For convex differentiable $`f`$, this variational inequality characterizes global constrained optimality. The ordinary gradient can remain nonzero at a boundary solution.

If $`f`$ is convex and $`L`$-smooth, a constrained minimizer exists, $`x_0\in C`$, and $`0\lt \eta\le1/L`$, then

```math
f(x_k)-f^\star\le\frac{\|x_0-x^\star\|^2}{2\eta k}.
```

The proof uses the projection inequality to recover the same distance-telescoping bound as unconstrained GD. `ProjectedGradientDescent` projects the supplied starting point first and stops using $`\|G_\eta(x)\|`$, not the raw gradient norm. Here $`x_0`$ and the distance bound refer to that projected starting point.

The available projections are explicit: a box clips each coordinate; a coordinate halfspace clips the selected coordinate; a ball of radius $`r`$ maps $`z`$ to $`z\min\{1,r/\|z\|\}`$, with zero mapped to zero. These sets are convex.

Three further projection experiments use generally nonconvex constraints. A sphere maps nonzero $`z`$ to $`rz/\|z\|`$; at zero the implementation selects the first flattened axis. A sparsity constraint $`\|z\|_0\le s`$ retains the $`s`$ largest magnitudes, with stable index-based tie breaking. For $`Z=U\Sigma V^\top`$, the rank constraint $`\mathop{\mathrm{rank}}(Z)\le r`$ uses the truncated SVD $`U_r\Sigma_rV_r^\top`$, a best approximation in Frobenius norm with squared error $`\sum_{i\gt r}\sigma_i(Z)^2`$. Ties can make these projections nonunique.

These nonconvex projections do not inherit the convex variational inequality, nonexpansiveness, or global-optimality rate. Set `convex=False` for such experiments: the solver reports a small selected projection residual as `stationary`, meaning a projected fixed-point condition, without certifying a global minimum.

There is still a useful descent result. For a feasible $`x`$, an exact Euclidean
projection $`x^+\in P_C(x-\eta\nabla f(x))`$ competes with $`x`$ itself, giving
$`\nabla f(x)^\top(x^+-x)\le-\|x^+-x\|^2/(2\eta)`$. If $`f`$ is $`L`$-smooth,

```math
f(x^+)\le f(x)-\left(\frac1{2\eta}-\frac L2\right)\|x^+-x\|^2.
```

For $`0\lt \eta\lt 1/L`$ and lower-bounded $`f`$, squared step lengths are summable.
This weaker result does not prove convergence of the entire iterate sequence
or convergence to a local or global minimum.

## Newton's method and local quadratic convergence

Write $`g(x)=\nabla f(x)`$ and $`H(x)=\nabla^2 f(x)`$. Newton's direction solves the
stationarity equation of the local quadratic model:

```math
\begin{aligned}
q_k(p)&=f(x_k)+g(x_k)^Tp+\frac12p^TH(x_k)p,\\
H(x_k)p_k&=-g(x_k),\\
x_{k+1}&=x_k+\alpha_kp_k.
\end{aligned}
```

When $`H(x_k)\succ0`$, this direction minimizes the model and satisfies
$`g(x_k)^Tp_k=-g(x_k)^TH(x_k)^{-1}g(x_k)\lt 0`$ away from stationarity.
An invertible indefinite Hessian still defines a Newton direction, but the model
need not have a minimum. [`Newton`](../src/newton.py) solves the linear system
without forming an inverse; a dense factorization generally costs $`O(n^3)`$.
For an SPD quadratic, one full Newton step solves $`Ax=b`$ exactly in exact arithmetic.

### A quantitative local theorem

Suppose $`\nabla f(x^\star)=0`$. Let $`h,M\gt 0`$ and $`r=2h/(3M)`$. Assume $`f`$ is twice
continuously differentiable on an open neighborhood of the closed ball
$`\overline B(x^\star,r)`$, and, for all $`x,y`$ in that ball,

```math
\|H(x^\star)^{-1}\|_{\mathrm{op}}\le\frac1h,
\qquad
\|H(x)-H(y)\|_{\mathrm{op}}\le M\|x-y\|_2.
```

If $`\|x_0-x^\star\|_2\lt r`$, **full Newton steps** ($`\alpha_k=1`$) remain in the ball,
are well-defined, converge to $`x^\star`$, and satisfy

```math
\boxed{\|x_{k+1}-x^\star\|_2
\le\frac{3M}{2h}\|x_k-x^\star\|_2^2.}
```

Here $`M`$ controls Hessian variation, not gradient smoothness. The number $`h`$
bounds the smallest absolute Hessian eigenvalue at $`x^\star`$ away from zero;
it is not necessarily a strong-convexity constant.

**Proof.** The perturbation bound gives
$`\sigma_{\min}(H(x))\ge h-Mr=h/3`$, hence $`\|H(x)^{-1}\|_{\mathrm{op}}\le3/h`$.
For $`e=x-x^\star`$, the fundamental theorem of calculus gives

```math
\begin{aligned}
g(x)&=\int_0^1H(x^\star+te)e\,dt,\\
x-H(x)^{-1}g(x)-x^\star
&=H(x)^{-1}\int_0^1\bigl[H(x)-H(x^\star+te)\bigr]e\,dt.
\end{aligned}
```

Taking norms gives $`(3/h)\int_0^1M(1-t)\|e\|_2^2dt=3M\|e\|_2^2/(2h)`$.
Since this equals $`\|e\|_2^2/r\lt \|e\|_2`$, induction keeps the iterates inside the
ball; the normalized errors satisfy $`\|e_k\|_2/r\le(\|e_0\|_2/r)^{2^k}\to0`$.

The theorem concerns **any nondegenerate stationary point**. Positive definiteness
of $`H(x^\star)`$ additionally makes it a strict local minimum; a negative definite
or indefinite Hessian gives a maximum or saddle. For example, full Newton reaches
the maximum of $`f(x)=-x^2/2`$ in one step. Replacing $`f`$ by $`-f`$ leaves its Newton
iteration unchanged. Local quadratic convergence alone is no global-optimality guarantee.

### Damping and failure examples

Fixed damping $`0\lt \alpha\lt 1`$ generally gives
$`e_{k+1}=(1-\alpha)e_k+O(\|e_k\|_2^2)`$, so the local rate is linear.
Near a strict local minimum with positive definite Hessian and locally Lipschitz
Hessian, Armijo backtracking eventually accepts unit steps when it starts each
search at 1 and uses $`0\lt c\lt 1/2`$. It then recovers quadratic convergence.
Taylor expansion explains this: $`f(x+p)=f(x)+\tfrac12g(x)^Tp+O(\|p\|_2^3)`$,
where $`g(x)^Tp`$ is negative and comparable to $`-\|p\|_2^2`$.
See [Boyd and Vandenberghe, §9.5.3](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).

The implementation's Armijo defaults (`initial_step=1`, `c=1e-4`) meet these
parameter conditions; arbitrary user settings need not. Local acceptance does
not establish arrival in this neighborhood from every starting point. Full
Newton may increase the objective; Armijo mode rejects non-descent directions.
Singular solves fail explicitly, with no hidden Hessian shift or fallback.
The regularization in the MNIST Newton example belongs to its stated objective.

Three examples show why the assumptions matter:

- **Cycling:** for $`f(x)=x^4/4-x^2+2x+1`$, full Newton sends $`0\mapsto1\mapsto0`$.
- **Domain escape:** for $`f(x)=x-\log x`$ on $`x\gt 0`$, the update is $`2x-x^2`$;
  $`x_0=3`$ gives $`x_1=-3`$, outside the domain despite strict convexity.
- **Singular limiting Hessian:** for $`f(x)=x^4`$ and $`x_0\ne0`$, the update is
  $`x_{k+1}=2x_k/3`$. Convergence is linear because $`f''(0)=0`$.

## Momentum and acceleration

[`HeavyBall` and `Nesterov`](../src/momentum.py) initialize $`x_{-1}=x_0`$ and use
constant configurable momentum $`\beta`$. Their gradient evaluation points differ:

```math
\begin{aligned}
\text{Heavy ball:}\quad x_{k+1}
&=x_k-\alpha\nabla f(x_k)+\beta(x_k-x_{k-1}),\\
\text{Nesterov:}\quad y_k
&=x_k+\beta(x_k-x_{k-1}),\\
x_{k+1}&=y_k-\alpha\nabla f(y_k).
\end{aligned}
```

For the positive definite quadratic $`f(x)=\tfrac12x^TAx-b^Tx`$, suppose
$`mI\preceq A\preceq LI`$, $`0\lt m\lt L`$, and write $`\kappa=L/m`$. The tuned heavy-ball
parameters and spectral factor are

```math
\alpha=\frac4{(\sqrt L+\sqrt m)^2},\qquad
q=\frac{\sqrt\kappa-1}{\sqrt\kappa+1},\qquad\beta=q^2.
```

In an eigendirection with eigenvalue $`\lambda`$, the error recurrence has
characteristic polynomial $`z^2-(1+\beta-\alpha\lambda)z+\beta`$. Its roots have
modulus $`q`$ for the parameters above. Repeated roots at the spectral endpoints
can introduce a polynomial prefactor: $`\|x_k-x^\star\|_2=O((k+1)q^k)`$, and the
objective gap is $`O((k+1)^2q^{2k})`$. Thus $`q`$ is a spectral/asymptotic factor,
not a universal finite-step contraction with constant one. The tuning originates
with [Polyak's two-step method](https://www.sciencedirect.com/science/article/pii/0041555364901375).
These quadratic guarantees do not automatically extend to general smooth strongly
convex objectives or arbitrary step and momentum choices.

For a general $`m`$-strongly convex, $`L`$-smooth objective on $`\mathbb R^n`$, the
Nesterov update above, with $`\alpha=1/L`$ and $`\beta=(\sqrt\kappa-1)/(\sqrt\kappa+1)`$,
satisfies the accelerated objective bound

```math
f(x_k)-f(x^\star)\le
\frac{L+m}{2}\|x_0-x^\star\|_2^2
\left(1-\frac1{\sqrt\kappa}\right)^k.
```

This yields $`O(\sqrt\kappa\log(1/\varepsilon))`$ iterations for a fixed initial
error scale. See [Bubeck, §3.7, Theorem 3.18 and its proof](https://arxiv.org/pdf/1405.4980).
For merely convex smooth objectives, the $`O(1/k^2)`$ accelerated bound needs an
appropriate varying-momentum scheme; that schedule is not implemented here.
Both classes default to `step_size=0.01` and `momentum=0.9`; these defaults and the
MNIST comparison settings are not automatic theorem-based tuning. Neither method
promises monotone objective values or global minima on nonconvex objectives.

## Conjugate directions and conjugate gradients

For the quadratic

```math
f(x)=\frac12x^\top Ax-b^\top x,
\qquad A=A^\top\succ0,
\qquad g_k=\nabla f(x_k)=Ax_k-b,
```

the unique minimizer solves $`Ax^\star=b`$. Nonzero directions are **$`A`$-conjugate** when $`p_i^\top Ap_j=0`$ for $`i\ne j`$. Minimizing exactly along a direction gives

```math
\alpha_k=-\frac{g_k^\top p_k}{p_k^\top Ap_k},
\qquad x_{k+1}=x_k+\alpha_kp_k.
```

The step may be negative when a supplied direction points uphill. After exact searches along $`m`$ mutually conjugate directions, $`x_m`$ minimizes $`f`$ over $`x_0+\mathop{\mathrm{span}}\{p_0,\ldots,p_{m-1}\}`$. A complete set of $`n`$ directions therefore reaches $`x^\star`$ in at most $`n`$ updates in exact arithmetic. An incomplete set does not generally minimize over all of $`\mathbb R^n`$. The `conjugate_directions` API accepts these directions as rows.

### Linear CG recurrences and convergence

CG constructs the directions without storing a full conjugate basis. With $`p_0=-g_0`$, its usual recurrence is

```math
\begin{aligned}
\alpha_k&=\frac{g_k^\top g_k}{p_k^\top Ap_k},\\
x_{k+1}&=x_k+\alpha_kp_k,\\
g_{k+1}&=g_k+\alpha_kAp_k,\\
\beta_{k+1}&=\frac{g_{k+1}^\top g_{k+1}}{g_k^\top g_k},\\
p_{k+1}&=-g_{k+1}+\beta_{k+1}p_k.
\end{aligned}
```

Here $`g_k=Ax_k-b`$ is the gradient, the negative of the alternative residual convention $`r_k=b-Ax_k`$. Exact CG minimizes the quadratic over the growing affine Krylov space

```math
x_0+\mathcal K_k(A,g_0),
\qquad
\mathcal K_k(A,g_0)=\mathop{\mathrm{span}}\{g_0,Ag_0,\ldots,A^{k-1}g_0\}.
```

For $`\|v\|_A=(v^\top Av)^{1/2}`$, $`\kappa=\lambda_{\max}(A)/\lambda_{\min}(A)`$, and $`q=(\sqrt\kappa-1)/(\sqrt\kappa+1)`$, the exact-arithmetic bound is

```math
\begin{aligned}
\|x_k-x^\star\|_A&\le 2q^k\|x_0-x^\star\|_A,\\
f(x_k)-f^\star&\le4q^{2k}\bigl(f(x_0)-f^\star\bigr).
\end{aligned}
```

The objective bound follows from $`f(x)-f^\star=\frac12\|x-x^\star\|_A^2`$. CG also terminates in at most $`n`$ updates in exact arithmetic; favorable eigenvalue clustering can make the condition-number bound pessimistic. When $`\kappa=1`$, one nontrivial update suffices. See [Shewchuk, *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain*](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf).

In [`conjugate_gradient.py`](../src/conjugate_gradient.py), `v1` uses the recurrence above, with one main product $`Ap_k`$ per iteration. `v0` recomputes $`g_{k+1}=Ax_{k+1}-b`$ and uses

```math
\alpha_k=-\frac{g_k^\top p_k}{p_k^\top Ap_k},
\qquad
\beta_{k+1}=\frac{p_k^\top Ag_{k+1}}{p_k^\top Ap_k}.
```

The variants agree in exact arithmetic; `v0` needs an additional matrix-vector product. Floating-point errors can destroy exact orthogonality and finite termination. Before accepting convergence, the solver checks the true residual against

```math
\|Ax_k-b\|\le\max\{\texttt{tol},\;\texttt{rtol}\,\|b\|\}.
```

If a recursively updated residual passes but the true residual fails, the solver replaces the residual and restarts with $`p_k=-g_k`$. It also reports the true residual after exhausting its iteration budget. Dense inputs are checked for symmetry, and encountered search curvatures must be positive; these checks are not a proof that an arbitrary input is SPD. For a callable operator, the caller must supply its dimension and ensure symmetry and positive definiteness.

### Nonlinear Fletcher–Reeves

For a differentiable, nonquadratic objective, Fletcher–Reeves retains

```math
\begin{aligned}
x_{k+1}&=x_k+\alpha_kp_k,\\
\beta_{k+1}^{\mathrm{FR}}&=
\frac{\|\nabla f(x_{k+1})\|^2}{\|\nabla f(x_k)\|^2},\\
p_{k+1}&=-\nabla f(x_{k+1})+\beta_{k+1}^{\mathrm{FR}}p_k.
\end{aligned}
```

On an SPD quadratic with exact line searches and inactive restarts, this reduces to linear CG. General nonlinear objectives do not inherit finite termination or the quadratic condition-number bound.

`NonlinearConjugateGradient` defaults to Armijo backtracking and restarts with $`p_k=-g_k`$ whenever $`g_k^\top p_k\ge-\tau\|g_k\|\|p_k\|`$, with default $`\tau=10^{-12}`$. This safeguards descent. It does not enforce the strong Wolfe curvature condition used in standard nonlinear-CG convergence results, so those results cannot be asserted for this implementation merely because it uses Fletcher–Reeves coefficients.

## Objectives, regularization, and model curvature

[`objectives.py`](../src/objectives.py) uses a data matrix $`X\in\mathbb R^{N\times d}`$ with rows $`x_i^\top`$ and no separate intercept. All coordinates of $`w`$ receive the stated regularization. Binary objectives require $`y_i\in\{-1,+1\}`$. The objective normalization matters: sums and means change gradients, curvature constants, and suitable step sizes.

### Quadratics and least squares

`Quadratic` represents $`f(x)=\frac12x^\top Ax-b^\top x+c`$ for symmetric $`A`$, with gradient $`Ax-b`$ and Hessian $`A`$. It is convex exactly when $`A\succeq0`$ and strongly convex when $`A\succ0`$. A positive semidefinite quadratic has a minimizer only if $`b\in\mathop{\mathrm{range}}(A)`$; symmetry alone does not make a quadratic convex or suitable for linear CG.

`LeastSquares` uses $`\lambda=\texttt{l2}\ge0`$ and

```math
\begin{aligned}
f(w)&=\frac{1}{2N}\|Xw-y\|^2+\frac\lambda2\|w\|^2,\\
\nabla f(w)&=\frac1N X^\top(Xw-y)+\lambda w,\\
\nabla^2f(w)&=H=\frac1N X^\top X+\lambda I.
\end{aligned}
```

Thus $`f`$ is $`L`$-smooth with $`L=\|X\|_2^2/N+\lambda`$. If $`\mu=\lambda_{\min}(X^\top X/N)+\lambda\gt 0`$, it is $`\mu`$-strongly convex, has a unique minimizer, and satisfies the PL inequality with constant $`\mu`$. Regularization shifts every Hessian eigenvalue upward, improving the condition number when the unregularized eigenvalues are unequal.

The ellipse example multiplies the shared mean half loss by $`2N`$ to fit a
sum of squared residuals; its gradient and smoothness constant scale accordingly.

Rank-deficient, unregularized least squares still has minimizers. If $`X\ne0`$, it is PL with $`\mu_+`$ equal to the smallest positive eigenvalue of $`X^\top X/N`$:

```math
\frac12\|\nabla f(w)\|^2\ge\mu_+\bigl(f(w)-f^\star\bigr).
```

Indeed, for any least-squares minimizer $`w^\star`$, $`f(w)-f^\star=\frac12(w-w^\star)^\top H(w-w^\star)`$, and $`H^2\succeq\mu_+H`$. Null directions prevent strong convexity and uniqueness but not this objective-gap guarantee. If $`X=0`$ and $`\lambda=0`$, the objective is constant and the PL inequality is trivial.

### Logistic regression

Writing $`m_i=y_i x_i^\top w`$ and $`\sigma(t)=1/(1+e^{-t})`$, `LogisticRegression` uses

```math
\begin{aligned}
f(w)&=\frac1N\sum_{i=1}^N\log(1+e^{-m_i})+\frac\lambda2\|w\|^2,\\
\nabla f(w)&=-\frac1N\sum_{i=1}^N y_i x_i\sigma(-m_i)+\lambda w,\\
\nabla^2f(w)&=\frac1N X^\top D(w)X+\lambda I,\\
D_{ii}(w)&=\sigma(m_i)\sigma(-m_i).
\end{aligned}
```

Since $`0\lt D_{ii}(w)\le1/4`$ for finite margins,

```math
\lambda I\preceq\nabla^2f(w)\preceq
\left(\lambda+\frac{\|X\|_2^2}{4N}\right)I.
```

The objective is convex and globally smooth. For $`\lambda\gt 0`$, it is $`\lambda`$-strongly convex and $`\lambda`$-PL, and has a unique finite minimizer. The bound $`L=\lambda+\|X\|_F^2/(4N)`$ used in the MNIST experiment is a cheaper, conservative substitute for the spectral-norm bound. With $`\lambda=0`$, separable data may have no finite minimizer; full column rank alone does not provide a uniform positive lower Hessian bound as margins grow.

### Hinge loss and subgradients

Let $`a=C`$ for `reduction="sum"` and $`a=C/N`$ for `reduction="mean"`, where $`C=\texttt{penalty}\ge0`$. `HingeSVM` represents

```math
f(w)=\frac12\|w\|^2+a\sum_{i=1}^N\max\{0,1-y_i x_i^\top w\}.
```

The hinge term is convex but generally nondifferentiable at margin one. A subgradient is

```math
s(w)=w-a\sum_{i=1}^N\theta_i y_i x_i,
\qquad
\theta_i\in\begin{cases}
\{1\},&y_i x_i^\top w\lt 1,\\
[0,1],&y_i x_i^\top w=1,\\
\{0\},&y_i x_i^\top w\gt 1.
\end{cases}
```

The implementation selects $`\theta_i=0`$ at equality. The objective is $`1`$-strongly convex and has a unique minimizer. It is generally nonsmooth, and the quadratic term prevents global Lipschitz continuity. Subgradient convergence rates requiring bounded subgradients need that bound on the relevant domain or iterates. Optimality is $`0\in\partial f(w)`$; a particular nonzero selected subgradient does not by itself rule out optimality.

### Nonlinear least squares and the PL condition

PL behavior can extend beyond convex models. Let $`F:\mathbb R^d\to\mathbb R^N`$ be differentiable, $`r(w)=F(w)-y`$, and $`\mathcal L(w)=\frac12\|r(w)\|^2`$. Suppose an interpolating parameter exists, so $`\mathcal L^\star=0`$, and for some $`\mu\gt 0`$ the Jacobian satisfies $`J_F(w)J_F(w)^\top\succeq\mu I`$ throughout the region under consideration. Then

```math
\begin{aligned}
\frac12\|\nabla\mathcal L(w)\|^2
&=\frac12r(w)^\top J_F(w)J_F(w)^\top r(w)\\
&\ge\frac\mu2\|r(w)\|^2\\
&=\mu\bigl(\mathcal L(w)-\mathcal L^\star\bigr).
\end{aligned}
```

This yields a PL inequality without convexity. Having more parameters than observations does not alone guarantee interpolation or the uniform Jacobian bound. A fixed-step gradient-descent rate additionally needs a smoothness bound and iterates that remain in the region where the assumptions hold. For the mean loss $`\mathcal L/N`$, the corresponding PL constant is $`\mu/N`$.

## Reading numerical results

Objective gap, distance to a minimizer, gradient norm, projected-gradient mapping,
and linear-system residual measure different quantities. Their relationship
depends on assumptions such as convexity, strong convexity, or the PL inequality.
In particular, reaching an iteration budget proves none of these quantities is
small, and a stationary point of a nonconvex objective need not be optimal.

The package implements deterministic methods. Stochastic GD, Adam, proximal
gradient, BFGS, and Broyden updates are outside its scope. Strong convexity and
the PL condition are analytical assumptions, not additional solver classes.
