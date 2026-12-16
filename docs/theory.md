# Optimization theory

This guide connects the algorithms to the numbered DSC 123A / MATH 173A lecture
handouts. The implementation uses zero-based update counts. The following
notation applies throughout.

| Handout | Code | Meaning |
| --- | --- | --- |
| $`x^{(t)}, x^{(t+1)}`$ | `x_t`, `x_next` | Current and next iterates |
| $`\nabla f(x^{(t)}), \nabla^2 f(x^{(t)})`$ | `grad_t`, `H_t` | Gradient and Hessian |
| $`\mu^{(t)}`$ | `mu_t` | Step size for GD, projected GD or momentum. GD also supports a line search. |
| $`\beta,\gamma`$ | `beta`, `gamma` | Armijo reduction factor and sufficient-decrease constant (Lecture 13) |
| $`\Pi_\Omega`$ | `project` | A closest point in the feasible set (Lectures 17–18) |
| $`p_t`$ | `p_t` | Full Newton displacement solving $`H_t p_t=-\nabla f(x^{(t)})`$ (Lectures 21–22) |
| $`\beta`$ | `beta` | Momentum coefficient supplied by `momentum` (Lectures 23–24) |
| $`r_t,P_t,AP_t,\alpha_t,\beta_{t+1}`$ | `r_t`, `P_t`, `AP_t`, `alpha_t`, `beta_next` | CG residual, direction, product, exact step and direction coefficient (Lecture 25) |

Write $`H_t=\nabla^2 f(x^{(t)})`$ and
$`f^\star=f(x^\star)`$ when a minimizer exists. Norms are Euclidean for
vectors, spectral for linear operators, and Frobenius for matrix iterates.
Global rates assume the stated properties throughout $`\mathbb R^n`$ unless
a domain is specified.

| Theory | Implementation | Demonstration |
| --- | --- | --- |
| Gradient descent and step selection | [GD](../src/gradient_descent.py), [Armijo backtracking](../src/line_search.py), [fixed step](../src/step_sizes.py) | [Quadratics](../examples/quadratics.py), MNIST logistic regression |
| Subgradients and averaging | [Hinge-loss SVM example](../examples/svm.py) | 2D and MNIST classification |
| Convex and nonconvex constraints | [Projected GD](../src/projected_gradient.py), [projections](../src/projections.py) | [Constraints](../examples/constrained_optimization.py), MNIST ball constraint |
| Newton and momentum | [Newton](../src/newton.py), [momentum](../src/momentum.py) | [Rosenbrock](../examples/rosenbrock.py), quadratics, MNIST |
| Conjugate directions and gradients | [CG](../src/conjugate_gradient.py) | Quadratics, MNIST ridge regression |
| Least squares, logistic regression, hinge loss | [Objectives](../src/objectives.py) | [Ellipse fitting](../examples/ellipse_least_squares.py), SVM, MNIST |

The [combined notebook](../examples/mnist_optimization.ipynb) calls the five
example modules before applying the solvers to MNIST. See
[reproducibility](reproducibility.md) for dependencies, data, budgets, stopping
criteria, and recorded numerical evidence.

## Convexity, optimality, and smoothness

Let $`R`$ bound $`\|x^{(0)}-x^\star\|`$. The lectures use $`L`$ for the
Lipschitz constant of the objective in Lecture 10 and of its gradient in
Lecture 12. Each bound below specifies which applies. Lectures 26–27 use
$`c`$ for strong convexity or the PL inequality. A convex feasible set
$`\Omega`$ contains every convex combination of its points. Intersections
of convex sets are convex.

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
f(y)\ge f(x)+\nabla f(x)^\top(y-x)+\frac{c}{2}\|y-x\|^2,
\qquad c\gt 0,
```

or, equivalently in the $`C^2`$ case, $`\nabla^2f(x)\succeq c I`$. Strict convexity makes the convex-combination inequality strict for distinct points and $`0\lt t\lt 1`$; it gives at most one minimizer, but does not by itself ensure existence. Strong convexity implies strict convexity. Every local minimizer of a convex objective on a convex feasible set is global.

Continuity on a nonempty compact feasible set guarantees an attained minimum.
A differentiable strongly convex function on all of $`\mathbb R^n`$ also attains
its unique minimum: its quadratic lower bound makes it coercive.

An unconstrained differentiable local minimizer satisfies $`\nabla f(x^\star)=0`$. For $`C^2`$ functions its Hessian must also be positive semidefinite. These conditions alone are not sufficient: $`f(x_1,x_2)=x_1^3+2x_2^2`$ satisfies both at the origin without having a local minimum there. A stationary point with positive definite Hessian is a strict local minimum; for convex $`f`$, every stationary point is a global minimum.

An $`L`$-smooth function satisfies $`\|\nabla f(x)-\nabla f(y)\|\le L\|x-y\|`$. Integrating the gradient along the segment from $`x`$ to $`y`$ gives the descent lemma:

```math
f(y)\le f(x)+\nabla f(x)^\top(y-x)+\frac L2\|y-x\|^2.
```

For $`C^2`$ functions on an open convex domain, $`L`$-smoothness is equivalent to $`\|\nabla^2f(x)\|_2\le L`$ throughout the domain. Convexity additionally gives $`0\preceq\nabla^2f(x)\preceq LI`$. An $`L`$-Lipschitz objective instead satisfies $`|f(x)-f(y)|\le L\|x-y\|`$. On the full space, this bounds gradient norms for differentiable functions and all subgradient norms for convex functions.

## Gradient descent and its convergence guarantees

`GradientDescent` uses the Euclidean update from Lecture 7

```math
x^{(t+1)}=x^{(t)}-\mu^{(t)}\nabla f(x^{(t)}).
```

For a constant step $`\mu`$, GD minimizes the quadratic surrogate $`f(x^{(t)})+\nabla f(x^{(t)})^\top s+\|s\|^2/(2\mu)`$ over $`s`$. Its isotropic curvature $`I/\mu`$ approximates the Hessian; the descent lemma makes this surrogate an upper bound when $`\mu\le1/L`$.

Substitution into the descent lemma yields

```math
f(x^{(t+1)})\le f(x^{(t)})-\mu\left(1-\frac{L\mu}{2}\right)\|\nabla f(x^{(t)})\|^2.
```

Thus $`0\lt \mu\lt 2/L`$ gives strict descent when $`\nabla f(x^{(t)})\ne0`$. The following bounds use the simpler range $`0\lt \mu\le1/L`$.

**Convex objectives.** If $`f`$ is convex, $`L`$-smooth, and has a minimizer, then for $`t\ge1`$,

```math
f(x^{(t)})-f^\star\le\frac{R^2}{2\mu t}.
```

The proof combines convexity, smoothness, and the squared-distance identity to obtain

```math
f(x^{(s+1)})-f^\star\le
\frac{\|x^{(s)}-x^\star\|^2-\|x^{(s+1)}-x^\star\|^2}{2\mu}.
```

Summing telescopes the distances; monotonicity bounds the last objective gap by the average of the preceding gaps. At $`\mu=1/L`$, the rate is $`LR^2/(2t)`$.

**Nonconvex objectives.** Convexity is unnecessary for a stationarity bound. If $`f`$ is $`L`$-smooth and bounded below by a finite $`f_{\inf}`$, summing sufficient decrease gives

```math
\min_{0\le s\lt t}\|\nabla f(x^{(s)})\|^2
\le\frac{2(f(x^{(0)})-f_{\inf})}{\mu t}.
```

Reaching a gradient norm at most $`\varepsilon`$ therefore takes $`O(\varepsilon^{-2})`$ iterations under these assumptions. A small gradient can occur near a minimum, maximum, or saddle; this bound does not establish a global minimum or convergence of the iterates themselves.

**Strong convexity and the Polyak–Łojasiewicz inequality.** Strong convexity implies the PL condition

```math
\frac12\|\nabla f(x)\|^2\ge c(f(x)-f^\star).
```

Combining this condition directly with sufficient decrease gives

```math
f(x^{(t)})-f^\star\le(1-\mu c)^t(f(x^{(0)})-f^\star),
\qquad 0\lt \mu\le1/L.
```

At $`\mu=1/L`$, the factor is $`1-c/L`$; the condition number $`\kappa=L/c`$ measures the resulting difficulty. PL is weaker than strong convexity: it allows nonunique minimizers and even some nonconvex objectives, while ensuring that every stationary point is globally optimal.

Rank-deficient least squares provides a convex PL example without strong convexity; its constant is derived below. A nonconvex example is $`f(x)=x^2+2\sin^2x`$: it satisfies PL with $`c=1/24`$, yet $`f''(\pi/2)=-2`$. To see the PL bound, use $`f(x)\le3x^2`$ and $`|f'(x)|\ge|x|/2`$: for $`|x|\le\pi/2`$ the sine term has the same sign as $`x`$, while outside that interval $`2|x|-2\ge|x|/2`$. Existence of a minimizer and valid constants must be checked for the actual objective; they do not follow from a solver's stopping status.

For an SPD quadratic, let $`e^{(t)}=x^{(t)}-x^\star`$. With eigenvalues in $`[c,L]`$, GD has the exact error recurrence

```math
e^{(t+1)}=(I-\mu A)e^{(t)},\qquad
\|e^{(t)}\|\le\left(\max_i|1-\mu\lambda_i(A)|\right)^t\|e^{(0)}\|.
```

The best constant step for the worst-case spectrum in $`[c,L]`$ is $`\mu=2/(L+c)`$,
giving $`(\kappa-1)/(\kappa+1)`$. This quadratic calculation explains the
slowing effect of poor conditioning and provides a baseline for momentum and CG.

## Step selection

### Armijo backtracking

Lecture 13 starts each search with $`\mu=1`$. For a descent direction
$`p`$ at $`x`$ and $`0\lt\gamma\lt1`$, accept the first trial satisfying

```math
f(x+\mu p)\le f(x)+\gamma\mu\nabla f(x)^\top p.
```

If the test fails, set $`\mu\leftarrow\beta\mu`$ with $`0\lt\beta\lt1`$
and try the same direction again. For GD, $`p=-\nabla f(x)`$, so the
right-hand side is $`f(x)-\gamma\mu\|\nabla f(x)\|^2`$.
After acceptance GD uses $`\mu^{(t)}=\mu`$.

The defaults `mu0=1`, `beta=0.8` and `gamma=0.5` reproduce Lecture 13, §4.
For $`f(x)=(x_1-1)^4+(x_1+x_2-1)^2`$ at the origin, the test becomes
$`(6\mu-1)^4+(8\mu-1)^2\le 2-20\mu`$. The first accepted step is
$`0.8^{11}`$, giving $`x^{(1)}=0.8^{11}(6,2)`$.
The homework comparisons can choose different values through
`line_search_options`.

Differentiability and strict descent guarantee acceptance for sufficiently
small positive steps. For GD on an $`L`$-smooth objective, the descent
lemma guarantees acceptance for $`\mu\le 2(1-\gamma)/L`$. A search
starting at $`\mu_0`$ with no numerical limits therefore returns

```math
\mu^{(t)}\ge\underline{\mu}
=\min\left\{\mu_0,\frac{2\beta(1-\gamma)}{L}\right\}.
```

For a lower bound $`f_{\inf}`$, summing the decrease gives
$`\min_{0\le s\lt t}\|\nabla f(x^{(s)})\|^2\le(f(x^{(0)})-f_{\inf})/(\gamma\underline{\mu}t)`$.
For convex, $`L`$-smooth $`f`$ with a minimizer, $`\gamma=1/2`$ and $`\mu_0=1`$,
Lecture 13, Theorem 5.1 gives

```math
f(x^{(t)})-f^\star\le\frac{R^2}{2t\min\{1,\beta/L\}},\qquad t\ge1.
```

GD stops at a zero gradient. The standalone search requires a
strict descent direction, rejects nonfinite trials and raises `LineSearchError`
if `max_backtracks` or `min_step` prevents a successful trial.

## Subgradient methods and averaging

For convex $`f`$, a subgradient $`g_t\in\partial f(x^{(t)})`$ satisfies
$`f(y)\ge f(x^{(t)})+g_t^\top(y-x^{(t)})`$ for all $`y`$. The
[hinge-loss SVM example](../examples/svm.py) uses
$`w^{(t+1)}=w^{(t)}-\mu^{(t)}g_t`$. Its objective can increase on some updates.

Lecture 10's averaging argument extends to subgradients. Suppose a minimizer
exists, $`\|x^{(0)}-x^\star\|\le R`$, and $`\|g_t\|\le L`$ along the iterates.
Expanding the squared distance gives

```math
\|x^{(t+1)}-x^\star\|^2
\le\|x^{(t)}-x^\star\|^2-2\mu^{(t)}(f(x^{(t)})-f^\star)+(\mu^{(t)})^2L^2.
```

For a constant step $`\mu`$ and $`T`$ updates, telescoping and convexity yield

```math
f(\bar x_T)-f^\star
\le\frac{R^2}{2\mu T}+\frac{\mu L^2}{2},
\qquad \bar x_T=\frac1T\sum_{t=0}^{T-1}x^{(t)}.
```

The best of the same pre-update iterates obeys this bound too.
[`fixed_step(R, L, T)`](../src/step_sizes.py) sets $`\mu=R/(L\sqrt T)`$
for positive finite $`R,L`$ and a positive integer $`T`$. This gives
$`RL/\sqrt T`$ for the average and best iterates. The last iterate can
have a larger gap. With `average=True` the solver returns $`\bar x_T`$
as `average_x` independently of history sampling.

For arbitrary positive steps the corresponding bound is

```math
\min_{0\le t\lt T}(f(x^{(t)})-f^\star)
\le\frac{R^2+L^2\sum_{t=0}^{T-1}(\mu^{(t)})^2}
{2\sum_{t=0}^{T-1}\mu^{(t)}}.
```

It also bounds the objective gap of the step-weighted average
$`\sum_t\mu^{(t)}x^{(t)}/\sum_t\mu^{(t)}`$. The solver always computes a
uniform average when requested. For the regularized hinge objective, the
quadratic term makes subgradients globally unbounded. Applying this result
requires a valid bound along the iterates or on a bounded domain.

A zero selected subgradient proves convex optimality, but a nonzero selection
does not exclude $`0\in\partial f(w)`$. The SVM solver reports `stationary` when
the norm of the selected subgradient is at most `tol`.

## Projection methods and constrained optimality

For a nonempty closed set $`\Omega`$, a Euclidean projection is a closest
point $`\Pi_\Omega(x)\in\arg\min_{y\in\Omega}\|x-y\|_2`$. If $`\Omega`$ is
convex, the projection is unique. For any $`x\in\Omega`$, Lectures 17–18 give

```math
\begin{aligned}
\langle y-\Pi_\Omega(y),x-\Pi_\Omega(y)\rangle&\le0,\\
\|\Pi_\Omega(y)-x\|^2+\|y-\Pi_\Omega(y)\|^2&\le\|y-x\|^2.
\end{aligned}
```

Applying the first inequality twice gives firm nonexpansiveness,
$`\|\Pi_\Omega(u)-\Pi_\Omega(v)\|^2\le\langle\Pi_\Omega(u)-\Pi_\Omega(v),u-v\rangle`$,
which also implies nonexpansiveness. [Projected GD](../src/projected_gradient.py)
first projects the supplied starting point to obtain $`x^{(0)}\in\Omega`$.
Each iteration has two steps.

```math
\begin{aligned}
y^{(t+1)}&=x^{(t)}-\mu^{(t)}\nabla f(x^{(t)}),\\
x^{(t+1)}&=\Pi_\Omega(y^{(t+1)}).
\end{aligned}
```

The solver tests the norm of the projected-gradient mapping at the
current point, even on the last iteration.

```math
G_\mu(x)=\frac{x-\Pi_\Omega(x-\mu\nabla f(x))}{\mu}.
```

For feasible $`x`$ and $`\mu\gt0`$, $`G_\mu(x)=0`$ is equivalent to
$`\nabla f(x)^\top(y-x)\ge0`$ for every $`y\in\Omega`$. For convex differentiable
$`f`$, this inequality characterizes constrained optimality. The gradient
can remain nonzero at a boundary solution.

If $`f`$ is convex and $`L`$-smooth, a constrained minimizer exists, and
$`0\lt\mu\le1/L`$ is fixed, the projection inequality yields

```math
f(x^{(t)})-f^\star\le
\frac{\|x^{(0)}-x^\star\|^2}{2\mu t},\qquad t\ge1.
```

### Projection formulas

[`projections.py`](../src/projections.py) implements three convex projections.
A box clips each coordinate to its bounds. A coordinate halfspace clips only
one coordinate, with $`x_1\ge0`$ as the default. The ball of radius $`r`$
keeps a feasible point fixed and otherwise returns $`rx/\|x\|`$.

The following sets can be nonconvex. A closest point need not be unique.

- A sphere of radius $`r`$ maps nonzero $`x`$ to $`rx/\|x\|`$. At zero the
  code selects $`re_1`$.
- For $`B_{s,n}=\{x\in\mathbb R^n:\|x\|_0\le s\}`$, choose the index set
  $`S`$ of the $`s`$ largest magnitudes. Keep $`x_i`$ for $`i\in S`$ and set
  other entries to zero. Ties favor earlier indices. Lecture 27's example
  gives $`\Pi_{B_{2,4}}(1,2,-3,4)=(0,0,-3,4)`$.
- For $`L_{r,n,m}=\{X\in\mathbb R^{n\times m}:\mathop{\mathrm{rank}}(X)\le r\}`$
  write $`X=U\Sigma V^\top`$. Keep the $`r`$ largest singular values to form
  $`\widehat\Sigma`$. Then $`U\widehat\Sigma V^\top`$ minimizes Frobenius
  distance, with squared error $`\sum_{i\gt r}\sigma_i(X)^2`$.

Pass `convex=False` for these experiments. A small selected projection
residual produces `stationary`, which indicates an approximate fixed point.
The convex variational inequality, nonexpansiveness and global rate need
not hold.

A weaker descent result still applies. At feasible $`x`$, a closest point
$`x^+=\Pi_\Omega(x-\mu\nabla f(x))`$ competes with $`x`$ itself, giving
$`\nabla f(x)^\top(x^+-x)\le-\|x^+-x\|^2/(2\mu)`$. For $`L`$-smooth $`f`$,

```math
f(x^+)\le f(x)-\left(\frac1{2\mu}-\frac L2\right)\|x^+-x\|^2.
```

For fixed $`0\lt\mu\lt1/L`$ and lower-bounded $`f`$, squared step lengths
are summable. This alone does not prove convergence of the entire sequence
or convergence to a minimum.

## Newton's method and local quadratic convergence

Lectures 21–22 approximate $`f`$ by its second-order Taylor model at $`x^{(t)}`$.
Set $`g(x)=\nabla f(x)`$ and $`H(x)=\nabla^2 f(x)`$. Writing $`p=z-x^{(t)}`$,
the model and update are

```math
\begin{aligned}
g_t(z)&=f(x^{(t)})+\nabla f(x^{(t)})^\top p+\tfrac12 p^\top H_t p,\\
H_t p_t&=-\nabla f(x^{(t)}),\\
x^{(t+1)}&=x^{(t)}+p_t
=x^{(t)}-H_t^{-1}\nabla f(x^{(t)}).
\end{aligned}
```

Lecture 21 uses $`g_t(z)`$ for the local quadratic model. The direction
$`p_t`$ solves its stationarity equation. If $`H_t\succ0`$, the direction
minimizes the model and $`\nabla f(x^{(t)})^\top p_t=-p_t^\top H_t p_t\lt0`$
away from stationarity. An invertible indefinite Hessian can give a
non-descent direction. [`Newton`](../src/newton.py) solves the linear system
directly, which typically costs $`O(n^3)`$ for a dense matrix. On an SPD
quadratic a full step solves $`Ax=b`$ in exact arithmetic.

### A quantitative local theorem

Suppose $`\nabla f(x^\star)=0`$. Let $`h,L\gt 0`$ and $`r=2h/(3L)`$. Assume $`f`$ is twice
continuously differentiable on an open neighborhood of the closed ball
$`\overline B(x^\star,r)`$, and, for all $`x,y`$ in that ball,

```math
\|H(x^\star)^{-1}\|_{\mathrm{op}}\le\frac1h,
\qquad
\|H(x)-H(y)\|_{\mathrm{op}}\le L\|x-y\|_2.
```

If $`\|x^{(0)}-x^\star\|_2\lt r`$, the full Newton iterates remain in the ball,
are well-defined, converge to $`x^\star`$, and satisfy

```math
\boxed{\|x^{(t+1)}-x^\star\|_2
\le\frac{3L}{2h}\|x^{(t)}-x^\star\|_2^2.}
```

Here $`L`$ controls Hessian variation. The number $`h`$
bounds the smallest absolute Hessian eigenvalue at $`x^\star`$ away from zero;
it is not necessarily a strong-convexity constant.

**Proof.** The perturbation bound gives
$`\sigma_{\min}(H(x))\ge h-Lr=h/3`$, hence $`\|H(x)^{-1}\|_{\mathrm{op}}\le3/h`$.
For $`e=x-x^\star`$, the fundamental theorem of calculus gives

```math
\begin{aligned}
g(x)&=\int_0^1H(x^\star+te)e\,dt,\\
x-H(x)^{-1}g(x)-x^\star
&=H(x)^{-1}\int_0^1\bigl[H(x)-H(x^\star+te)\bigr]e\,dt.
\end{aligned}
```

Taking norms gives $`(3/h)\int_0^1L(1-t)\|e\|_2^2dt=3L\|e\|_2^2/(2h)`$.
Since this equals $`\|e\|_2^2/r\lt \|e\|_2`$, induction keeps the iterates inside the
ball; the normalized errors satisfy $`\|e^{(t)}\|_2/r\le(\|e^{(0)}\|_2/r)^{2^t}\to0`$.

The theorem concerns **any nondegenerate stationary point**. Positive definiteness
of $`H(x^\star)`$ additionally makes it a strict local minimum; a negative definite
or indefinite Hessian gives a maximum or saddle. For example, full Newton reaches
the maximum of $`f(x)=-x^2/2`$ in one step. Replacing $`f`$ by $`-f`$ leaves its Newton
iteration unchanged. Local quadratic convergence alone is no global-optimality guarantee.

### Limits of full Newton

A full step can increase the objective or leave its domain. If the Hessian
solve fails, `Newton` returns `singular_hessian` and keeps the last accepted
point. The solver never shifts the Hessian. In the [MNIST example](../examples/mnist_optimization.ipynb),
the quadratic penalty is part of the loss for both GD and Newton.

- **Cycling:** for $`f(x)=x^4/4-x^2+2x+1`$, full Newton sends $`0\mapsto1\mapsto0`$.
- **Domain escape:** for $`f(x)=x-\log x`$ on $`x\gt 0`$, the update is $`2x-x^2`$;
  $`x^{(0)}=3`$ gives $`x^{(1)}=-3`$, outside the domain despite strict convexity.
- **Singular limiting Hessian:** for $`f(x)=x^4`$ and $`x^{(0)}\ne0`$, the update is
  $`x^{(t+1)}=2x^{(t)}/3`$. Convergence is linear because $`f''(0)=0`$.

## Momentum and acceleration

Lectures 23–24 start at $`t=1`$ with $`x^{(0)}=x^{(1)}`$.
[`HeavyBall` and `Nesterov`](../src/momentum.py) use the equivalent indexing
from course notes §14. They set $`x^{(-1)}=x^{(0)}`$ and start the first
update at $`t=0`$. This keeps history and step schedules aligned across solvers.

```math
\begin{aligned}
\text{Heavy ball}\quad x^{(t+1)}
&=x^{(t)}-\mu\nabla f(x^{(t)})+\beta(x^{(t)}-x^{(t-1)}),\\
\text{Nesterov}\quad y^{(t)}
&=x^{(t)}+\beta(x^{(t)}-x^{(t-1)}),\\
x^{(t+1)}&=y^{(t)}-\mu\nabla f(y^{(t)}).
\end{aligned}
```

Heavy ball evaluates the gradient at $`x^{(t)}`$. Nesterov uses $`y^{(t)}`$.
With $`\beta=0`$ both reduce to GD. A callable step schedule receives the
point, value and gradient used for that method's update. The stopping test
uses $`\|\nabla f(x^{(t)})\|`$ for both.

For $`f(x)=\tfrac12 x^\top Ax-b^\top x`$, $`A=A^\top\succ0`$, write
$`\kappa=\lambda_{\max}/\lambda_{\min}`$. The
[quadratic example](../examples/quadratics.py) uses Lecture 23, §4.

```math
\begin{aligned}
q_{\mathrm{HB}}&=\frac{\sqrt\kappa-1}{\sqrt\kappa+1},
&\mu_{\mathrm{HB}}&=\frac{4}{(\sqrt{\lambda_{\max}}+\sqrt{\lambda_{\min}})^2},
&\beta_{\mathrm{HB}}&=q_{\mathrm{HB}}^2,\\
q_{\mathrm{N}}&=1-\frac1{\sqrt\kappa},
&\mu_{\mathrm{N}}&=\frac{1}{\lambda_{\max}},
&\beta_{\mathrm{N}}&=q_{\mathrm{HB}}.
\end{aligned}
```

For heavy ball, the error recurrence along an eigenvector with eigenvalue
$`\lambda`$ has characteristic polynomial
$`z^2-(1+\beta-\mu\lambda)z+\beta`$. With the tuning above its roots
have modulus $`q_{\mathrm{HB}}`$. For $`\kappa\gt1`$ repeated roots at the
spectral endpoints can introduce a polynomial factor. The resulting bounds
are $`O((t+1)q_{\mathrm{HB}}^t)`$ for distance and $`O((t+1)^2q_{\mathrm{HB}}^{2t})`$
for objective gap. The spectral factor alone need not bound contraction
at every step. The tuning originates with
[Polyak's two-step method](https://www.sciencedirect.com/science/article/pii/0041555364901375).
These guarantees are specific to quadratics.

For a $`c`$-strongly convex, $`L`$-smooth objective on $`\mathbb R^n`$,
take $`\kappa=L/c`$, $`\mu=1/L`$ and
$`\beta=(\sqrt\kappa-1)/(\sqrt\kappa+1)`$. The Nesterov update satisfies

```math
f(x^{(t)})-f(x^\star)\le
\frac{L+c}{2}\|x^{(0)}-x^\star\|_2^2
\left(1-\frac1{\sqrt\kappa}\right)^t.
```

This yields $`O(\sqrt\kappa\log(1/\varepsilon))`$ iterations for a fixed initial
error scale. See [Bubeck, §3.7, Theorem 3.18 and its proof](https://arxiv.org/pdf/1405.4980).
For merely convex smooth objectives, the $`O(1/t^2)`$ accelerated bound needs an
appropriate varying-momentum scheme, which is outside these implementations.
The defaults `step_size=0.01` and `momentum=0.9` and the MNIST comparison
settings are experimental choices. Neither method promises monotone
objective values or global minima on nonconvex objectives.

## Conjugate directions and conjugate gradients

[Lecture 25's two CG versions](../src/conjugate_gradient.py) minimize

```math
\Phi(x)=\tfrac12x^\top Ax-b^\top x,
\qquad A=A^\top\succ0,\qquad r_t=\nabla\Phi(x^{(t)})=Ax^{(t)}-b.
```

The unique minimizer solves $`Ax^\star=b`$. Nonzero directions are
$`A`$-conjugate if $`P_i^\top AP_j=0`$ for $`i\ne j`$.

### Exact line search along a conjugate direction

Expanding the quadratic along $`P_t`$ gives

```math
\Phi(x^{(t)}+aP_t)=\Phi(x^{(t)})+a r_t^\top P_t+\frac{a^2}{2}P_t^\top AP_t.
```

Since $`P_t^\top AP_t\gt0`$, setting the derivative in $`a`$ to zero gives

```math
\alpha_t=-\frac{r_t^\top P_t}{P_t^\top AP_t},
\qquad x^{(t+1)}=x^{(t)}+\alpha_tP_t.
```

`conjugate_directions` takes the vectors $`P_t`$ as rows. The exact step
can be negative when a supplied direction points uphill. After $`\ell`$
searches along mutually conjugate directions, $`x^{(\ell)}`$ minimizes
$`\Phi`$ over $`x^{(0)}+\mathop{\mathrm{span}}\{P_0,\ldots,P_{\ell-1}\}`$.
A complete set of $`n`$ directions therefore reaches the solution in at
most $`n`$ updates in exact arithmetic.

### Linear CG recurrences

Both variants start with $`r_0=Ax^{(0)}-b`$ and $`P_0=-r_0`$. Stop at a
zero residual before forming a quotient. Each iteration computes $`AP_t`$
once and reuses it.

**Version 0** uses the exact line search above, then recomputes the gradient.
Choosing $`\beta_{t+1}`$ to enforce $`P_t^\top AP_{t+1}=0`$ gives

```math
\begin{aligned}
r_{t+1}&=Ax^{(t+1)}-b,\\
\beta_{t+1}&=\frac{P_t^\top A r_{t+1}}{P_t^\top AP_t}
=\frac{(AP_t)^\top r_{t+1}}{P_t^\top AP_t},\\
P_{t+1}&=-r_{t+1}+\beta_{t+1}P_t.
\end{aligned}
```

The code computes the next direction at the end of the loop. Lecture 25,
§3.1 uses the same formula at the start of the following iteration.

**Version 1** uses $`r_t^\top P_{t-1}=0`$ from the preceding exact search.
Hence $`-r_t^\top P_t=r_t^\top r_t`$. Lecture 25, §3.2 updates the residual
recursively, saving the product $`Ax^{(t+1)}`$ on ordinary iterations.

```math
\begin{aligned}
\alpha_t&=\frac{r_t^\top r_t}{P_t^\top AP_t},\\
x^{(t+1)}&=x^{(t)}+\alpha_tP_t,\\
r_{t+1}&=r_t+\alpha_t AP_t,\\
\beta_{t+1}&=\frac{r_{t+1}^\top r_{t+1}}{r_t^\top r_t},\\
P_{t+1}&=-r_{t+1}+\beta_{t+1}P_t.
\end{aligned}
```

Both versions check the residual before computing the next direction.
They agree in exact arithmetic.

### Convergence and numerical stopping

Exact CG minimizes $`\Phi`$ over the growing affine Krylov space

```math
x^{(0)}+\mathcal K_t(A,r_0),\qquad
\mathcal K_t(A,r_0)=\mathop{\mathrm{span}}\{r_0,Ar_0,\ldots,A^{t-1}r_0\}.
```

For $`\|v\|_A=(v^\top Av)^{1/2}`$, $`\kappa=\lambda_{\max}(A)/\lambda_{\min}(A)`$,
and $`q=(\sqrt\kappa-1)/(\sqrt\kappa+1)`$, the exact-arithmetic bound is

```math
\begin{aligned}
\|x^{(t)}-x^\star\|_A&\le2q^t\|x^{(0)}-x^\star\|_A,\\
\Phi(x^{(t)})-\Phi(x^\star)&\le4q^{2t}\bigl(\Phi(x^{(0)})-\Phi(x^\star)\bigr).
\end{aligned}
```

The second inequality follows from $`\Phi(x)-\Phi(x^\star)=\frac12\|x-x^\star\|_A^2`$.
In exact arithmetic CG terminates in at most $`n`$ updates. Clustering of
eigenvalues can make the condition-number bound pessimistic. For $`\kappa=1`$
one nontrivial update suffices. See [Shewchuk, *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain*](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf).

Floating-point errors can destroy orthogonality and finite termination.
Both variants check the true residual before reporting convergence.

```math
\|Ax^{(t)}-b\|\le\max\{\texttt{tol},\;\texttt{rtol}\,\|b\|\}.
```

If the recursive residual passes but the true residual fails, `v1` replaces
$`r_t`$ with the true value and restarts with $`P_t=-r_t`$. It also checks the
true residual when the budget runs out. The solver checks dense inputs for
symmetry and every search direction for positive curvature. These checks
alone cannot establish positive definiteness. For a callable operator,
supply its dimension and ensure symmetry and positive definiteness.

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

Thus $`f`$ is $`L`$-smooth with $`L=\|X\|_2^2/N+\lambda`$. If $`c=\lambda_{\min}(X^\top X/N)+\lambda\gt 0`$, it is $`c`$-strongly convex, has a unique minimizer, and satisfies the PL inequality with constant $`c`$. Regularization shifts every Hessian eigenvalue upward, improving the condition number when the unregularized eigenvalues are unequal.

The ellipse example multiplies the shared mean half loss by $`2N`$ to fit a
sum of squared residuals; its gradient and smoothness constant scale accordingly.

Rank-deficient, unregularized least squares still has minimizers. If $`X\ne0`$, it is PL with $`c_+`$ equal to the smallest positive eigenvalue of $`X^\top X/N`$:

```math
\frac12\|\nabla f(w)\|^2\ge c_+\bigl(f(w)-f^\star\bigr).
```

Indeed, for any least-squares minimizer $`w^\star`$, $`f(w)-f^\star=\frac12(w-w^\star)^\top H(w-w^\star)`$, and $`H^2\succeq c_+H`$. Null directions prevent strong convexity and uniqueness but not this objective-gap guarantee. If $`X=0`$ and $`\lambda=0`$, the objective is constant and the PL inequality is trivial.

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
g(w)=w-a\sum_{i=1}^N\theta_i y_i x_i,
\qquad
\theta_i\in\begin{cases}
\{1\},&y_i x_i^\top w\lt 1,\\
[0,1],&y_i x_i^\top w=1,\\
\{0\},&y_i x_i^\top w\gt 1.
\end{cases}
```

The implementation selects $`\theta_i=0`$ at equality. The objective is $`1`$-strongly convex and has a unique minimizer. It is generally nonsmooth, and the quadratic term prevents global Lipschitz continuity. Subgradient convergence rates requiring bounded subgradients need that bound on the relevant domain or iterates. Optimality is $`0\in\partial f(w)`$; a particular nonzero selected subgradient does not by itself rule out optimality.

### Nonlinear least squares and the PL condition

PL behavior can extend beyond convex models. Let $`F:\mathbb R^d\to\mathbb R^N`$ be differentiable, $`r(w)=F(w)-y`$, and $`\mathcal L(w)=\frac12\|r(w)\|^2`$. Suppose an interpolating parameter exists, so $`\mathcal L^\star=0`$, and for some $`c\gt 0`$ the Jacobian satisfies $`J_F(w)J_F(w)^\top\succeq c I`$ throughout the region under consideration. Then

```math
\begin{aligned}
\frac12\|\nabla\mathcal L(w)\|^2
&=\frac12r(w)^\top J_F(w)J_F(w)^\top r(w)\\
&\ge\frac{c}{2}\|r(w)\|^2\\
&=c\bigl(\mathcal L(w)-\mathcal L^\star\bigr).
\end{aligned}
```

This yields a PL inequality without convexity. Having more parameters than observations does not alone guarantee interpolation or the uniform Jacobian bound. A fixed-step gradient-descent rate additionally needs a smoothness bound and iterates that remain in the region where the assumptions hold. For the mean loss $`\mathcal L/N`$, the corresponding PL constant is $`c/N`$.

## Reading numerical results

Objective gap, distance to a minimizer, gradient norm, projected-gradient mapping,
and linear-system residual measure different quantities. Their relationship
depends on assumptions such as convexity, strong convexity, or the PL inequality.
In particular, reaching an iteration budget proves none of these quantities is
small, and a stationary point of a nonconvex objective need not be optimal.

The package implements deterministic methods. Stochastic GD, Adam, proximal
gradient, BFGS, and Broyden updates are outside its scope. Strong convexity and
the PL condition are analytical assumptions, not additional solver classes.
