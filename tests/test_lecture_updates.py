"""Compare intermediate iterates with the lecture and practice-final calculations."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from gradient_descent_convex import (
    ConjugateGradient, GradientDescent, HeavyBall, Nesterov, Newton,
    ProjectedGradientDescent, Quadratic, armijo_backtracking, conjugate_directions,
    project_ball, project_box, project_coordinate_halfspace, project_low_rank,
    project_sparse, project_sphere,
)


class LectureUpdates(unittest.TestCase):
    def test_armijo_restarts_at_one(self):
        # Lecture 13, §4. The next search can accept a larger step than the first.
        def f(x):
            return (x[0] - 1)**4 + (x.sum() - 1)**2

        def grad(x):
            return np.array([4 * (x[0] - 1)**3, 0]) + 2 * (x.sum() - 1)

        gd = GradientDescent(line_search="armijo", max_iter=2, store_iterates=True)
        result = gd.minimize(f, grad, [0, 0])
        mu_t = [h.step_size for h in result.history[1:]]
        assert_allclose(mu_t, [0.8**11, 0.8**8])
        assert_allclose(result.iterates[1], np.array([6, 2]) * 0.8**11)

    def test_armijo_accepts_equality(self):
        f = Quadratic([[1]], [0])
        # At x=1, p=-1, mu=1, gamma=1/2, both sides equal zero.
        mu_t = armijo_backtracking(f.fun, [1], [-1], [1], max_backtracks=0)
        self.assertEqual(mu_t, 1)

    def test_armijo_rejects_nonfinite_trials(self):
        # The first two trials lie outside the domain of x - log(x).
        def f(x):
            return x[0] - np.log(x[0]) if x[0] > 0 else np.inf

        mu = armijo_backtracking(f, [3], [-6], [2/3], beta=0.5, gamma=0.5)
        self.assertEqual(mu, 1/4)

    def test_newton_square_root(self):
        # Lecture 21, §4. The positive stationary point of x³/3 - 2x is sqrt(2).
        result = Newton(max_iter=3, store_iterates=True).minimize(
            lambda x: x[0]**3 / 3 - 2 * x[0], lambda x: x**2 - 2, [1.5],
            hess=lambda x: np.array([[2 * x[0]]]),
        )
        assert_allclose(result.iterates, [[3/2], [17/12], [577/408], [665857/470832]],
                        rtol=1e-14)

    def test_newton_leaves_domain(self):
        # For x - log(x), the full step from x = 3 gives x_next = -3.
        result = Newton(max_iter=1).minimize(
            lambda x: x[0] - np.log(x[0]) if x[0] > 0 else np.inf,
            lambda x: 1 - 1/x, [3], hess=lambda x: np.array([[1 / x[0]**2]]),
        )
        self.assertEqual(result.status, "nonfinite")
        self.assertEqual(result.nit, 0)
        self.assertEqual(result.nfev, 2)
        assert_allclose(result.x, [3])

    def test_momentum_gradient_evaluation_points(self):
        # Lecture 23 and Practice Final 14. Nesterov takes its second
        # gradient at y_1 = (5/8, -1/2), heavy ball at x_1 = (3/4, 0).
        f = Quadratic(np.diag([1, 4]), [0, 0])
        options = dict(step_size=1/4, momentum=1/2, max_iter=2, store_iterates=True)
        for method, x2 in [(HeavyBall, [7/16, -1/2]), (Nesterov, [15/32, 0])]:
            with self.subTest(method=method.__name__):
                result = method(**options).minimize(f.fun, f.grad, [1, 1])
                assert_allclose(result.iterates, [[1, 1], [3/4, 0], x2])

    def test_nesterov_schedule_uses_lookahead_point(self):
        f = Quadratic(np.diag([1, 4]), [0, 0])
        y = [[1, 1], [5/8, -1/2]]

        def mu(t, y_t, f_y_t, grad_y_t):
            assert_allclose(y_t, y[t])
            self.assertEqual(f_y_t, f.fun(y_t))
            assert_allclose(grad_y_t, f.grad(y_t))
            return 1/4

        result = Nesterov(step_size=mu, momentum=1/2, max_iter=2).minimize(
            f.fun, f.grad, [1, 1])
        assert_allclose(result.x, [15/32, 0])

    def test_cg_recurrences(self):
        # Lecture 25 and Practice Final 16. Recover the directions from the steps.
        A, b = np.diag([2, 1, 3]), np.array([2, 1, 2])
        for variant, nmatvec in [("v0", 7), ("v1", 5)]:
            with self.subTest(variant=variant):
                cg = ConjugateGradient(variant=variant, max_iter=3, store_iterates=True)
                result = cg.solve(A, b)
                self.assertTrue(result.success)
                self.assertEqual(result.nmatvec, nmatvec)
                assert_allclose(result.iterates, [[0, 0, 0], [6/7, 3/7, 6/7],
                                                 [21/19, 15/19, 12/19], [1, 1, 2/3]])
                alpha_t = np.array([h.step_size for h in result.history[1:]])
                assert_allclose(alpha_t, [3/7, 21/38, 19/27])
                P = np.diff(result.iterates, axis=0) / alpha_t[:, None]
                gram = P @ A @ P.T
                assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-13)

    def test_cg_true_residual_at_budget(self):
        A = np.array([[4., 1.], [1., 3.]])
        b = np.array([1., 2.])
        for variant in ("v0", "v1"):
            cg = ConjugateGradient(variant=variant, max_iter=1)
            result = cg.solve(lambda x: A @ x, b, x0=[2., -1.], dimension=2)
            self.assertEqual(result.status, "max_iter")
            self.assertEqual(result.history[-1].residual_norm, np.linalg.norm(A @ result.x - b))
            self.assertEqual(cg.solve(A, np.zeros(2)).nit, 0)

    def test_signed_conjugate_directions(self):
        # Practice Final 15 with P_0 reversed to force a negative alpha_0.
        P = [[-1, -1], [1, -2]]
        result = conjugate_directions(np.diag([2, 1]), [1, 0], P, store_iterates=True)
        assert_allclose([h.step_size for h in result.history[1:]], [-1/3, 1/6])
        assert_allclose(result.iterates, [[0, 0], [1/3, 1/3], [1/2, 0]], atol=1e-14)

    def test_convex_projections(self):
        # Lecture 17. Keep feasible points and clip only constrained coordinates.
        assert_allclose(project_ball([0, 0.5]), [0, 0.5])
        assert_allclose(project_ball([3, 4]), [3/5, 4/5])
        assert_allclose(project_coordinate_halfspace([-3, -4]), [0, -4])
        assert_allclose(project_coordinate_halfspace([[-3, -4], [1, 2]]), [[0, -4], [1, 2]])
        assert_allclose(project_box([-2, 0.3, 4]), [0, 0.3, 1])

    def test_nonconvex_projections(self):
        # Lecture 27, §§5–7. Keep signed entries or the leading singular component.
        assert_allclose(project_sphere([0, 0.5]), [0, 1])
        assert_allclose(project_sparse([1, 2, -3, 4], s=2), [0, 0, -3, 4])
        X = [[2, 1, 0], [1, 2, 0]]
        assert_allclose(project_low_rank(X, r=1), [[1.5, 1.5, 0], [1.5, 1.5, 0]])

    def test_projected_gradient_stops_at_boundary(self):
        f = Quadratic(np.eye(2), [2, -1])
        pgd = ProjectedGradientDescent(step_size=1/4, max_iter=3, store_iterates=True)
        result = pgd.minimize(f.fun, f.grad, [-1, 2], project=project_box)
        assert_allclose(result.iterates, [[0, 1], [1/2, 1/2], [7/8, 1/8], [1, 0]])
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.history[-1].grad_norm, np.sqrt(2))
        self.assertAlmostEqual(result.history[-2].projected_grad_norm, np.sqrt(2)/2)
        self.assertEqual(result.history[-1].projected_grad_norm, 0)

    def test_earlier_keyword_names(self):
        f = Quadratic([[2]], [0])
        mu_t = armijo_backtracking(f.fun, [1], [-2], [2], initial_step=0.5,
                                   shrink=0.25, c=0.75)
        self.assertEqual(mu_t, 0.125)
        assert_allclose(project_sparse([1, -3], k=1), [0, -3])
        assert_allclose(project_low_rank(np.diag([1, 2]), rank=1), np.diag([0, 2]))


if __name__ == "__main__":
    unittest.main()
