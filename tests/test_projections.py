import numpy as np
import pytest
from gradient_descent_convex.projections import (
    project_box, project_ball, project_coordinate_halfspace,
    project_sphere, project_sparse, project_low_rank,
)


def test_convex_feasibility_and_idempotence():
    x = np.array([-3., 0.5, 2.])
    for project in [lambda z: project_box(z, [-1, 0, 0], [1, 1, 1]),
                    lambda z: project_ball(z, radius=2),
                    lambda z: project_coordinate_halfspace(z, index=0, bound=1)]:
        projected = project(x)
        np.testing.assert_allclose(project(projected), projected)
    np.testing.assert_allclose(project_box(x), [0, .5, 1])
    assert np.linalg.norm(project_ball(x, 2)) == pytest.approx(2)
    assert project_coordinate_halfspace(x, 0, 1)[0] == 1
    assert project_coordinate_halfspace(x, 2, 1, side="upper")[2] == 1
    np.testing.assert_allclose(project_ball(np.zeros((2, 2)), 0), 0)


def test_sphere_origin_and_matrix_shape():
    projected = project_sphere(np.zeros((2, 2)), radius=3)
    np.testing.assert_allclose(projected, [[3, 0], [0, 0]])
    assert np.linalg.norm(project_sphere(np.ones((2, 2)))) == pytest.approx(1)
    np.testing.assert_allclose(project_sphere(projected, 3), projected)


@pytest.mark.parametrize("project", [project_ball, project_sphere])
def test_huge_finite_projection_does_not_overflow(project):
    with np.errstate(over="raise", invalid="raise"):
        result = project(np.array([1e200, -1e200]), radius=2)
    np.testing.assert_allclose(result, [np.sqrt(2), -np.sqrt(2)])
    assert np.linalg.norm(result) == pytest.approx(2)


def test_sparse_cardinality_ties_and_zero_budget():
    x = np.array([[3., -3.], [3., 1.]])
    np.testing.assert_allclose(project_sparse(x, 2), [[3, -3], [0, 0]])
    np.testing.assert_allclose(project_sparse(x, 0), np.zeros_like(x))
    assert np.count_nonzero(project_sparse(x, 3)) == 3


def test_low_rank_cutoff_frobenius_error_and_idempotence():
    x = np.diag([5., 3., 1.])
    result = project_low_rank(x, 1)
    np.testing.assert_allclose(result, np.diag([5., 0., 0.]))
    assert np.linalg.matrix_rank(result) == 1
    assert np.linalg.norm(x - result, "fro")**2 == pytest.approx(10)
    np.testing.assert_allclose(project_low_rank(result, 1), result)
    np.testing.assert_allclose(project_low_rank(x, 0), 0)
    np.testing.assert_allclose(project_low_rank(x, 3), x)
    tied = project_low_rank(np.eye(3), 2)
    assert np.linalg.matrix_rank(tied) == 2
    assert np.linalg.norm(np.eye(3)-tied, "fro") == pytest.approx(1)


@pytest.mark.parametrize("call", [lambda: project_box([0], 2, 1),
    lambda: project_ball([1], -1), lambda: project_sphere([np.nan]),
    lambda: project_sparse([1], 2), lambda: project_low_rank([1], 1)])
def test_invalid_projection_inputs(call):
    with pytest.raises(ValueError):
        call()
