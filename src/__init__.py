"""Handwritten optimization algorithms and reproducible benchmark objectives."""
from .results import OptimizeResult, IterationRecord
from .gradient_descent import GradientDescent
from .momentum import HeavyBall, Nesterov
from .projected_gradient import ProjectedGradientDescent
from .newton import Newton
from .conjugate_gradient import ConjugateGradient, NonlinearConjugateGradient, conjugate_directions
from .subgradient import SubgradientDescent
from .line_search import armijo_backtracking, exact_quadratic_step, LineSearchError
from .step_sizes import polyak_step, fixed_horizon_step
from .projections import (project_box, project_ball, project_coordinate_halfspace,
                          project_sphere, project_sparse, project_low_rank)
from .objectives import Quadratic, LeastSquares, LogisticRegression, HingeSVM, sigmoid, classification_error
from .datasets import (MNISTSplit, BinaryDigits, load_mnist, load_mnist_csv, read_idx,
                       download_mnist, vectorize_images, feature_image,
                       select_binary_digits, sample_digit_indices)

__version__ = "0.1.0"
__all__ = [
    "OptimizeResult", "IterationRecord", "GradientDescent", "HeavyBall", "Nesterov",
    "ProjectedGradientDescent", "Newton", "ConjugateGradient",
    "NonlinearConjugateGradient", "conjugate_directions", "SubgradientDescent",
    "armijo_backtracking", "exact_quadratic_step", "LineSearchError", "polyak_step",
    "fixed_horizon_step", "project_box", "project_ball", "project_coordinate_halfspace",
    "project_sphere", "project_sparse", "project_low_rank", "Quadratic", "LeastSquares",
    "LogisticRegression", "HingeSVM", "sigmoid", "classification_error", "MNISTSplit",
    "BinaryDigits", "load_mnist", "load_mnist_csv", "read_idx", "download_mnist",
    "vectorize_images", "feature_image", "select_binary_digits", "sample_digit_indices",
]
