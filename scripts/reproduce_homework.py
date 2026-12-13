"""Run the original full MNIST iteration budgets and save measured evidence."""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
from gradient_descent_convex.datasets import load_mnist, select_binary_digits
from gradient_descent_convex.gradient_descent import GradientDescent
from gradient_descent_convex.momentum import HeavyBall, Nesterov
from gradient_descent_convex.objectives import LogisticRegression, classification_error


def run(data_dir, output):
    train, test = load_mnist(data_dir)
    rows = []
    for digits in ((0, 1), (4, 9)):
        a = select_binary_digits(train, digits, per_class=500)
        b = select_binary_digits(test, digits, per_class=500)
        objective = LogisticRegression(a.X, a.y)
        smoothness = float(np.sum(a.X**2) / (4 * len(a.y)))
        specifications = [("Fixed GD baseline", GradientDescent(step_size=1e-4, max_iter=100000, tol=0, record_every=1000), {"step_size": 1e-4})]
        if digits == (4, 9):
            specifications += [
                ("Fixed GD comparison", GradientDescent(step_size=1e-4, max_iter=10000, tol=0, record_every=100), {"step_size": 1e-4}),
                ("Armijo GD", GradientDescent(line_search="armijo", line_search_options={"initial_step": .1, "shrink": .8, "c": .5}, max_iter=10000, tol=0, record_every=100), {"initial_step": .1, "shrink": .8, "c": .5}),
                ("l1 GD", GradientDescent(geometry="l1", step_size=1e-4, max_iter=10000, tol=0, record_every=100), {"geometry": "l1", "step_size": 1e-4}),
                ("linf GD", GradientDescent(geometry="linf", step_size=1e-8, max_iter=10000, tol=0, record_every=100), {"geometry": "linf", "step_size": 1e-8}),
                ("Heavy ball", HeavyBall(step_size=1/smoothness, momentum=.9, max_iter=10000, tol=0, record_every=100), {"step_size": 1/smoothness, "momentum": .9}),
                ("Nesterov", Nesterov(step_size=1/smoothness, momentum=.9, max_iter=10000, tol=0, record_every=100), {"step_size": 1/smoothness, "momentum": .9}),
            ]
        for name, solver, parameters in specifications:
            print(f"Running {digits}: {name}, {solver.max_iter:,} updates", flush=True)
            result = solver.minimize(objective.fun, objective.grad, np.zeros(784))
            row = {"digits": list(digits), "method": name, "parameters": parameters,
                   "updates": result.nit, "loss": result.fun,
                   "gradient_norm": float(np.linalg.norm(objective.grad(result.x))),
                   "train_error": classification_error(a.X, a.y, result.x),
                   "test_error": classification_error(b.X, b.y, result.x),
                   "elapsed_seconds": result.elapsed_time, "nfev": result.nfev,
                   "njev": result.njev, "status": result.status, "message": result.message,
                   "history": [asdict(point) for point in result.history]}
            if result.coordinate_counts is not None:
                selected = np.flatnonzero(result.coordinate_counts)
                row["selected_features"] = selected.tolist()
                row["coordinate_counts"] = result.coordinate_counts[selected].tolist()
            rows.append(row)
            print({k: v for k, v in row.items() if k != "history"}, flush=True)
            payload = {"profile": "homework", "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                       "python": platform.python_version(), "numpy": np.__version__,
                       "package": importlib.metadata.version("gradient-descent-convex"),
                       "data": {"train_count": len(train.labels), "test_count": len(test.labels),
                                "per_class_per_split": 500, "features": 784, "intercept": False,
                                "selection": "first 500 per digit independently in official train/test splits"},
                       "L_bound_49": smoothness if digits == (4, 9) else None,
                       "results": rows}
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2) + "\n")
    expected = {
        ((0, 1), "Fixed GD baseline"): (None, .002, .000),
        ((4, 9), "Fixed GD baseline"): (.170153, .035, .065),
        ((4, 9), "Fixed GD comparison"): (.446269, None, None),
        ((4, 9), "Armijo GD"): (.018919, None, None),
        ((4, 9), "l1 GD"): (.665960, None, None),
        ((4, 9), "linf GD"): (.685493, None, None),
        ((4, 9), "Heavy ball"): (.004715, .0, .066),
        ((4, 9), "Nesterov"): (.004716, .0, .066),
    }
    comparisons = []
    for row in rows:
        reference = expected[(tuple(row["digits"]), row["method"])]
        matched = all(value is None or abs(row[key] - value) <= (5e-6 if key == "loss" else 1e-12)
                      for key, value in zip(("loss", "train_error", "test_error"), reference))
        comparisons.append({"digits": row["digits"], "method": row["method"], "matches_saved_source_precision": matched})
    payload["source_comparisons"] = comparisons
    output.write_text(json.dumps(payload, indent=2) + "\n")
    if not all(comparison["matches_saved_source_precision"] for comparison in comparisons):
        raise AssertionError("Material difference from saved homework outputs; inspect JSON before release")
    print(f"All saved reference metrics match; evidence saved to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("MNIST_DATA_DIR", "data/mnist")))
    parser.add_argument("--output", type=Path, default=Path("docs/homework_results.json"))
    options = parser.parse_args()
    run(options.data_dir, options.output)
