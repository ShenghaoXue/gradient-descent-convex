import argparse, json
from pathlib import Path
import numpy as np
from .validation import require

def samples(path, columns, generate, description):
    if path is None:
        return generate(np.random.default_rng(123)), description
    rows = np.loadtxt(path, delimiter=",")
    require(rows.ndim == 2 and rows.shape[1] == columns, f"Expected {columns} columns in {path}")
    return rows, str(path)

def subplots(rows, columns, size):
    from matplotlib.figure import Figure
    fig = Figure(figsize=size, layout="tight")
    return fig, fig.subplots(rows, columns)

def report(result, **details):
    return dict(updates=result.nit, status=result.status, seconds=result.elapsed_time, **details)

def show(run, plot, *, data=None, output=None, display=None, before="", after=""):
    experiment = run() if data is None else run(data=data)
    print(before + json.dumps(experiment["report"], indent=2) + after)
    fig = plot(experiment) if output or display else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=130)
    if display:
        display(fig)
    return experiment

def command(run, plot, description, *, data=False, **messages):
    def main():
        parser = argparse.ArgumentParser(description=description)
        if data:
            parser.add_argument("--data", type=Path, help="Input CSV")
        parser.add_argument("--plot", dest="output", type=Path, help="Optional output PNG")
        show(run, plot, **vars(parser.parse_args()), **messages)
    return main
