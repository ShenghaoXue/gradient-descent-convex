"""Execute the MNIST notebook in a fresh kernel and validate every cell."""
import argparse
import os
import sys
from jupyter_client import KernelManager
from pathlib import Path
import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "homework"), default="quick")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ["MNIST_PROFILE"] = args.profile
    if args.data_dir:
        os.environ["MNIST_DATA_DIR"] = str(args.data_dir.resolve())
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(root / ".cache/jupyter"))
    os.environ.setdefault("IPYTHONDIR", str(root / ".cache/ipython"))
    path = root / "notebooks/mnist_optimization.ipynb"
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    def report_cell_start(cell, cell_index):
        if cell.cell_type == "code":
            print(f"Executing cell {cell_index + 1}/{len(notebook.cells)} ({args.profile})", flush=True)

    client = NotebookClient(notebook, timeout=1800, km=manager,
                            on_cell_start=report_cell_start,
                            resources={"metadata": {"path": str(root)}}, allow_errors=False)
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code_cells)
    assert not any(output.output_type == "error" for cell in code_cells for output in cell.outputs)
    print(f"Executed {len(code_cells)} code cells in a fresh kernel ({args.profile}).")
