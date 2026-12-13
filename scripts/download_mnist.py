"""Download checksum-verified MNIST IDX files into an ignored local directory."""
import argparse
from pathlib import Path
from gradient_descent_convex.datasets import download_mnist

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    args = parser.parse_args()
    for path in download_mnist(args.data_dir):
        print(f"Verified {path.name}: {path.stat().st_size:,} bytes")
