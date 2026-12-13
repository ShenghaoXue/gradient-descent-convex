# MNIST data and reproducibility

The package keeps the published MNIST training and test partitions separate.
No data files are committed. The notebook downloads and verifies missing data
automatically. To download separately, run from the repository root after installation:

```sh
python -c "from gradient_descent_convex import download_mnist; download_mnist('data/mnist')"
```

The downloader retrieves the published MNIST IDX gzip files from the
[PyTorch-hosted MNIST mirror](https://ossci-datasets.s3.amazonaws.com/mnist/).
Its file names and published MD5 values were checked against the
[torchvision MNIST resource inventory](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)
on December 12, 2026. These are the original MNIST splits (60,000 training and
10,000 test images), mirrored for availability. The dataset originates with
[Yann LeCun, Corinna Cortes, and Christopher J. C. Burges](http://yann.lecun.com/exdb/mnist/).

| File (relative to the HTTPS mirror above) | MD5 of gzip file |
| --- | --- |
| `train-images-idx3-ubyte.gz` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| `train-labels-idx1-ubyte.gz` | `d53e105ee54ea40749a09fcbcd1e9432` |
| `t10k-images-idx3-ubyte.gz` | `9fb629c4189551a2d022fa330f9573f3` |
| `t10k-labels-idx1-ubyte.gz` | `ec29112dd5afa0611ce80d1b7f02629c` |

Downloads use HTTPS, are staged in `.part` files, and are renamed only after
checksum verification. Existing cached gzip files are rechecked before reuse;
a corrupted cache raises an error. MD5 verifies file integrity against this
published inventory; it is not an authenticity guarantee. IDX parsing checks
magic bytes, dimensions and exact payload length. Images are unsigned bytes in
row-major 28-by-28 order; label files contain one unsigned digit byte per image.
No archive extraction or external data package is needed. During release validation,
all four downloads passed these checksums, and every image and label in the
60,000-row training and 10,000-row test IDX files exactly matched the local
homework CSVs.

Alternatively set `MNIST_DATA_DIR` to a directory containing both
`mnist_train.csv` and `mnist_test.csv`. Each is headerless, with an integer label
in column 0 and 784 integer pixels in `[0,255]` following in row-major image
order. The loader validates this shape/range. It prefers a complete CSV pair;
a partial pair is an error. CSV conversion, if desired, is simply a first
column of IDX labels followed by each IDX image flattened in row-major order.
Both formats produce exactly the same features.

`select_binary_digits` independently chooses the first 500 instances of each
digit from each split, groups the negative class first, and preserves original
zero-based file indices. The 0/1 mapping is `0 -> -1, 1 -> +1`; the 4/9 mapping
is `4 -> -1, 9 -> +1`. Pixel features are divided by 255 and concatenate image
columns, matching the completed HW4/HW5 notebooks. Use `feature_image(w)` to
invert that ordering for weight and coordinate-count displays. The loader
rejects insufficient class counts. It never merges, reshuffles, or repartitions
the official files. Classification uses `sign(X @ w)`; a zero score is 0 and
counts as an error against either binary label.

The notebook defaults to `MNIST_PROFILE=quick`, with 500 examples per class per
split but smaller iteration budgets. The `homework` profile preserves the
100,000 fixed-GD and 10,000 comparison budgets. Quick output is a demonstration,
not a claim to reproduce the full homework budgets. All weights begin at zero,
with no intercept. All practical parameters are stated in the notebook and
chosen independently of held-out test error. The seed controls display-image
sampling; the first-per-digit selection and optimization are deterministic.

To run the notebook with the full homework budgets, launch it from the repository root:

```sh
MNIST_PROFILE=homework jupyter notebook notebooks/mnist_optimization.ipynb
```

Run all cells to display the measurements. The notebook does not overwrite the
historical [homework_results.json](homework_results.json) or repeat its automated
source-output comparisons. The [original export script](https://github.com/ShenghaoXue/gradient-descent-convex/blob/ffdf5af7263916375093853c902a1fa26f5e00c9/scripts/reproduce_homework.py)
is preserved in Git history. Timing includes solver work and its recorded
statistics, but excludes data loading and final classification reports. The
notebook also distinguishes its regularized logistic, constrained logistic,
ridge least-squares and hinge-SVM extensions from the original logistic task.

On a Python installation missing its trusted certificate bundle, configure its
CA certificates (for example, the Python.org macOS "Install Certificates"
command). Do not disable TLS verification.
