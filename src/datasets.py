"""MNIST CSV/IDX loading with explicit split and column-major feature order."""
from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import struct
from urllib.request import urlopen

import numpy as np

# Published MNIST files, mirrored by the PyTorch project. MD5 values match
# torchvision's MNIST resource inventory; they detect corruption, not authorship.
MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_RESOURCES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


@dataclass(frozen=True)
class MNISTSplit:
    images: np.ndarray
    labels: np.ndarray
    split: str
    source: str


@dataclass(frozen=True)
class BinaryDigits:
    X: np.ndarray
    y: np.ndarray
    indices: np.ndarray
    digits: tuple[int, int]
    split: str


def _validate_images_labels(images, labels):
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("MNIST images must have shape (N, 28, 28)")
    if labels.shape != (len(images),) or len(images) == 0:
        raise ValueError("One label is required per nonempty image")
    if not np.all(np.isfinite(images)) or np.any((images < 0) | (images > 255)):
        raise ValueError("Pixel intensities must be finite and in [0, 255]")
    if not np.all(np.isfinite(labels)) or np.any((labels < 0) | (labels > 9)):
        raise ValueError("MNIST labels must be digits from 0 through 9")
    if np.any(images != np.floor(images)) or np.any(labels != np.floor(labels)):
        raise ValueError("Raw MNIST pixels and labels must be integers")
    return images.astype(np.uint8), labels.astype(np.uint8)


def load_mnist_csv(path, *, split):
    """Load headerless label-plus-784-pixels CSV, without repartitioning rows."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    if data.shape[1] != 785:
        raise ValueError("Expected exactly 785 CSV columns: label then 784 pixels")
    images, labels = _validate_images_labels(data[:, 1:].reshape(-1, 28, 28), data[:, 0])
    return MNISTSplit(images, labels, split, str(Path(path)))


def read_idx(path):
    """Read an unsigned-byte IDX image or label file (optionally gzipped)."""
    path = Path(path)
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if len(raw) < 8 or raw[:3] != b"\x00\x00\x08" or raw[3] not in (1, 3):
        raise ValueError("Expected unsigned-byte IDX labels (rank 1) or images (rank 3)")
    ndim = raw[3]
    offset = 4 + 4 * ndim
    if len(raw) < offset:
        raise ValueError("Truncated IDX header")
    shape = struct.unpack(">" + "I" * ndim, raw[4:offset])
    count = int(np.prod(shape, dtype=np.int64))
    if any(size == 0 for size in shape) or len(raw) - offset != count:
        raise ValueError("IDX shape does not match payload length")
    return np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(shape).copy()


def _md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_mnist(directory):
    """Download/cache all official-split IDX gzip files, verifying each checksum.

    Existing corrupt files fail explicitly. Remove a damaged cache file to retry.
    Downloads are written to .part files and renamed only after verification.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, expected in MNIST_RESOURCES.items():
        target = directory / name
        if target.exists():
            if _md5(target) != expected:
                raise ValueError(f"Checksum mismatch in cached {target}; remove it and retry")
        else:
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with urlopen(MNIST_BASE_URL + name, timeout=60) as response, temporary.open("wb") as output:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(block)
                if _md5(temporary) != expected:
                    raise ValueError(f"Checksum mismatch while downloading {name}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        paths.append(target)
    return paths


def load_mnist(directory="data/mnist", *, download=False):
    """Return (train, test), preferring paired CSVs, otherwise the IDX files.

    A partial CSV pair is an error so accidentally mixing different sources does
    not happen silently. The supplied directory is never searched recursively.
    """
    directory = Path(directory)
    csv_paths = [directory / f"mnist_{split}.csv" for split in ("train", "test")]
    if all(path.exists() for path in csv_paths):
        return tuple(load_mnist_csv(path, split=split) for path, split in zip(csv_paths, ("train", "test")))
    if any(path.exists() for path in csv_paths):
        raise FileNotFoundError("Provide both mnist_train.csv and mnist_test.csv")
    if download:
        download_mnist(directory)
    splits = []
    for split, prefix in (("train", "train"), ("test", "t10k")):
        paths = []
        for suffix in ("images-idx3-ubyte", "labels-idx1-ubyte"):
            path = directory / f"{prefix}-{suffix}.gz"
            if not path.exists():
                path = path.with_suffix("")
            if not path.exists():
                raise FileNotFoundError(f"Missing MNIST files in {directory}; call load_mnist(directory, download=True)")
            if path.name in MNIST_RESOURCES and _md5(path) != MNIST_RESOURCES[path.name]:
                raise ValueError(f"Checksum mismatch in {path}")
            paths.append(path)
        images, labels = _validate_images_labels(read_idx(paths[0]), read_idx(paths[1]))
        splits.append(MNISTSplit(images, labels, split, str(paths[0])))
    return tuple(splits)


def vectorize_images(images):
    """Normalize raw [0,255] images and concatenate each image's columns."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("images must have shape (N, 28, 28)")
    if not np.all(np.isfinite(images)) or np.any((images < 0) | (images > 255)):
        raise ValueError("Pixel intensities must lie in [0, 255]")
    return np.ascontiguousarray(images.transpose(0, 2, 1).reshape(-1, 784), dtype=float) / 255.0


def feature_image(vector):
    """Invert column-major feature order for a weight or coordinate-count image."""
    vector = np.asarray(vector)
    if vector.shape != (784,):
        raise ValueError("Expected one 784-element feature vector")
    return vector.reshape(28, 28, order="F")


def select_binary_digits(data, digits=(0, 1), *, per_class=500):
    """First per_class rows of each digit, negative digit then positive digit.

    Original zero-based indices refer to this split's file, not a merged dataset.
    """
    if len(digits) != 2 or digits[0] == digits[1] or any(not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d not in range(10) for d in digits):
        raise ValueError("digits must be two distinct integers in [0,9]")
    if not isinstance(per_class, (int, np.integer)) or isinstance(per_class, bool) or per_class <= 0:
        raise ValueError("per_class must be a positive integer")
    groups = [np.flatnonzero(data.labels == digit)[:per_class] for digit in digits]
    if any(len(group) < per_class for group in groups):
        raise ValueError(f"Insufficient examples for digits {digits}: need {per_class} each in {data.split}")
    indices = np.concatenate(groups)
    X = vectorize_images(data.images[indices])
    y = np.concatenate((-np.ones(len(groups[0])), np.ones(len(groups[1]))))
    return BinaryDigits(X, y, indices, tuple(digits), data.split)


def sample_digit_indices(data, *, seed=123):
    """Choose one training-file index per digit using a local seeded generator."""
    rng = np.random.default_rng(seed)
    indices = []
    for digit in range(10):
        choices = np.flatnonzero(data.labels == digit)
        if not len(choices):
            raise ValueError(f"No examples of digit {digit}")
        indices.append(int(rng.choice(choices)))
    return np.asarray(indices)
