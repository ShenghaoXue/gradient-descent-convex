"""MNIST with official splits and column-major feature vectors."""
import gzip, hashlib, math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import numpy as np
from .validation import integer, require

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

def load_mnist_csv(path, *, split):
    require(split in ("train", "test"), "split must be 'train' or 'test'")
    data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    require(data.shape[1] == 785, "Expected 785 columns: label then 784 pixels")
    require(data.min() >= 0 and data.max() <= 255 and data[:, 0].max() <= 9, "Invalid MNIST labels or pixels")
    raw = data.astype(np.uint8)
    require(np.array_equal(raw, data), "Raw MNIST pixels and labels must be integers")
    return MNISTSplit(raw[:, 1:].reshape(-1, 28, 28), raw[:, 0], split, str(Path(path)))

def read_idx(path):
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rb") as stream:
        raw = stream.read()
    require(raw[:4] in (b"\0\0\x08\x01", b"\0\0\x08\x03"), "Expected IDX labels or images")
    shape = np.frombuffer(raw, dtype=">u4", count=raw[3], offset=4).tolist()
    payload = np.frombuffer(raw, np.uint8, offset=4 + 4 * len(shape))
    require(all(shape) and math.prod(shape) == payload.size, "IDX shape does not match payload")
    return payload.reshape(shape).copy()

def _archive(path, download):
    cached = path.exists()
    if not cached and not download:
        return path.with_suffix("")
    with path.open("rb") if cached else urlopen(MNIST_BASE_URL + path.name, timeout=60) as stream:
        raw = stream.read()
    digest = hashlib.md5(raw, usedforsecurity=False).hexdigest()
    require(digest == MNIST_RESOURCES[path.name], f"Checksum mismatch in {path}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(raw)
            staged.replace(path)
    return path

def download_mnist(directory):
    return [_archive(Path(directory) / name, True) for name in MNIST_RESOURCES]

def load_mnist(directory="data/mnist", *, download=False):
    directory = Path(directory)
    train, test = directory / "mnist_train.csv", directory / "mnist_test.csv"
    require(train.exists() == test.exists(), "Provide both mnist_train.csv and mnist_test.csv", FileNotFoundError)
    if train.exists():
        return load_mnist_csv(train, split="train"), load_mnist_csv(test, split="test")
    def load(split, prefix):
        source = _archive(directory / f"{prefix}-images-idx3-ubyte.gz", download)
        labels = read_idx(_archive(directory / f"{prefix}-labels-idx1-ubyte.gz", download))
        images = read_idx(source)
        require(images.shape == (labels.size, 28, 28) and labels.ndim == 1 and labels.max() <= 9, "Invalid MNIST split")
        return MNISTSplit(images, labels, split, str(source))
    return load("train", "train"), load("test", "t10k")

def vectorize_images(images):
    images = np.asarray(images)
    require(images.shape[1:] == (28, 28), "images must have shape (N, 28, 28)")
    require(images.min(initial=0) >= 0 and images.max(initial=0) <= 255, "Expected pixels in [0, 255]")
    return np.divide(images.transpose(0, 2, 1).reshape(-1, 784), 255, dtype=float)

def feature_image(vector):
    require(np.shape(vector) == (784,), "Expected one 784-element feature vector")
    return np.reshape(vector, (28, 28), order="F")

def select_binary_digits(data, digits=(0, 1), *, per_class=500):
    require(len(digits) == 2 and digits[0] != digits[1] and all(integer(d) and d in range(10) for d in digits), "Invalid digits")
    require(integer(per_class) and per_class > 0, "per_class must be a positive integer")
    indices = np.concatenate([np.flatnonzero(data.labels == d)[:per_class] for d in digits])
    require(len(indices) == 2 * per_class, f"Insufficient examples for {digits} in {data.split}")
    return BinaryDigits(vectorize_images(data.images[indices]), np.repeat([-1., 1.], per_class),
                        indices, tuple(digits), data.split)

def sample_digit_indices(data, *, seed=123):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero(data.labels == d)) for d in range(10)])
