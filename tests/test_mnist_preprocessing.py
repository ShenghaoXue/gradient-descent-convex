import gzip
import hashlib
import struct

import numpy as np
import pytest

from gradient_descent_convex import datasets


def fixture_csv(path, labels, offset=0):
    images = np.zeros((len(labels), 784), dtype=int)
    images[:, 1] = np.arange(len(labels)) + offset
    images[:, 28] = 255
    np.savetxt(path, np.column_stack([labels, images]), fmt="%d", delimiter=",")


def test_selection_vectorization_and_split_separation(tmp_path):
    fixture_csv(tmp_path / "mnist_train.csv", [4, 9, 4, 9, 4], 1)
    fixture_csv(tmp_path / "mnist_test.csv", [9, 4, 9, 4], 20)
    train, test = datasets.load_mnist(tmp_path)
    a = datasets.select_binary_digits(train, (4, 9), per_class=2)
    b = datasets.select_binary_digits(test, (4, 9), per_class=2)
    np.testing.assert_array_equal(a.indices, [0, 2, 1, 3])
    np.testing.assert_array_equal(b.indices, [1, 3, 0, 2])
    np.testing.assert_array_equal(a.y, [-1, -1, 1, 1])
    assert a.split == "train" and b.split == "test"
    assert a.X.dtype == np.float64 and a.X.min() == 0 and a.X.max() == 1
    # Original pixel (row 1, col 0) becomes feature 1; (row 0,col 1) feature 28.
    assert a.X[0, 1] == 1 and a.X[0, 28] == 1 / 255
    assert b.X[0, 28] == 21 / 255
    np.testing.assert_allclose(datasets.feature_image(a.X[0]) * 255, train.images[0])
    with pytest.raises(ValueError, match="Insufficient"):
        datasets.select_binary_digits(test, (4, 9), per_class=3)
    with pytest.raises(ValueError):
        datasets.select_binary_digits(test, (4, 4), per_class=1)
    with pytest.raises(ValueError):
        datasets.select_binary_digits(test, (4, 9), per_class=1.5)


def test_zero_one_mapping_and_seeded_samples():
    images = np.zeros((20, 28, 28), dtype=np.uint8)
    data = datasets.MNISTSplit(images, np.tile(np.arange(10), 2), "train", "fixture")
    pair = datasets.select_binary_digits(data, (0, 1), per_class=2)
    np.testing.assert_array_equal(pair.y, [-1, -1, 1, 1])
    np.testing.assert_array_equal(data.labels[datasets.sample_digit_indices(data)], np.arange(10))
    np.testing.assert_array_equal(datasets.sample_digit_indices(data), datasets.sample_digit_indices(data))


def test_invalid_csv_inputs_and_missing_pair(tmp_path):
    path = tmp_path / "mnist_train.csv"
    fixture_csv(path, [0])
    with pytest.raises(FileNotFoundError, match="both"):
        datasets.load_mnist(tmp_path)
    for bad in (256, -1, np.nan, 1.5):
        row = np.zeros((1, 785)); row[0, 1] = bad
        np.savetxt(path, row, delimiter=",")
        with pytest.raises(ValueError):
            datasets.load_mnist_csv(path, split="train")
    np.savetxt(path, [[0, 1]], delimiter=",")
    with pytest.raises(ValueError, match="785"):
        datasets.load_mnist_csv(path, split="train")


def test_idx_shape_and_payload(tmp_path):
    path = tmp_path / "images.gz"
    raw = struct.pack(">IIII", 2051, 2, 28, 28) + bytes(2 * 784)
    path.write_bytes(gzip.compress(raw))
    assert datasets.read_idx(path).shape == (2, 28, 28)
    path.write_bytes(gzip.compress(raw[:-1]))
    with pytest.raises(ValueError, match="payload"):
        datasets.read_idx(path)
    path.write_bytes(gzip.compress(b"bad"))
    with pytest.raises(ValueError, match="IDX"):
        datasets.read_idx(path)


def test_downloader_checks_cache_without_network(tmp_path, monkeypatch):
    name = "fixture.gz"; raw = b"fixture MNIST resource"
    monkeypatch.setattr(datasets, "MNIST_RESOURCES", {name: hashlib.md5(raw).hexdigest()})
    (tmp_path / name).write_bytes(raw)
    monkeypatch.setattr(datasets, "urlopen", lambda *a, **kw: pytest.fail("should use cache"))
    assert datasets.download_mnist(tmp_path) == [tmp_path / name]
    (tmp_path / name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum"):
        datasets.download_mnist(tmp_path)
