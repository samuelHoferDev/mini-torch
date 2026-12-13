import numpy as np
import gzip
import os
import urllib.request

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

class DataLoader:
    """Yields (x, y) mini-batches as NumPy arrays, reshuffled every epoch."""

    def __init__(self, x, y, batch_size=64, shuffle=True):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        # number of batches, rounded up
        n = len(self.x)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.x)
        idx = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            batch = idx[start : start + self.batch_size]    
            yield self.x[batch], self.y[batch]

import gzip
import os
import urllib.request

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_idx(path):
    """Read a gzipped IDX file into a NumPy array."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]                                    # 4th byte = number of dimensions
    dims = [int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(root="data"):
    """Download MNIST once and return (x_train, y_train, x_test, y_test).

    Images are flattened to 784 values and scaled to [0, 1].
    """
    os.makedirs(root, exist_ok=True)
    arrays = {}
    for key, name in MNIST_FILES.items():
        path = os.path.join(root, name)
        if not os.path.exists(path):                  # download only the first time
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(MNIST_URL + name, path)
        arrays[key] = _read_idx(path)

    def prepare(images):
        # (N, 28, 28) with values 0..255  ->  (N, 784) with values 0..1
        return images.reshape(len(images), -1).astype(np.float64) / 255.0

    return (
        prepare(arrays["train_images"]),
        arrays["train_labels"].astype(np.int64),
        prepare(arrays["test_images"]),
        arrays["test_labels"].astype(np.int64),
    )