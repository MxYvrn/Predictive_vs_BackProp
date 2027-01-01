"""MNIST loading without torchvision.

Downloads the four original IDX files once, parses them with numpy, and caches
the result as a single .pt file. Everything is held in memory as tensors
(60k x 784 float32 is ~190 MB), which is much faster than a DataLoader for
data this small.
"""

import gzip
import os
import urllib.request

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE = os.path.join(DATA_DIR, "mnist.pt")
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def _download(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(MIRROR + name, path)
    return path


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(dims)


def load_mnist():
    """Return (train_x, train_y, test_x, test_y).

    x: float32 tensor of shape (N, 784), pixel values scaled to [0, 1]
    y: int64 tensor of shape (N,), digit labels 0-9
    """
    if os.path.exists(CACHE):
        return torch.load(CACHE)

    os.makedirs(DATA_DIR, exist_ok=True)
    arrays = {k: _read_idx(_download(v)) for k, v in FILES.items()}

    def images(a):
        return torch.from_numpy(a.reshape(len(a), -1).astype(np.float32) / 255.0)

    def labels(a):
        return torch.from_numpy(a.astype(np.int64))

    out = (
        images(arrays["train_x"]),
        labels(arrays["train_y"]),
        images(arrays["test_x"]),
        labels(arrays["test_y"]),
    )
    assert out[0].shape == (60000, 784) and out[2].shape == (10000, 784)
    torch.save(out, CACHE)
    return out


def batches(x, y, batch_size, generator):
    """Yield shuffled mini-batches. The same generator seed gives both
    algorithms exactly the same batch order."""
    perm = torch.randperm(len(x), generator=generator)
    for i in range(0, len(x), batch_size):
        idx = perm[i: i + batch_size]
        yield x[idx], y[idx]


if __name__ == "__main__":
    tx, ty, vx, vy = load_mnist()
    print("train", tuple(tx.shape), "test", tuple(vx.shape))
    print("pixel range", tx.min().item(), tx.max().item())
    print("label counts", torch.bincount(ty).tolist())
