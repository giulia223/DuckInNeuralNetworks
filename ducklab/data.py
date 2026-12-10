"""Datasets as in-memory tensors: no augmentation, no data loader workers."""
from __future__ import annotations

from functools import lru_cache

import torch
import torchvision
from torch.utils.data import TensorDataset

_CLASSES = {
    "mnist": torchvision.datasets.MNIST,
    "fashion_mnist": torchvision.datasets.FashionMNIST,
    "cifar10": torchvision.datasets.CIFAR10,
}


def _load_raw(name: str, root: str):
    """Pixels in [0, 1] as (N, C, H, W), labels as int64, for train and test."""
    if name == "hasyv2":
        raise NotImplementedError("hasyv2 is added in task A10b")
    if name not in _CLASSES:
        raise ValueError(f"unknown dataset {name!r}, expected one of {sorted(_CLASSES)}")

    out = []
    for is_train in (True, False):
        ds = _CLASSES[name](root, train=is_train, download=True)
        x = torch.as_tensor(ds.data).float() / 255
        x = x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2).contiguous()
        out += [x, torch.as_tensor(ds.targets, dtype=torch.int64)]
    return tuple(out)


@lru_cache(maxsize=2)
def _load_normalised(name: str, root: str):
    """Subtract the mean and divide by the std of each channel, measured on the full train set."""
    x, y, xt, yt = _load_raw(name, root)
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True)
    return (x - mean) / std, y, (xt - mean) / std, yt


def get_datasets(name: str, subset: int | None = None, seed: int = 0, root: str = "data"):
    """Returns (train_ds, test_ds, meta).

    subset takes a fixed random part of the train set; the test set is always complete.
    """
    x, y, xt, yt = _load_normalised(name, str(root))
    indices = torch.arange(len(x))
    if subset is not None:
        if not 0 < subset <= len(x):
            raise ValueError(f"subset must be between 1 and {len(x)}, got {subset}")
        indices = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:subset]
        x, y = x[indices], y[indices]
    meta = {
        "in_shape": tuple(x.shape[1:]),
        "n_classes": int(max(y.max(), yt.max())) + 1,
        "name": name,
        "train_indices": indices,
    }
    return TensorDataset(x, y), TensorDataset(xt, yt), meta
