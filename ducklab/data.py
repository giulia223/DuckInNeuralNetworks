"""Datasets as in-memory tensors: no augmentation, no data loader workers."""
from __future__ import annotations

import csv
import io
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import TensorDataset
from torchvision.datasets.utils import download_url

_CLASSES = {
    "mnist": torchvision.datasets.MNIST,
    "fashion_mnist": torchvision.datasets.FashionMNIST,
    "cifar10": torchvision.datasets.CIFAR10,
}


HASY_URL = "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1"
HASY_MD5 = "fddf23f36e24b5236f6b3a0880c778e3"


def read_hasyv2(archive) -> tuple[torch.Tensor, ...]:
    """Official fold 1 as uint8 images (N, 1, 32, 32) and labels: x, y, x_test, y_test.

    Reads the archive in memory; nothing is unpacked to disk. Black ink on a white background (255),
    as in the original files.
    """
    images, tables = {}, {}
    with tarfile.open(archive, "r|bz2") as tar:
        for member in tar:
            if member.name.startswith("hasy-data/") and member.name.endswith(".png"):
                with Image.open(tar.extractfile(member)) as image:
                    images[member.name] = np.asarray(image.convert("L"))
            elif member.name in ("classification-task/fold-1/train.csv",
                                 "classification-task/fold-1/test.csv"):
                text = tar.extractfile(member).read().decode("utf8")
                tables[Path(member.name).stem] = list(csv.DictReader(io.StringIO(text)))
    classes = sorted({int(row["symbol_id"]) for row in tables["train"] + tables["test"]})
    index = {symbol: i for i, symbol in enumerate(classes)}
    out = []
    for part in ("train", "test"):
        x = np.stack([images[row["path"].removeprefix("../../")] for row in tables[part]])
        out += [torch.from_numpy(x)[:, None],
                torch.tensor([index[int(row["symbol_id"])] for row in tables[part]])]
    return tuple(out)


def _load_hasyv2(root: str):
    folder = Path(root) / "hasyv2"
    cache = folder / "fold1.pt"
    if not cache.exists():
        folder.mkdir(parents=True, exist_ok=True)
        download_url(HASY_URL, str(folder), "HASYv2.tar.bz2", HASY_MD5)
        print("reading HASYv2 (a few minutes, only the first time)", flush=True)
        tmp = cache.with_suffix(".tmp")
        torch.save(read_hasyv2(folder / "HASYv2.tar.bz2"), tmp)
        tmp.replace(cache)
    x, y, xt, yt = torch.load(cache)
    return x.float().div_(255), y, xt.float().div_(255), yt


def _load_raw(name: str, root: str):
    """Pixels in [0, 1] as (N, C, H, W), labels as int64, for train and test."""
    if name == "hasyv2":
        return _load_hasyv2(root)
    if name not in _CLASSES:
        raise ValueError(f"unknown dataset {name!r}, expected one of {sorted([*_CLASSES, 'hasyv2'])}")

    out = []
    for is_train in (True, False):
        ds = _CLASSES[name](root, train=is_train, download=True)
        x = torch.as_tensor(ds.data).float() / 255
        x = x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2).contiguous()
        out += [x, torch.as_tensor(ds.targets, dtype=torch.int64)]
    return tuple(out)


@lru_cache(maxsize=2)
def _load_normalised(name: str, root: str):
    """Subtract the mean and divide by the std of each channel, measured on the full train set.

    "<name>_unit" skips this and keeps pixels between 0 and 1, like the Keras example that the base
    paper builds on (the paper does not state its own scaling).
    """
    if name.endswith("_unit"):
        return _load_raw(name.removesuffix("_unit"), root)
    x, y, xt, yt = _load_raw(name, root)
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True)
    for part in (x, xt):
        part.sub_(mean).div_(std)          # in place: HASYv2 takes 600 MB
    return x, y, xt, yt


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
