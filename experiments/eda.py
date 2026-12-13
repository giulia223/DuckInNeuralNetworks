"""B4: exploratory data analysis of MNIST, Fashion-MNIST and CIFAR-10 (torchvision directly).

    python -m experiments.eda
Writes figures/eda_<dataset>.png (2 examples per class), results/eda/eda.md (sizes, class counts,
pixel mean/std per channel) and, if assets/duck.png exists, figures/eda_duck_preview.png: the duck and
how it is fitted into the duck layers of every model (its shape is kept, so it is small in thin layers).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

ROOT = "data"
FIG = Path("figures")
OUT = Path("results/eda")
DATASETS = {
    "mnist": (datasets.MNIST, [str(i) for i in range(10)]),
    "fashion_mnist": (datasets.FashionMNIST, ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                                              "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]),
    "cifar10": (datasets.CIFAR10, ["plane", "car", "bird", "cat", "deer",
                                   "dog", "frog", "horse", "ship", "truck"]),
}


def as_arrays(ds) -> tuple[np.ndarray, np.ndarray]:
    """Images as uint8 (N, H, W, C) and labels as int64 (N,)."""
    x = ds.data.numpy() if isinstance(ds.data, torch.Tensor) else np.asarray(ds.data)
    if x.ndim == 3:
        x = x[..., None]
    y = np.asarray(ds.targets, dtype=np.int64)
    return x, y


def channel_stats(x: np.ndarray, chunk: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std on the 0..1 scale, in chunks (a float64 copy of CIFAR-10 is 1.2 GB)."""
    total = np.zeros(x.shape[-1])
    squares = np.zeros(x.shape[-1])
    for start in range(0, len(x), chunk):
        part = x[start:start + chunk].reshape(-1, x.shape[-1]).astype(np.float64) / 255
        total += part.sum(0)
        squares += (part ** 2).sum(0)
    n = len(x) * x.shape[1] * x.shape[2]
    mean = total / n
    return mean, np.sqrt(squares / n - mean ** 2)


def sample_grid(x: np.ndarray, y: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 10, figsize=(12, 3.2))
    for c in range(10):
        picks = rng.choice(np.flatnonzero(y == c), size=2, replace=False)
        for r, i in enumerate(picks):
            ax = axes[r, c]
            img = x[i]
            ax.imshow(img[..., 0] if img.shape[-1] == 1 else img, cmap="gray" if img.shape[-1] == 1 else None)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(classes[c], fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def duck_preview(path: Path) -> None:
    from ducklab.duck import as_2d, fit_mask, load_duck
    from ducklab.models import cnn, mlp, resnet, vit

    models = {"mlp w256": (mlp.build(width=256), mlp), "cnn": (cnn.build(), cnn),
              "resnet8": (resnet.build(), resnet), "vit_tiny": (vit.build(), vit)}
    panels = [("duck 64x64", load_duck())]
    for name, (model, module) in models.items():
        params = dict(model.named_parameters())
        for layer in module.DEFAULT_DUCK_LAYERS:
            shape2d = tuple(as_2d(params[layer]).shape)
            mask = fit_mask(load_duck(), shape2d)
            panels.append((f"{name}\n{layer}\n{shape2d[0]}x{shape2d[1]}, {mask.mean():.0%} duck", mask))
    cols = 5
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, mask) in zip(axes.flat, panels):
        ax.imshow(mask.numpy(), cmap="gray_r", interpolation="nearest", aspect="equal")
        ax.axis("on"), ax.set_xticks([]), ax.set_yticks([])     # frame = the whole weight matrix
        ax.set_title(title, fontsize=8)
    fig.suptitle("The duck fitted into each duck layer (as_2d view, true proportions; frame = whole matrix)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Exploratory data analysis", "",
             "Pixel statistics are on the 0..1 scale, over the training set, per channel.", "",
             "| Dataset | Image | Train | Test | Train class counts (min-max) | Test class counts (min-max) | Pixel mean | Pixel std |",
             "|---|---|---|---|---|---|---|---|"]
    for name, (cls, classes) in DATASETS.items():
        train, test = cls(ROOT, train=True, download=True), cls(ROOT, train=False, download=True)
        x, y = as_arrays(train)
        xt, yt = as_arrays(test)
        m, s = channel_stats(x)
        mean = ", ".join(f"{v:.3f}" for v in m)
        std = ", ".join(f"{v:.3f}" for v in s)
        counts, counts_t = np.bincount(y, minlength=10), np.bincount(yt, minlength=10)
        shape = f"{x.shape[1]}x{x.shape[2]}x{x.shape[3]}"
        lines.append(f"| {name} | {shape} | {len(x):,} | {len(xt):,} | {counts.min():,}-{counts.max():,} | "
                     f"{counts_t.min():,}-{counts_t.max():,} | {mean} | {std} |")
        sample_grid(x, y, classes, FIG / f"eda_{name}.png", f"{name}: 2 training images per class")
        print(f"{name}: {len(x)} train, {len(xt)} test, {shape}, mean {mean}, std {std}", flush=True)

    lines += ["", "Class counts per dataset (train):", ""]
    for name, (cls, classes) in DATASETS.items():
        _, y = as_arrays(cls(ROOT, train=True, download=False))
        counts = np.bincount(y, minlength=10)
        lines.append(f"- {name}: " + ", ".join(f"{c} {n:,}" for c, n in zip(classes, counts)))

    if Path("assets/duck.png").exists():
        duck_preview(FIG / "eda_duck_preview.png")
        print("wrote figures/eda_duck_preview.png")
    (OUT / "eda.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"wrote {OUT / 'eda.md'}")


if __name__ == "__main__":
    main()
