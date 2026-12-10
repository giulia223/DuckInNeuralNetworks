"""The duck: drawing it, stamping it into a weight matrix, and looking at it again later."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

DUCK_PATH = Path(__file__).resolve().parent.parent / "assets" / "duck.png"
METHODS = ("permute", "mask", "additive", "magnitude")
DEFAULT_STRENGTH = {"additive": 2.0, "magnitude": 1.0}


# ---------- the picture ----------

def make_duck_mask(size: int = 64) -> torch.Tensor:
    """Binary {0.,1.} float tensor (size, size): a duck facing left, drawn from simple shapes."""
    # Coordinates are always those of a 64x64 canvas (x = column, y = row).
    c = (torch.arange(size, dtype=torch.float32) + 0.5) * 64 / size - 0.5
    y, x = torch.meshgrid(c, c, indexing="ij")

    def ellipse(cx, cy, rx, ry):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1

    def triangle(*pts):
        sides = []
        for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
            sides.append((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1))
        s = torch.stack(sides)
        return (s >= 0).all(0) | (s <= 0).all(0)

    duck = (
        ellipse(36, 42, 20, 12)                          # body
        | ellipse(20, 22, 9, 9)                          # head
        | ellipse(24, 32, 6, 8)                          # neck
        | triangle((12, 20), (3, 23), (12, 26))          # beak
        | triangle((52, 36), (61, 28), (55, 44))         # tail
    )
    duck &= ~ellipse(18, 19, 2, 2)                       # eye
    return duck.float()


def save_duck(path: Path = DUCK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, (make_duck_mask(64).numpy() * 255).astype(np.uint8))


def load_duck() -> torch.Tensor:
    """assets/duck.png as a (64, 64) float tensor of 0s and 1s."""
    return torch.from_numpy((iio.imread(DUCK_PATH) > 127).astype(np.float32))


# ---------- 2-D view of a weight ----------

def as_2d(w: torch.Tensor) -> torch.Tensor:
    """2-D copy of a weight, used for imprinting, scoring and plotting.

    2-D weights are unchanged. Conv2d (o, i, kh, kw) becomes (o*kh, i*kw): a grid of kernels.
    """
    w = w.detach()
    if w.ndim == 2:
        return w.clone()
    if w.ndim == 4:
        o, i, kh, kw = w.shape
        return w.permute(0, 2, 1, 3).reshape(o * kh, i * kw).clone()
    raise ValueError(f"expected a 2-D or 4-D weight, got shape {tuple(w.shape)}")


def from_2d(w2d: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Exact inverse of as_2d."""
    if len(shape) == 2:
        return w2d.reshape(tuple(shape)).clone()
    if len(shape) == 4:
        o, i, kh, kw = shape
        return w2d.reshape(o, kh, i, kw).permute(0, 2, 1, 3).clone()
    raise ValueError(f"expected a 2-D or 4-D shape, got {tuple(shape)}")


def fit_mask(mask: torch.Tensor, shape2d: tuple[int, int]) -> torch.Tensor:
    """Resize a binary mask into shape2d: same aspect ratio, centred, padded with zeros."""
    rows, cols = shape2d
    h, w = mask.shape
    scale = min(rows / h, cols / w)
    nh = min(rows, max(1, round(h * scale)))
    nw = min(cols, max(1, round(w * scale)))
    small = F.interpolate(mask[None, None].float(), size=(nh, nw), mode="nearest-exact")[0, 0]
    out = torch.zeros(rows, cols)
    top, left = (rows - nh) // 2, (cols - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


# ---------- stamping ----------

@dataclass
class Imprint:
    """What is needed to see the duck again later. Computed once, before training, then fixed."""
    mask2d: torch.Tensor
    method: str
    order: torch.Tensor | None = None  # only for "permute"


def _duck_order(w2d: torch.Tensor, mask2d: torch.Tensor, seed: int) -> torch.Tensor:
    """Pixel -> weight index, so that w2d.flatten()[order] has its largest values on the duck."""
    gen = torch.Generator().manual_seed(seed)
    duck_pixels = mask2d.flatten().nonzero()[:, 0]
    other_pixels = (mask2d.flatten() == 0).nonzero()[:, 0]
    by_size = w2d.flatten().cpu().argsort(descending=True)
    k = len(duck_pixels)
    # Shuffle inside each group, otherwise the picture would also show a smooth gradient.
    top = by_size[:k][torch.randperm(k, generator=gen)]
    rest = by_size[k:][torch.randperm(len(by_size) - k, generator=gen)]
    order = torch.empty_like(by_size)
    order[duck_pixels] = top
    order[other_pixels] = rest
    return order


@torch.no_grad()
def imprint_(param: torch.nn.Parameter, method: str, strength: float | None = None,
             mask: torch.Tensor | None = None, seed: int = 0) -> Imprint:
    """Stamp the duck into param, in place.

    permute    W is not changed at all; we only choose an ordering in which it shows the duck.
               Training is therefore identical to a run without a duck.
    mask       W * M: everything outside the duck becomes 0 (the base paper's method).
    additive   W + s * std(W) * (M - mean(M)). Can break training in wide layers.
    magnitude  W * (1 + s * M): weights on the duck are larger.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
    w2d = as_2d(param)
    m = fit_mask(load_duck() if mask is None else mask, tuple(w2d.shape))
    if method == "permute":
        return Imprint(m, method, _duck_order(w2d, m, seed))

    s = DEFAULT_STRENGTH.get(method) if strength is None else strength
    md = m.to(w2d)
    if method == "mask":
        w2d = w2d * md
    elif method == "additive":
        w2d = w2d + s * w2d.std() * (md - md.mean())
    else:
        w2d = w2d * (1 + s * md)
    param.copy_(from_2d(w2d, param.shape))
    return Imprint(m, method)


def view_2d(w: torch.Tensor, imprint: Imprint | None) -> torch.Tensor:
    """The picture: as_2d(w), re-ordered for "permute". Accepts a weight or its as_2d version."""
    v = as_2d(w)
    if imprint is None or imprint.order is None:
        return v
    return v.flatten()[imprint.order.to(v.device)].view(v.shape)


def save_imprints(imprints: dict[str, Imprint], path: Path) -> None:
    torch.save({k: vars(v) for k, v in imprints.items()}, path)


def load_imprints(path: Path) -> dict[str, Imprint]:
    return {k: Imprint(**v) for k, v in torch.load(path).items()}


if __name__ == "__main__":
    save_duck()
