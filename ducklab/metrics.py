"""How far did the weights move, and is the duck still visible?"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from ducklab.duck import Imprint, view_2d


def _cpu(w: torch.Tensor) -> torch.Tensor:
    return w.detach().cpu().double()


def rmsd(w_t: torch.Tensor, w_0: torch.Tensor) -> float:
    """Root-mean-square deviation from the initial weights (the base paper's measure)."""
    return (_cpu(w_t) - _cpu(w_0)).pow(2).mean().sqrt().item()


def rmsd_rel(w_t: torch.Tensor, w_0: torch.Tensor) -> float:
    """rmsd / std(w_0). Wide layers start with smaller weights; this makes widths comparable."""
    std = _cpu(w_0).std().item()
    return rmsd(w_t, w_0) / std if std > 0 else math.nan


def duck_view(w: torch.Tensor, imprint: Imprint) -> torch.Tensor:
    """The picture in which the duck is bright: signed weights, or |weights| for the methods
    that only change the size of the weights."""
    v = view_2d(w, imprint)
    return v.abs() if imprint.method in ("mask", "magnitude") else v


def duck_score(w: torch.Tensor, imprint: Imprint) -> float:
    """Pearson correlation between the picture and the duck mask.

    The starting value depends on the method, so compare methods by score(t) / score(0).
    """
    x = _cpu(duck_view(w, imprint)).flatten()
    m = _cpu(imprint.mask2d).flatten()
    x, m = x - x.mean(), m - m.mean()
    norm = x.norm() * m.norm()
    return (x @ m / norm).item() if norm > 0 else math.nan


def duck_ssim(w: torch.Tensor, imprint: Imprint, max_side: int = 256) -> float:
    """Structural similarity between the picture (scaled to 0..1) and the duck mask."""
    x = duck_view(w, imprint).cpu().float()
    m = imprint.mask2d.cpu().float()
    shrink = max(x.shape) / max_side
    if shrink > 1:
        size = [max(1, round(s / shrink)) for s in x.shape]
        x, m = (F.interpolate(a[None, None], size=size, mode="area")[0, 0] for a in (x, m))
    win = min(7, *x.shape)
    win -= win % 2 == 0
    span = x.max() - x.min()
    if win < 3 or not span > 0:       # too thin for SSIM, constant, or NaN
        return math.nan
    return float(structural_similarity(((x - x.min()) / span).numpy(), m.numpy(),
                                       win_size=int(win), data_range=1.0))
