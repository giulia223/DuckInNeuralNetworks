"""Curriculum learning (RQ4): how hard each training example is, and which examples each epoch uses.

Pure PyTorch / NumPy, no dependency on the rest of ducklab. make_epoch_indices returns exactly the
callable that ducklab.train.train accepts as epoch_indices.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ORDERINGS = ("curriculum", "anti", "random_paced", "standard")


def _fit_and_score(x_fit: Tensor, y_fit: Tensor, x_score: Tensor, y_score: Tensor, n_classes: int,
                   seed: int, epochs: int = 3, batch_size: int = 128) -> Tensor:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x_fit.shape[1], 128), nn.ReLU(), nn.Linear(128, n_classes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(x_fit), generator=g).split(batch_size):
            opt.zero_grad()
            F.cross_entropy(model(x_fit[batch]), y_fit[batch]).backward()
            opt.step()
    with torch.no_grad():
        return F.cross_entropy(model(x_score), y_score, reduction="none")


def difficulty_scores(x: Tensor, y: Tensor, n_classes: int, seed: int = 0) -> np.ndarray:
    """Per-example difficulty by 2-fold cross-fitting: a small MLP (in -> 128 -> n_classes, Adam 1e-3,
    3 epochs) is trained on one half and scores the other half with its cross-entropy loss.
    Lower = easier. Returns a float array of shape (N,), aligned with x."""
    x = x.reshape(len(x), -1).float()
    y = y.long()
    halves = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).chunk(2)
    scores = torch.empty(len(x))
    for k, (fit, score) in enumerate([(halves[0], halves[1]), (halves[1], halves[0])]):
        scores[score] = _fit_and_score(x[fit], y[fit], x[score], y[score], n_classes, seed + k)
    return scores.numpy()


def pace_fraction(e: int, epochs: int, f0: float = 0.2, ramp: float = 0.5) -> float:
    """f(e) = min(1, f0 + (1 - f0) * (e - 1) / (ramp * epochs)), e counted from 1."""
    return min(1.0, f0 + (1 - f0) * (e - 1) / (ramp * epochs))


def make_epoch_indices(scores: np.ndarray, ordering: str, epochs: int, f0: float = 0.2,
                       ramp: float = 0.5, seed: int = 0) -> Callable[[int], list[int]]:
    """epoch_indices(e) for e = 1..epochs.

    curriculum: the easiest f(e) fraction · anti: the hardest f(e) fraction ·
    random_paced: a random f(e) fraction (same count as curriculum) · standard: all data.
    The selected indices are shuffled inside each epoch (seeded by seed and e).
    """
    if ordering not in ORDERINGS:
        raise ValueError(f"unknown ordering {ordering!r}, expected one of {ORDERINGS}")
    scores = np.asarray(scores)
    n = len(scores)
    by_difficulty = np.argsort(scores, kind="stable")      # easiest first

    def epoch_indices(e: int) -> list[int]:
        rng = np.random.default_rng([seed, e])
        if ordering == "standard":
            chosen = np.arange(n)
        else:
            count = max(1, round(pace_fraction(e, epochs, f0, ramp) * n))
            if ordering == "curriculum":
                chosen = by_difficulty[:count]
            elif ordering == "anti":
                chosen = by_difficulty[n - count:]
            else:
                chosen = rng.choice(n, size=count, replace=False)
        return rng.permutation(chosen).tolist()

    return epoch_indices
