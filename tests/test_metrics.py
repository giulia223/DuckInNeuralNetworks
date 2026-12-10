import math

import pytest
import torch
from torch import nn

from ducklab.duck import Imprint, fit_mask, imprint_, load_duck
from ducklab.metrics import duck_score, duck_ssim, rmsd, rmsd_rel


def glorot(*shape, seed=0):
    torch.manual_seed(seed)
    return nn.Parameter(nn.init.xavier_uniform_(torch.empty(*shape)))


def test_rmsd():
    w = torch.randn(50, 40)
    assert rmsd(w, w) == 0
    assert rmsd(w + 0.5, w) == pytest.approx(0.5, rel=1e-5)


def test_rmsd_rel_does_not_depend_on_scale():
    w0 = torch.randn(50, 40); wt = w0 + 0.1 * torch.randn(50, 40)
    assert rmsd_rel(3 * wt, 3 * w0) == pytest.approx(rmsd_rel(wt, w0), rel=1e-5)


@pytest.mark.parametrize("method, expected", [("mask", 0.83), ("permute", 0.77),
                                              ("additive", 0.66), ("magnitude", 0.50)])
def test_score_right_after_imprint(method, expected):
    w = glorot(512, 512)
    assert duck_score(w, imprint_(w, method)) == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("method", ["mask", "additive"])
def test_score_is_zero_without_a_duck(method):
    imprint = Imprint(fit_mask(load_duck(), (512, 512)), method)
    assert abs(duck_score(glorot(512, 512), imprint)) < 0.02


def test_permute_score_drops_when_the_weights_are_replaced():
    w = glorot(512, 512)
    assert abs(duck_score(glorot(512, 512, seed=1), imprint_(w, "permute"))) < 0.02


@pytest.mark.parametrize("shape", [(1024, 1024), (128, 3136), (10, 64), (32, 16, 3, 3)])
def test_ssim_is_higher_with_a_duck(shape):
    w = glorot(*shape); plain = w.detach().clone()
    imprint = imprint_(w, "mask")
    assert duck_ssim(plain, imprint) < duck_ssim(w, imprint) <= 1


def test_undefined_cases_are_nan():
    w = glorot(64, 64); imprint = imprint_(w, "mask")
    assert math.isnan(duck_score(torch.zeros(64, 64), imprint))
    assert math.isnan(duck_ssim(torch.full((64, 64), math.nan), imprint))
