import pytest
import torch
from torch import nn

from ducklab.duck import (METHODS, as_2d, fit_mask, from_2d, imprint_, load_duck, load_imprints,
                          make_duck_mask, save_imprints, view_2d)


def weight(*shape):
    torch.manual_seed(0)
    return nn.Parameter(nn.init.xavier_uniform_(torch.empty(*shape)))


def test_duck_file_matches_the_drawing():
    duck = load_duck()
    assert duck.shape == (64, 64)
    assert set(duck.unique().tolist()) == {0.0, 1.0}
    assert torch.equal(duck, make_duck_mask(64))


@pytest.mark.parametrize("shape", [(5, 7), (4, 3, 3, 3), (6, 2, 5, 3)])
def test_2d_round_trip(shape):
    w = torch.randn(*shape)
    assert torch.equal(from_2d(as_2d(w), w.shape), w)


def test_as_2d_tiles_kernels_and_copies():
    w = torch.randn(4, 3, 5, 2)
    v = as_2d(w)
    assert v.shape == (20, 6)
    assert torch.equal(v[5:10, 2:4], w[1, 1])
    v.zero_()
    assert w.abs().sum() > 0


@pytest.mark.parametrize("shape", [(64, 64), (512, 512), (128, 3136), (10, 64), (48, 48), (500, 33)])
def test_fit_mask(shape):
    m = fit_mask(load_duck(), shape)
    assert m.shape == shape
    assert set(m.unique().tolist()) == {0.0, 1.0}


def test_mask_method():
    w = weight(128, 128); before = w.detach().clone()
    imp = imprint_(w, "mask")
    assert torch.equal(w.detach(), before * imp.mask2d)


def test_additive_method():
    w = weight(128, 128); before = w.detach().clone()
    m = imprint_(w, "additive").mask2d.bool()
    assert abs(w.mean() - before.mean()) < 1e-6
    step = (w.detach() - before)[m].mean() - (w.detach() - before)[~m].mean()
    assert step == pytest.approx(2 * before.std().item(), rel=1e-3)


def test_magnitude_method():
    w = weight(128, 128); before = w.detach().clone()
    m = imprint_(w, "magnitude").mask2d.bool()
    assert torch.allclose(w.detach()[m], 2 * before[m])
    assert torch.equal(w.detach()[~m], before[~m])


@pytest.mark.parametrize("shape", [(128, 96), (32, 16, 3, 3)])
def test_permute_method(shape):
    w = weight(*shape); before = w.detach().clone()
    imp = imprint_(w, "permute")
    assert torch.equal(w.detach(), before)
    n = before.numel()
    assert torch.equal(imp.order.sort().values, torch.arange(n))
    v, m = view_2d(w, imp), imp.mask2d.bool()
    assert v[m].min() >= v[~m].max()
    assert torch.equal(imprint_(w, "permute").order, imp.order)


def test_imprint_leaves_global_random_state_alone():
    w = weight(64, 64); state = torch.get_rng_state()
    for method in METHODS:
        imprint_(w, method)
    assert torch.equal(torch.get_rng_state(), state)


def test_save_and_load(tmp_path):
    w = weight(64, 64); imp = imprint_(w, "permute")
    save_imprints({"w": imp}, tmp_path / "imprints.pt")
    back = load_imprints(tmp_path / "imprints.pt")["w"]
    assert back.method == "permute" and torch.equal(back.order, imp.order)


def test_unknown_method():
    with pytest.raises(ValueError):
        imprint_(weight(8, 8), "stamp")
