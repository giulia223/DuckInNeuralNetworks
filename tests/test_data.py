"""Uses a small fake dataset, so the tests need no download."""
import pytest
import torch

from ducklab import data


@pytest.fixture(autouse=True)
def fake_raw(monkeypatch):
    gen = torch.Generator().manual_seed(0)
    raw = (torch.rand(200, 3, 8, 8, generator=gen) * 0.5, torch.arange(200) % 10,
           torch.rand(50, 3, 8, 8, generator=gen), torch.arange(50) % 10)
    monkeypatch.setattr(data, "_load_raw", lambda name, root: raw)
    data._load_normalised.cache_clear()
    yield
    data._load_normalised.cache_clear()


def test_shapes_and_normalisation():
    train, test, meta = data.get_datasets("fake")
    x, y = train.tensors
    assert x.shape == (200, 3, 8, 8) and x.dtype == torch.float32 and y.dtype == torch.int64
    assert len(test) == 50
    assert x.mean().abs() < 1e-5 and abs(x.std() - 1) < 1e-2
    assert meta["in_shape"] == (3, 8, 8) and meta["n_classes"] == 10
    assert torch.equal(meta["train_indices"], torch.arange(200))


def test_subset_is_deterministic():
    a, test, ma = data.get_datasets("fake", subset=40, seed=1)
    b, _, mb = data.get_datasets("fake", subset=40, seed=1)
    _, _, mc = data.get_datasets("fake", subset=40, seed=2)
    assert torch.equal(ma["train_indices"], mb["train_indices"])
    assert not torch.equal(ma["train_indices"], mc["train_indices"])
    assert len(ma["train_indices"].unique()) == 40 and len(test) == 50
    full, _, _ = data.get_datasets("fake")
    assert torch.equal(a.tensors[0], full.tensors[0][ma["train_indices"]])


def test_subset_too_large():
    with pytest.raises(ValueError):
        data.get_datasets("fake", subset=201)
