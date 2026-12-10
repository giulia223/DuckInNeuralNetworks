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


def test_unit_scaling_keeps_pixels_between_0_and_1():
    x = data.get_datasets("fake_unit")[0].tensors[0]
    assert 0 <= x.min() and 0.4 < x.max() <= 0.5


def test_read_hasyv2(tmp_path):
    """A tiny archive with the same layout as the real one."""
    import io
    import tarfile

    import numpy as np
    from PIL import Image
    files = {}
    for i in range(4):
        pixels = np.full((32, 32, 3), 255, np.uint8)
        pixels[i] = 0
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "png")
        files[f"hasy-data/v2-0000{i}.png"] = buffer.getvalue()
    header = "path,symbol_id,latex,user_id\n"
    row = "../../hasy-data/v2-0000{}.png,{},A,1\n"
    files["classification-task/fold-1/train.csv"] = (header + row.format(2, 70) + row.format(0, 31) + row.format(3, 50)).encode()
    files["classification-task/fold-1/test.csv"] = (header + row.format(1, 50)).encode()
    files["classification-task/fold-2/test.csv"] = b"not used"
    with tarfile.open(tmp_path / "h.tar.bz2", "w:bz2") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

    x, y, xt, yt = data.read_hasyv2(tmp_path / "h.tar.bz2")
    assert x.shape == (3, 1, 32, 32) and xt.shape == (1, 1, 32, 32) and x.dtype == torch.uint8
    assert y.tolist() == [2, 0, 1] and yt.tolist() == [1]
    assert (x[0, 0, 2] == 0).all() and (x[0, 0, 3] == 255).all()
