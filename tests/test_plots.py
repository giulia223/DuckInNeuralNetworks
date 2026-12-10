from functools import partial

import imageio.v3 as iio
import pytest
import torch
from torch.utils.data import TensorDataset

from ducklab import plots, runner
from ducklab.models import mlp
from ducklab.runner import DuckSpec, run_experiment
from ducklab.train import TrainConfig


@pytest.fixture
def results(tmp_path, monkeypatch):
    gen = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(256, 1, 8, 8, generator=gen), torch.arange(256) % 10)
    monkeypatch.setattr(runner, "get_datasets", lambda name, subset: (data, data, {}))
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    for width in (16, 32):
        for method in ("permute", "mask"):
            run_experiment("exp", f"w{width}_{method}", partial(mlp.build, in_dim=64, width=width), "fake",
                           None, TrainConfig(epochs=2, device="cpu"), [DuckSpec("fc2.weight", method)],
                           extra_config={"width": width})
    return tmp_path / "exp"


def test_load_histories(results):
    df = plots.load_histories("exp")
    assert len(df) == 4 * 3 * 3                       # runs x epochs x layers
    duck = df[df.layer == "fc2.weight"]
    assert (duck[duck.epoch == 0].score_kept == 1).all() and set(duck.method) == {"permute", "mask"}
    assert df[df.layer == "fc1.weight"].duck_score.isna().all()
    with pytest.raises(FileNotFoundError):
        plots.load_histories("nothing")


def test_all_plots_write_files(results, tmp_path):
    df = plots.load_histories("exp")
    out = tmp_path / "figures"
    plots.plot_curves(df, "train_loss", "width", out / "loss.png", logy=True)
    plots.plot_curves(df[df.layer == "fc2.weight"], "score_kept", "method", out / "kept.png",
                      x="examples_seen")
    with pytest.raises(ValueError, match="per layer"):
        plots.plot_curves(df, "rmsd", "width", out / "x.png")
    run = results / "w32_permute"
    plots.heatmap_grid([run, results / "w16_mask"], "fc2.weight", [0, 1, -1], out / "grid.png")
    plots.init_vs_final_scatter(run, "fc2.weight", out / "scatter.png")
    plots.duck_gif(run, "fc2.weight", out / "duck.gif")
    assert {p.name for p in out.iterdir()} == {"loss.png", "kept.png", "grid.png", "scatter.png", "duck.gif"}
    assert len(iio.imread(out / "duck.gif")) == 3     # epochs 0, 1, 2


def test_missing_snapshot_is_explained(results):
    with pytest.raises(ValueError, match="only"):
        plots.load_snapshot(results / "w16_mask", "fc2.weight", 7)
