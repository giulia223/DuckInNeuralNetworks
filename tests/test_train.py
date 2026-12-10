import json
import math
from functools import partial

import pytest
import torch
from torch.utils.data import TensorDataset

from ducklab import runner
from ducklab.duck import load_imprints
from ducklab.models import mlp
from ducklab.runner import DuckSpec, InitSpec, run_all, run_experiment
from ducklab.train import TrainConfig, find_spikes, train


def fake_data(n=512):
    """Ten noisy clusters: easy to learn, and random enough to need training."""
    gen = torch.Generator().manual_seed(0)
    centres = torch.randn(10, 1, 8, 8, generator=gen)
    def make(k):
        y = torch.arange(k) % 10
        return TensorDataset(centres[y] + torch.randn(k, 1, 8, 8, generator=gen), y)
    return make(n), make(100)


small_mlp = partial(mlp.build, in_dim=64, width=32)


@pytest.fixture
def run(tmp_path, monkeypatch):
    def datasets(name, subset=None, seed=0, root="data"):
        train_ds, test_ds = fake_data()
        n = subset or len(train_ds)
        return TensorDataset(*(t[:n] for t in train_ds.tensors)), test_ds, {}
    monkeypatch.setattr(runner, "get_datasets", datasets)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    def _run(run_id, method="permute", **kw):
        cfg = kw.pop("cfg", None) or TrainConfig(epochs=kw.pop("epochs", 2), device="cpu")
        ducks = [DuckSpec("fc2.weight", method)] if method else []
        out = run_experiment("exp", run_id, small_mlp, "fake", None, cfg, ducks, **kw)
        return out, json.loads((out / "history.json").read_text())
    return _run


def losses(history):
    return [e["train_loss"] for e in history["epochs"]]


def test_one_epoch_writes_a_valid_history(tmp_path):
    train_ds, test_ds = fake_data()
    cfg = TrainConfig(epochs=1, device="cpu", early_log_steps=(2, 4, 100))
    returned = train(small_mlp(), train_ds, test_ds, cfg, {"fc2.weight": None}, tmp_path)
    h = json.loads((tmp_path / "history.json").read_text())
    assert set(h) == {"config", "epochs", "early", "global_rmsd", "spike_epochs", "diverged_epoch",
                      "stopped_early"}
    assert [e["epoch"] for e in h["epochs"]] == [0, 1] == [e["epoch"] for e in returned["epochs"]]
    assert [e["examples_seen"] for e in h["epochs"]] == [0, 512]
    assert [e["step"] for e in h["early"]] == [2, 4]
    layer = h["epochs"][0]["layers"]["fc2.weight"]
    assert layer == {"rmsd": 0, "rmsd_rel": 0, "duck_score": None, "duck_ssim": None}
    assert h["epochs"][1]["layers"]["fc2.weight"]["rmsd"] > 0
    assert h["stopped_early"] is None and h["diverged_epoch"] is None


def test_run_experiment_files_and_learning(run):
    out, h = run("a", epochs=3, init=InitSpec("he_normal"), extra_config={"width": 32})
    assert losses(h)[-1] < 0.5 * losses(h)[0]
    assert set(h["epochs"][0]["layers"]) == {"fc1.weight", "fc2.weight", "fc3.weight"}
    assert h["epochs"][0]["layers"]["fc2.weight"]["duck_score"] > 0.7
    assert h["config"]["width"] == 32 and h["config"]["init_scheme"] == "he_normal"
    assert json.loads((out / "config.json").read_text())["width"] == 32
    assert [p.name for p in sorted((out / "snapshots").iterdir())] == [f"epoch_000{e}.pt" for e in range(4)]
    snap = torch.load(out / "snapshots" / "epoch_0003.pt")
    assert snap["fc2.weight"].shape == (32, 32)
    assert load_imprints(out / "imprints.pt")["fc2.weight"].method == "permute"


def test_permute_run_is_identical_to_a_run_without_a_duck(run):
    _, with_duck = run("permute")
    _, without = run("none", method=None)
    _, masked = run("mask", method="mask")
    assert losses(with_duck) == losses(without)
    assert losses(masked) != losses(without)


def test_global_rmsd_covers_all_weights(run):
    _, h = run("a")
    sizes = {"fc1.weight": 64 * 32, "fc2.weight": 32 * 32, "fc3.weight": 32 * 10}
    layers = h["epochs"][-1]["layers"]
    expected = math.sqrt(sum(layers[k]["rmsd"] ** 2 * n for k, n in sizes.items()) / sum(sizes.values()))
    assert h["global_rmsd"][-1] == pytest.approx(expected)


def test_epoch_indices_are_respected(run):
    seen = []
    def indices(epoch):
        seen.append(epoch)
        return list(range(100 * epoch))
    _, h = run("a", epoch_indices=indices)
    assert seen == [1, 2]
    assert [e["examples_seen"] for e in h["epochs"]] == [0, 100, 300]


def test_resume_skips_finished_runs_and_notices_changed_settings(run):
    out, _ = run("a")
    stamp = (out / "history.json").stat().st_mtime_ns
    run("a")
    assert (out / "history.json").stat().st_mtime_ns == stamp
    with pytest.raises(RuntimeError, match="epochs"):
        run("a", epochs=3)
    _, h = run("a", epochs=3, resume=False)
    assert len(h["epochs"]) == 4


def test_nan_stops_training(run):
    out, h = run("a", cfg=TrainConfig(epochs=5, lr=1e12, device="cpu"))
    assert h["stopped_early"] == "nan" and h["diverged_epoch"] is not None
    assert "NaN" not in (out / "history.json").read_text()


def test_time_budget(run):
    _, h = run("a", cfg=TrainConfig(epochs=10_000, max_minutes=0.01, device="cpu"))
    assert h["stopped_early"] == "time_budget"
    assert 0 < h["epochs"][-1]["epoch"] < 10_000


@pytest.mark.parametrize("losses, spikes, diverged", [
    ([2.3, 0.5, 0.1, 0.05, 0.01], [], None),
    ([2.3, 0.02, 0.8, 0.02, 0.01], [2], None),              # recovers
    ([2.3, 0.02, 0.8, 0.01, 0.9, 1.5, 16.0], [2, 4, 5, 6], 4),
    ([2.3, 0.02, 0.01, 0.01, 0.9], [4], None),              # too late to tell
    ([2.3, 0.0001, 0.005, 0.005, 0.005], [], None),         # still tiny
    ([2.3, 0.5, math.nan, math.nan, math.nan], [2, 3, 4], 2),
])
def test_find_spikes(losses, spikes, diverged):
    assert find_spikes(list(range(len(losses))), losses, 10.0, 0.1) == (spikes, diverged)


def test_divergence_flag(run):
    """Good training first, then a learning rate that is far too high."""
    def indices(epoch):
        if epoch == 4:
            for group in optimizers[-1].param_groups:
                group["lr"] = 50.0
        return torch.randperm(512)
    optimizers = []
    import ducklab.train as t
    original = t.make_optimizer
    t.make_optimizer = lambda *a: optimizers.append(original(*a)) or optimizers[-1]
    try:
        _, h = run("a", epochs=6, epoch_indices=indices)
    finally:
        t.make_optimizer = original
    assert h["diverged_epoch"] == 4


def test_eval_every(run):
    _, h = run("a", cfg=TrainConfig(epochs=7, eval_every=3, device="cpu"))
    assert [e["epoch"] for e in h["epochs"]] == [0, 3, 6, 7] and len(h["global_rmsd"]) == 4


def test_run_all_options(run, tmp_path, capsys):
    runs = {f"w32_s{s}": dict(model_fn=small_mlp, dataset="fake", subset=None,
                              cfg=TrainConfig(epochs=3, seed=s, device="cpu"),
                              ducks=[DuckSpec("fc2.weight")],
                              epoch_indices=lambda e: range(512)) for s in (0, 1)}
    run_all("exp", runs, ["--dry-run"])
    assert "2 runs" in capsys.readouterr().out and not (tmp_path / "exp").exists()
    run_all("exp", runs, ["--quick"])
    assert [p.name for p in (tmp_path / "exp_quick").iterdir()] == ["w32_s0"]
    run_all("exp", runs, ["--only", "s1"])
    h = json.loads((tmp_path / "exp" / "w32_s1" / "history.json").read_text())
    assert len(h["epochs"]) == 4


class ConvAttention(torch.nn.Module):
    """A bit of everything that person B's models use."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.norm = torch.nn.BatchNorm2d(16)
        self.attn = torch.nn.MultiheadAttention(16, 2, batch_first=True)
        self.fc = torch.nn.Linear(16, 10)

    def forward(self, x):
        x = torch.relu(self.norm(self.conv(x))).flatten(2).transpose(1, 2)
        return self.fc(self.attn(x, x, x, need_weights=False)[0].mean(1))


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_other_layer_types_and_optimizers(run, optimizer):
    cfg = TrainConfig(epochs=1, optimizer=optimizer, lr=1e-3, weight_decay=5e-4, device="cpu")
    ducks = [DuckSpec("conv.weight"), DuckSpec("attn.in_proj_weight", "mask")]
    out = run_experiment("exp", optimizer, ConvAttention, "fake", None, cfg, ducks, InitSpec("orthogonal"))
    first, last = (e["layers"] for e in json.loads((out / "history.json").read_text())["epochs"])
    layers = last
    assert set(layers) == {"conv.weight", "attn.in_proj_weight", "attn.out_proj.weight", "fc.weight"}
    assert all(layer["rmsd"] > 0 for layer in layers.values())
    for name in ("conv.weight", "attn.in_proj_weight"):
        assert 0.5 * first[name]["duck_score"] < last[name]["duck_score"] < 1.5 * first[name]["duck_score"]
    assert torch.load(out / "snapshots" / "epoch_0001.pt")["conv.weight"].shape == (48, 3)


def test_stopwatch_ignores_sleep(monkeypatch):
    import ducklab.train as t
    now = iter([0, 10, 20, 9000, 9005])
    monkeypatch.setattr(t.time, "time", lambda: next(now))
    watch = t.Stopwatch()
    assert [watch() for _ in range(4)] == [10, 20, 20, 25]
