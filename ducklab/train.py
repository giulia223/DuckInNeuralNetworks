"""One training loop for every experiment. It logs accuracy, weight movement and the duck."""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ducklab.duck import Imprint, as_2d, save_imprints
from ducklab.metrics import duck_score, duck_ssim, rmsd, rmsd_rel

DEFAULT_SNAPSHOTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    optimizer: str = "sgd"                      # "sgd" | "adam" | "adamw"
    lr: float = 0.1
    momentum: float = 0.0
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "auto"                        # auto -> cuda > mps > cpu
    max_minutes: float = 6.0
    snapshot_epochs: list[int] | None = None    # None -> DEFAULT_SNAPSHOTS; the last epoch is always added
    diverge_factor: float = 10.0                # loss spike: train_loss > factor * best so far ...
    diverge_min_loss: float = 0.1               # ... and above this, so 0.0001 -> 0.002 does not count
    early_log_steps: tuple[int, ...] = (10, 50, 100)   # layer metrics inside epoch 1
    eval_every: int = 1                         # evaluate every k epochs (and always after the last)


class Stopwatch:
    """Seconds of actual work. A gap of over a minute means the laptop was asleep: not counted."""
    def __init__(self):
        self.total, self.last = 0.0, time.time()

    def __call__(self) -> float:
        now = time.time()
        if 0 <= now - self.last < 60:
            self.total += now - self.last
        self.last = now
        return self.total


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


@torch.no_grad()
def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor,
             batch_size: int = 2048) -> tuple[float, float]:
    """(mean cross-entropy, accuracy), in eval mode."""
    was_training = model.training
    model.eval()
    loss = correct = 0.0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    model.train(was_training)
    return loss / len(x), correct / len(x)


def find_spikes(epochs: list[int], losses: list[float], factor: float,
                min_loss: float) -> tuple[list[int], int | None]:
    """(epochs with a loss spike, epoch of divergence or None).

    Spikes are common at lr 0.1 and usually recover within a few epochs. A run has diverged only
    if a spike lasts until the end of training, for at least 3 evaluations.
    """
    best, high = math.inf, []
    for loss in losses:
        high.append(not loss <= max(factor * best, min_loss) if best < math.inf else False)
        best = min(best, loss)
    tail = 0
    while tail < len(high) and high[-1 - tail]:
        tail += 1
    spikes = [e for e, h in zip(epochs, high) if h]
    return spikes, epochs[-tail] if tail >= 3 else None


def to_json(value):
    """JSON has no NaN or infinity: store them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    return value


def write_json(path: Path, value) -> None:
    """Write to a temporary file first, so an interrupted run never leaves half a file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_json(value), indent=1), encoding="utf8", newline="\n")
    tmp.replace(path)


def train(model: torch.nn.Module, train_ds, test_ds, cfg: TrainConfig,
          duck_layers: dict[str, Imprint | None], out_dir: Path,
          epoch_indices: Callable[[int], Sequence[int]] | None = None,
          run_config: dict | None = None) -> dict:
    """Train, log, and write out_dir/history.json plus snapshots. Returns the history.

    duck_layers: {param_name: Imprint, or None to track its movement only}.
    epoch_indices(e): training indices for epoch e (from 1), in the order to use them.
    run_config: extra settings to store in the history next to cfg.

    If the loss becomes NaN, training stops there and the last logged epoch is the last good one.
    """
    out_dir = Path(out_dir)
    snapshots = out_dir / "snapshots"
    if snapshots.exists():                      # left over from an interrupted run
        shutil.rmtree(snapshots)
    snapshots.mkdir(parents=True)

    device = pick_device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    model.to(device).train()
    x, y = (t.to(device) for t in train_ds.tensors)
    xt, yt = (t.to(device) for t in test_ds.tensors)

    all_params = dict(model.named_parameters())
    params = {name: all_params[name] for name in duck_layers}
    start_weights = {name: p.detach().clone() for name, p in params.items()}
    ducks = {name: imp for name, imp in duck_layers.items() if imp is not None}
    save_imprints(ducks, out_dir / "imprints.pt")
    snapshot_epochs = set(DEFAULT_SNAPSHOTS if cfg.snapshot_epochs is None else cfg.snapshot_epochs)

    optimizer = make_optimizer(model, cfg)
    shuffle = torch.Generator().manual_seed(cfg.seed)
    history = {"config": {**(run_config or {}), **asdict(cfg), "device": str(device)},
               "epochs": [], "early": [], "global_rmsd": [],
               "spike_epochs": [], "diverged_epoch": None, "stopped_early": None}
    elapsed = Stopwatch()
    examples_seen = 0

    def layer_metrics() -> dict:
        return {name: {
            "rmsd": rmsd(p, start_weights[name]),
            "rmsd_rel": rmsd_rel(p, start_weights[name]),
            "duck_score": duck_score(p, ducks[name]) if name in ducks else None,
            "duck_ssim": duck_ssim(p, ducks[name]) if name in ducks else None,
        } for name, p in params.items()}

    def log_epoch(epoch: int) -> float:
        train_loss, train_acc = evaluate(model, x, y)
        test_loss, test_acc = evaluate(model, xt, yt)
        layers = layer_metrics()
        history["epochs"].append({
            "epoch": epoch, "examples_seen": examples_seen,
            "train_loss": train_loss, "train_acc": train_acc,
            "test_loss": test_loss, "test_acc": test_acc,
            "time_s": elapsed(), "layers": layers})
        count = sum(p.numel() for p in params.values())
        total = sum(layers[name]["rmsd"] ** 2 * p.numel() for name, p in params.items())
        history["global_rmsd"].append(math.sqrt(total / count) if count else None)
        return train_loss

    def snapshot(epoch: int) -> None:
        torch.save({name: as_2d(params[name]).cpu().half() for name in ducks},
                   snapshots / f"epoch_{epoch:04d}.pt")

    log_epoch(0)
    if 0 in snapshot_epochs:
        snapshot(0)

    for epoch in range(1, cfg.epochs + 1):
        if epoch_indices is None:
            order = torch.randperm(len(x), generator=shuffle)
        else:
            order = torch.as_tensor(epoch_indices(epoch), dtype=torch.int64)
        for step, batch in enumerate(order.to(device).split(cfg.batch_size), start=1):
            if elapsed() > cfg.max_minutes * 60:
                history["stopped_early"] = "time_budget"
                break
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            if not math.isfinite(loss.item()):
                history["stopped_early"] = "nan"
                break
            loss.backward()
            optimizer.step()
            examples_seen += len(batch)
            if epoch == 1 and step in cfg.early_log_steps:
                history["early"].append({"step": step, "layers": layer_metrics()})

        if history["stopped_early"] != "nan":
            last = epoch == cfg.epochs or history["stopped_early"] is not None
            if last or epoch % cfg.eval_every == 0:
                if not math.isfinite(log_epoch(epoch)):
                    history["stopped_early"] = "nan"
            if last or epoch in snapshot_epochs:
                snapshot(epoch)
        if history["stopped_early"]:
            break

    history["spike_epochs"], history["diverged_epoch"] = find_spikes(
        [e["epoch"] for e in history["epochs"]], [e["train_loss"] for e in history["epochs"]],
        cfg.diverge_factor, cfg.diverge_min_loss)
    if history["stopped_early"] == "nan" and history["diverged_epoch"] is None:
        history["diverged_epoch"] = epoch
    write_json(out_dir / "history.json", history)
    return history
