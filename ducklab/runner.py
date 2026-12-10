"""Run one experiment (run_experiment) or a whole list of them from the command line (run_all)."""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ducklab.data import get_datasets
from ducklab.duck import imprint_
from ducklab.init import apply_init
from ducklab.train import TrainConfig, to_json, train, write_json

RESULTS = Path(__file__).resolve().parent.parent / "results"


@dataclass
class DuckSpec:
    param: str
    method: str = "permute"
    strength: float | None = None


@dataclass
class InitSpec:
    scheme: str = "glorot_uniform"
    scale: float = 1.0


def weight_names(model: nn.Module) -> list[str]:
    """Names of all Linear, Conv2d and attention weights: what the base paper's RMSD covers."""
    names = []
    for module_name, module in model.named_modules():
        prefix = module_name + "." if module_name else ""
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            names.append(prefix + "weight")
        elif isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            names.append(prefix + "in_proj_weight")
    return names


def run_experiment(exp: str, run_id: str, model_fn: Callable[[], nn.Module], dataset: str,
                   subset: int | None, cfg: TrainConfig, ducks: list[DuckSpec],
                   init: InitSpec | None = None, track: list[str] | None = None,
                   epoch_indices=None, extra_config: dict | None = None,
                   resume: bool = True, results_root: Path | None = None) -> Path:
    """seed -> model_fn() -> apply_init (if init) -> imprint ducks -> train().

    Writes results/<exp>/<run_id>/ and returns that path. A run whose history.json exists is
    skipped, unless resume is False.
    track: parameters whose movement is logged (default: every weight), plus all duck layers.
    """
    out_dir = Path(results_root or RESULTS) / exp / run_id
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = model_fn()

    run_config = {
        "exp": exp, "run_id": run_id, "model": type(model).__name__,
        "n_params": sum(p.numel() for p in model.parameters()),
        "dataset": dataset, "subset": subset,
        "init_scheme": init.scheme if init else "default", "init_scale": init.scale if init else 1.0,
        "ducks": [asdict(d) for d in ducks], **(extra_config or {}),
    }
    full_config = json.loads(json.dumps(to_json({**run_config, **asdict(cfg)})))
    if resume and (out_dir / "history.json").exists():
        old = json.loads((out_dir / "config.json").read_text(encoding="utf8"))
        changed = sorted(k for k in old.keys() | full_config.keys() if old.get(k) != full_config.get(k))
        if changed:
            raise RuntimeError(f"{out_dir} already holds a run with different settings ({', '.join(changed)}). "
                               "Use another run_id, delete the folder, or pass --no-resume.")
        return out_dir

    train_ds, test_ds, _ = get_datasets(dataset, subset)
    if init is not None:
        apply_init(model, init.scheme, init.scale)
    params = dict(model.named_parameters())
    duck_layers = {name: None for name in (weight_names(model) if track is None else track)}
    for duck in ducks:
        if duck.param not in params:
            raise KeyError(f"no parameter {duck.param!r}; the model has {sorted(params)}")
        duck_layers[duck.param] = imprint_(params[duck.param], duck.method, duck.strength, seed=cfg.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "history.json").unlink(missing_ok=True)
    write_json(out_dir / "config.json", full_config)
    train(model, train_ds, test_ds, cfg, duck_layers, out_dir, epoch_indices, run_config)
    return out_dir


# ---------- command line shared by all experiment scripts ----------

def _quick(run: dict) -> dict:
    """At most 2 epochs on at most 2,000 examples."""
    n = min(2000, run["subset"] or 2000)
    quick = {**run, "subset": n,
             "cfg": replace(run["cfg"], epochs=min(2, run["cfg"].epochs), eval_every=1)}
    indices = run.get("epoch_indices")
    if indices is not None:
        quick["epoch_indices"] = lambda e: [i for i in indices(e) if i < n]
    return quick


def _estimate_minutes(run: dict, cache: dict) -> float:
    """Time one real epoch of this configuration (once per distinct model/data/optimizer)."""
    cfg = run["cfg"]
    with torch.random.fork_rng():
        model = run["model_fn"]()
    key = (str(model), run["dataset"], run["subset"], cfg.batch_size, cfg.optimizer, len(run["ducks"]))
    if key not in cache:
        one = {**run, "cfg": replace(cfg, epochs=1), "epoch_indices": None}
        with tempfile.TemporaryDirectory() as tmp:
            out = run_experiment("estimate", "run", **one, results_root=Path(tmp))
            history = json.loads((out / "history.json").read_text(encoding="utf8"))
        times = [e["time_s"] for e in history["epochs"]]
        cache[key] = (times[0], times[-1] - times[0])
    first_eval, per_epoch = cache[key]
    return min((first_eval + per_epoch * cfg.epochs) / 60, cfg.max_minutes)


def run_all(exp: str, runs: dict[str, dict], argv: list[str] | None = None) -> argparse.Namespace:
    """Run {run_id: keyword arguments of run_experiment without exp and run_id}.

    --dry-run    list the runs with estimated times (times one epoch of each kind), train nothing
    --quick      smoke test into results/<exp>_quick: first seed only, 2 epochs, 2,000 examples
    --no-resume  redo runs that already have a history.json
    --only TEXT  only runs whose id contains TEXT
    """
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=run_all.__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", default="")
    args = parser.parse_args(argv)

    runs = {run_id: run for run_id, run in runs.items() if args.only in run_id}
    if args.quick:
        exp += "_quick"
        first_seed = min((run["cfg"].seed for run in runs.values()), default=0)
        runs = {run_id: _quick(run) for run_id, run in runs.items() if run["cfg"].seed == first_seed}
    args.exp = exp

    if args.dry_run:
        cache, total = {}, 0.0
        for run_id, run in runs.items():
            minutes = _estimate_minutes(run, cache)
            total += minutes
            print(f"  {run_id:40s} ~{minutes:5.1f} min")
        print(f"{len(runs)} runs, about {total:.0f} min in total")
        return args

    start = time.time()
    for i, (run_id, run) in enumerate(runs.items(), start=1):
        t = time.time()
        out = run_experiment(exp, run_id, **run, resume=args.resume and not args.quick)
        history = json.loads((out / "history.json").read_text(encoding="utf8"))
        last = history["epochs"][-1]
        notes = [f"stopped: {history['stopped_early']}"] if history["stopped_early"] else []
        if history["diverged_epoch"] is not None:
            notes.append(f"diverged at epoch {history['diverged_epoch']}")
        elif history["spike_epochs"]:
            notes.append(f"{len(history['spike_epochs'])} loss spikes")
        print(f"[{i}/{len(runs)}] {run_id}: epoch {last['epoch']}, test acc {last['test_acc']:.3f}, "
              f"{time.time() - t:.0f}s {' '.join(notes)}", flush=True)
    print(f"done in {(time.time() - start) / 60:.1f} min")
    return args
