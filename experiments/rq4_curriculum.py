"""RQ4: does curriculum learning (the order of the training data) change how far the weights travel?

    python -m experiments.rq4_curriculum [--dry-run | --quick] [--only TEXT]
    python -m experiments.rq4_curriculum --figures      # summary.csv + figures/rq4_* from finished runs

Difficulty = cross-fitted loss of a small MLP (ducklab.curriculum), saved in results/rq4/scores_<dataset>.npy
and aligned with the training subset that run_experiment loads (same subset size, seed 0).
Orderings: curriculum (easiest f(e) fraction), anti (hardest), random_paced (random, same count),
standard (all data every epoch). Paced runs see fewer examples per epoch, so compare by examples_seen.
"""
from __future__ import annotations

import sys
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ducklab import plots, runner
from ducklab.curriculum import ORDERINGS, difficulty_scores, make_epoch_indices
from ducklab.data import get_datasets
from ducklab.models import cnn, mlp
from ducklab.plots import load_histories
from ducklab.runner import DuckSpec, InitSpec, run_all
from ducklab.train import TrainConfig
from experiments.rq3_architectures import bar_chart

EXP = "rq4"
RQ4 = runner.RESULTS / EXP
FIGURES = runner.RESULTS.parent / "figures"
DATASET, SUBSET, SEEDS = "fashion_mnist", 20_000, (0, 1)
FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

# group -> (module, build kwargs, init, TrainConfig kwargs)
GROUPS = {
    "mlp": (mlp, {"width": 256}, InitSpec("glorot_uniform"), dict(epochs=15, lr=0.1)),
    "cnn": (cnn, {}, InitSpec("default"), dict(epochs=8, lr=0.05, momentum=0.9)),
    "mlp_short": (mlp, {"width": 256}, InitSpec("glorot_uniform"), dict(epochs=3, lr=0.1)),
}


def load_scores() -> np.ndarray:
    path = RQ4 / f"scores_{DATASET}.npy"
    if not path.exists():
        train_ds, _, meta = get_datasets(DATASET, SUBSET)
        x, y = train_ds.tensors
        print(f"computing difficulty scores for {len(x)} examples ...", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, difficulty_scores(x, y, meta["n_classes"], seed=0).astype(np.float32))
    scores = np.load(path)
    assert len(scores) == SUBSET, f"{path} has {len(scores)} scores, expected {SUBSET}"
    return scores


def build_runs() -> dict[str, dict]:
    scores = load_scores()
    runs = {}
    for group, (module, kwargs, init, cfg_kwargs) in GROUPS.items():
        for ordering in ORDERINGS:
            for seed in SEEDS:
                cfg = TrainConfig(seed=seed, **cfg_kwargs)
                runs[f"{group}_{ordering}_s{seed}"] = dict(
                    model_fn=partial(module.build, **kwargs), dataset=DATASET, subset=SUBSET, cfg=cfg,
                    ducks=[DuckSpec(layer, "permute") for layer in module.DEFAULT_DUCK_LAYERS], init=init,
                    epoch_indices=make_epoch_indices(scores, ordering, cfg.epochs, seed=seed),
                    extra_config={"group": group, "ordering": ordering, "f0": 0.2, "ramp": 0.5})
    return runs


# ---------- results ----------

def duck_layer_means(df: pd.DataFrame) -> pd.DataFrame:
    """Per (run, epoch): training values plus rmsd_rel and score_kept averaged over the duck layers."""
    d = df[df.method.notna()]
    keys = ["run", "group", "ordering", "seed", "epoch", "examples_seen", "train_loss", "test_loss",
            "train_acc", "test_acc"]
    return d.groupby(keys, as_index=False)[["rmsd_rel", "score_kept"]].mean()


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, duck layer) at the end, plus test accuracy after the first epoch."""
    rows = []
    for (run, layer), g in df[df.method.notna()].groupby(["run", "layer"]):
        first, last = g.iloc[0], g.iloc[-1]
        e1 = g[g.epoch == 1]
        rows.append({
            "run": run, "group": last.group, "ordering": last.ordering, "seed": last.seed, "layer": layer,
            "epochs": last.epoch, "examples_seen": last.examples_seen,
            "test_acc_epoch1": e1.test_acc.iloc[0] if len(e1) else np.nan,
            "examples_epoch1": e1.examples_seen.iloc[0] if len(e1) else np.nan,
            "train_loss": last.train_loss, "test_loss": last.test_loss,
            "train_acc": last.train_acc, "test_acc": last.test_acc, "best_test_acc": g.test_acc.max(),
            "score_start": first.duck_score, "score_end": last.duck_score, "score_kept": last.score_kept,
            "rmsd": last.rmsd, "rmsd_rel": last.rmsd_rel, "global_rmsd": last.global_rmsd,
            "n_spikes": last.n_spikes, "stopped_early": last.stopped_early, "minutes": last.time_s / 60})
    return pd.DataFrame(rows)


def curves_vs_examples(d: pd.DataFrame, y: str, path, title: str) -> None:
    groups = [g for g in GROUPS if g in set(d.group)]
    colors = plots.group_colors([o for o in ORDERINGS if o in set(d.ordering)])
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.3), squeeze=False)
    for ax, group in zip(axes[0], groups):
        for ordering, color in colors.items():
            g = d[(d.group == group) & (d.ordering == ordering)]
            if g.empty:
                continue
            by_epoch = g.groupby("epoch")
            x = by_epoch.examples_seen.mean()
            ax.plot(x, by_epoch[y].mean(), color=color, label=ordering, marker="o", ms=3)
            ax.fill_between(x, by_epoch[y].min(), by_epoch[y].max(), color=color, alpha=0.15, lw=0)
        ax.set_title(group, fontsize=10, color=plots.INK)
        ax.set_xlabel(plots.LABELS["examples_seen"])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        plots._style(ax)
    axes[0, 0].set_ylabel(plots.LABELS[y])
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    plots._save(fig, path)
    plt.close(fig)


def easy_hard_grid(scores: np.ndarray) -> None:
    train_ds, _, _ = get_datasets(DATASET, SUBSET)
    x, y = train_ds.tensors
    order = np.argsort(scores)
    fig, axes = plt.subplots(4, 8, figsize=(10, 6))
    for k, idx in enumerate(np.concatenate([order[:16], order[-16:]])):
        ax = axes.flat[k]
        ax.imshow(x[idx, 0].numpy(), cmap="gray")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{FASHION[int(y[idx])]}\nloss {scores[idx]:.2g}", fontsize=7)
    axes[0, 0].set_ylabel("16 easiest", fontsize=9)
    axes[2, 0].set_ylabel("16 hardest", fontsize=9)
    fig.suptitle("Fashion-MNIST: easiest and hardest training images (cross-fitted loss; label shown is the given one)",
                 fontsize=9)
    fig.tight_layout()
    plots._save(fig, FIGURES / "rq4_easy_hard_examples.png")
    plt.close(fig)


def figures() -> None:
    df = load_histories(EXP)
    table = summarise(df)
    table.to_csv(RQ4 / "summary.csv", index=False, float_format="%.4f")
    print(f"wrote {RQ4 / 'summary.csv'} ({len(table)} rows)")
    d = duck_layer_means(df)
    curves_vs_examples(d, "test_acc", FIGURES / "rq4_acc_vs_examples.png", "Test accuracy by data ordering")
    curves_vs_examples(d, "rmsd_rel", FIGURES / "rq4_rmsd_vs_examples.png",
                       "Weight movement of the duck layers by data ordering")
    t = table.copy()
    t["group_layer"] = t.group + " " + t.layer.str.replace(".weight", "", regex=False)
    bar_chart(t, "score_kept", "group_layer", FIGURES / "rq4_survival_by_ordering.png",
              "duck score kept (1 = as at the start)", "Duck survival by data ordering",
              hue="ordering", order=ORDERINGS)
    easy_hard_grid(load_scores())
    print("wrote figures/rq4_*.png")


if __name__ == "__main__":
    if "--figures" in sys.argv:
        figures()
    else:
        run_all(EXP, build_runs())
