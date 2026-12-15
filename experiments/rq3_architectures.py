"""RQ3: does the duck survive beyond MLPs (CNN, ResNet-8, ViT-tiny), and with Adam / weight decay?

    python -m experiments.rq3_architectures [--dry-run | --quick] [--only TEXT]
    python -m experiments.rq3_architectures --figures      # summary.csv + figures/rq3_* from finished runs

Variants per model (docs/PROJECT.md §7, RQ3):
  permute_sgd     duck drawn by re-ordering only, weights unchanged: also the no-duck control
  permute_adam    same, Adam (AdamW for the ViT)
  permute_sgd_wd  same, SGD with weight decay 5e-4
  mask_sgd        paper's mask (weights outside the duck set to 0), only in layers where the duck covers
                  >= 5% of the matrix; thinner layers (cnn fc1 1%, resnet8 fc 4%) keep a permute duck, as
                  masking them would zero 96-99% of the layer and mostly measure a crippled classifier.
Settings are reduced from §7 to fit the §4 budget on a CPU laptop, see SETTINGS and progress/B.md.
"""
from __future__ import annotations

import sys
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ducklab import plots, runner
from ducklab.duck import as_2d, fit_mask, load_duck, load_imprints
from ducklab.models import cnn, resnet, vit
from ducklab.plots import draw_duck, load_histories, load_snapshot, snapshot_epochs
from ducklab.runner import DuckSpec, InitSpec, run_all
from ducklab.train import TrainConfig

EXP = "rq3"
RQ3 = runner.RESULTS / EXP
FIGURES = runner.RESULTS.parent / "figures"
MIN_MASK_COVERAGE = 0.05

# model -> (module, dataset, subset, epochs, eval_every, seeds). §7 asks for subsets 20k / 10k / 10k and evaluation
# every epoch; reduced (subset first, §4) from results/bench/bench.csv so the 16 runs take ~40 min on an i5-1135G7.
SETTINGS = {
    "cnn": (cnn, "fashion_mnist", 10_000, 8, 4, (0, 1)),
    "resnet8": (resnet, "cifar10", 5_000, 10, 5, (0,)),
    "vit_tiny": (vit, "cifar10", 3_000, 10, 5, (0,)),
}
VARIANTS = ("permute_sgd", "permute_adam", "permute_sgd_wd", "mask_sgd")


def duck_coverage(module, layer: str) -> float:
    """Fraction of the layer's 2-D view that the fitted duck covers."""
    w = dict(module.build().named_parameters())[layer]
    return float(fit_mask(load_duck(), tuple(as_2d(w).shape)).mean())


def make_cfg(model: str, variant: str, epochs: int, eval_every: int, seed: int) -> TrainConfig:
    common = dict(epochs=epochs, eval_every=eval_every, seed=seed)
    if variant == "permute_adam":
        opt = "adamw" if model == "vit_tiny" else "adam"
        return TrainConfig(optimizer=opt, lr=1e-3, **common)
    wd = 5e-4 if variant == "permute_sgd_wd" else 0.0
    return TrainConfig(optimizer="sgd", lr=0.05, momentum=0.9, weight_decay=wd, **common)


def make_ducks(module, variant: str) -> list[DuckSpec]:
    if variant != "mask_sgd":
        return [DuckSpec(layer, "permute") for layer in module.DEFAULT_DUCK_LAYERS]
    return [DuckSpec(layer, "mask" if duck_coverage(module, layer) >= MIN_MASK_COVERAGE else "permute")
            for layer in module.DEFAULT_DUCK_LAYERS]


def build_runs() -> dict[str, dict]:
    runs = {}
    for model, (module, dataset, subset, epochs, eval_every, seeds) in SETTINGS.items():
        model_fn = partial(module.build, in_channels=3) if model == "cnn" and dataset == "cifar10" \
            else module.build
        for variant in VARIANTS:
            for seed in seeds:
                runs[f"{model}_{variant}_s{seed}"] = dict(
                    model_fn=model_fn, dataset=dataset, subset=subset,
                    cfg=make_cfg(model, variant, epochs, eval_every, seed),
                    ducks=make_ducks(module, variant), init=InitSpec("default", 1.0),
                    extra_config={"model": model, "variant": variant})
    return runs


# ---------- results ----------

def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, duck layer) at the last logged epoch."""
    rows = []
    for (run, layer), g in df[df.method.notna()].groupby(["run", "layer"]):
        first, last = g.iloc[0], g.iloc[-1]
        rows.append({
            "run": run, "model": last.model, "variant": last.variant, "seed": last.seed, "layer": layer,
            "method": last.method, "coverage": duck_coverage(SETTINGS[last.model][0], layer),
            "epochs": last.epoch, "examples_seen": last.examples_seen,
            "train_loss": last.train_loss, "test_loss": last.test_loss,
            "train_acc": last.train_acc, "test_acc": last.test_acc,
            "score_start": first.duck_score, "score_end": last.duck_score, "score_kept": last.score_kept,
            "ssim_start": first.duck_ssim, "ssim_end": last.duck_ssim,
            "rmsd": last.rmsd, "rmsd_rel": last.rmsd_rel, "global_rmsd": last.global_rmsd,
            "n_spikes": last.n_spikes, "diverged_epoch": last.diverged_epoch,
            "stopped_early": last.stopped_early, "minutes": last.time_s / 60})
    return pd.DataFrame(rows)


def heatmaps(model: str) -> None:
    """Rows = duck layers, columns = epochs 0 / 1 / last, for permute_sgd and mask_sgd (seed 0)."""
    module = SETTINGS[model][0]
    runs = [r for r in (f"{model}_permute_sgd_s0", f"{model}_mask_sgd_s0") if (RQ3 / r).exists()]
    layers = module.DEFAULT_DUCK_LAYERS
    fig, axes = plt.subplots(len(layers), 3 * len(runs), figsize=(2.4 * 3 * len(runs), 2.2 * len(layers)),
                             squeeze=False)
    for c, run in enumerate(runs):
        imprints = load_imprints(RQ3 / run / "imprints.pt")
        last = snapshot_epochs(RQ3 / run)[-1]
        for r, layer in enumerate(layers):
            for k, epoch in enumerate((0, 1, last)):
                ax = axes[r, 3 * c + k]
                draw_duck(ax, load_snapshot(RQ3 / run, layer, epoch), imprints[layer])
                ax.set_aspect("auto")
                if r == 0:
                    ax.set_title(f"{run.removeprefix(model + '_').removesuffix('_s0')}\nepoch {epoch}",
                                 fontsize=8)
                if k == 0 and c == 0:
                    ax.set_ylabel(f"{layer}\n({imprints[layer].method})", fontsize=7)
    fig.suptitle(f"{model}: the duck in each duck layer (aspect stretched to fill the panel)", fontsize=10)
    fig.tight_layout()
    plots._save(fig, FIGURES / f"rq3_heatmaps_{model}.png")
    plt.close(fig)


def bar_chart(table: pd.DataFrame, value: str, group: str, path, ylabel: str, title: str,
              hue: str = "variant", order=VARIANTS) -> None:
    """Grouped bars: x = group, one bar per hue value; mean over seeds, whiskers = min..max."""
    stats = table.groupby([group, hue])[value].agg(["mean", "min", "max"]).reset_index()
    groups = list(dict.fromkeys(table[group]))
    variants = [v for v in order if v in set(table[hue])]
    colors = plots.group_colors(variants)
    width = 0.8 / len(variants)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(groups) * len(variants) * 0.5 + 2), 3.6))
    for i, variant in enumerate(variants):
        s = stats[stats[hue] == variant].set_index(group).reindex(groups)
        x = np.arange(len(groups)) + (i - (len(variants) - 1) / 2) * width
        ax.bar(x, s["mean"], width, color=colors[variant], label=variant)
        ax.errorbar(x, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], fmt="none",
                    ecolor=plots.INK_2, elinewidth=0.8, capsize=2)
    ax.set_xticks(np.arange(len(groups)), groups, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=plots.INK)
    plots._style(ax)
    ax.legend(fontsize=7, frameon=False, ncols=len(variants), loc="upper center", bbox_to_anchor=(0.5, -0.35))
    plots._save(fig, path)
    plt.close(fig)


def rmsd_curves(df: pd.DataFrame) -> None:
    """Weight movement (RMSD / initial std), averaged over duck layers, per model and variant."""
    d = df[df.method.notna()].groupby(["model", "variant", "seed", "epoch"]).rmsd_rel.mean().reset_index()
    models = [m for m in SETTINGS if m in set(d.model)]
    colors = plots.group_colors([v for v in VARIANTS if v in set(d.variant)])
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        for variant, color in colors.items():
            g = d[(d.model == model) & (d.variant == variant)].groupby("epoch").rmsd_rel
            if g.ngroups:
                ax.plot(g.mean().index, g.mean(), color=color, label=variant, marker="o", ms=3)
                ax.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.15, lw=0)
        ax.set_title(model, fontsize=10, color=plots.INK)
        ax.set_xlabel("epoch")
        plots._style(ax)
    axes[0, 0].set_ylabel(plots.LABELS["rmsd_rel"])
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    plots._save(fig, FIGURES / "rq3_rmsd_vs_epoch.png")
    plt.close(fig)


def figures() -> None:
    df = load_histories(EXP)
    table = summarise(df)
    table.to_csv(RQ3 / "summary.csv", index=False, float_format="%.4f")
    print(f"wrote {RQ3 / 'summary.csv'} ({len(table)} rows)")
    for model in SETTINGS:
        if (RQ3 / f"{model}_permute_sgd_s0").exists():
            heatmaps(model)
    t = table.copy()
    t["model_layer"] = t.model + " " + t.layer.str.replace(".weight", "", regex=False)
    bar_chart(t, "score_kept", "model_layer", FIGURES / "rq3_survival_by_layer.png",
              "duck score kept (1 = as at the start)", "Where does the duck survive?")
    acc = t.drop_duplicates("run")
    bar_chart(acc, "test_acc", "model", FIGURES / "rq3_acc_by_variant.png", "test accuracy",
              "Final test accuracy by variant")
    rmsd_curves(df)
    print("wrote figures/rq3_*.png")


if __name__ == "__main__":
    if "--figures" in sys.argv:
        figures()
    else:
        run_all(EXP, build_runs())
