"""Shared plots, and loading results into a table. Every picture of a duck goes through duck_view."""
from __future__ import annotations

import io
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import LogFormatterSciNotation, MaxNLocator, NullFormatter

from ducklab import runner
from ducklab.duck import load_imprints
from ducklab.metrics import duck_view

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Fixed order, checked for colour-blind readers. Never reorder it or add a ninth colour.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = dict(zip(("permute", "mask", "additive", "magnitude"), CATEGORICAL))
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordered groups, light to dark
SEQUENTIAL = LinearSegmentedColormap.from_list("duck_blue", ["#cce3fd", "#338ced", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("duck_div", ["#257de0", "#efefef", "#ec4647"])

LABELS = {
    "epoch": "epoch", "examples_seen": "training examples seen", "time_s": "seconds",
    "train_loss": "training loss", "test_loss": "test loss",
    "train_acc": "training accuracy", "test_acc": "test accuracy",
    "rmsd": "weight movement (RMSD)", "rmsd_rel": "weight movement (RMSD / initial std)",
    "global_rmsd": "weight movement, all layers (RMSD)",
    "duck_score": "duck score", "score_kept": "duck score kept (1 = as at the start)",
    "duck_ssim": "duck similarity (SSIM)",
}
LAYER_COLUMNS = ("rmsd", "rmsd_rel", "duck_score", "duck_ssim", "score_kept")


# ---------- tables ----------

def read_history(run_dir) -> dict:
    return json.loads((Path(run_dir) / "history.json").read_text(encoding="utf8"))


def load_histories(exp: str) -> pd.DataFrame:
    """One row per (run, epoch, layer) for every finished run in results/<exp>/."""
    rows = []
    for path in sorted((runner.RESULTS / exp).glob("*/history.json")):
        h = read_history(path.parent)
        settings = {k: v for k, v in h["config"].items() if not isinstance(v, (list, dict))}
        ducks = {d["param"]: d for d in h["config"].get("ducks", [])}
        for entry, global_rmsd in zip(h["epochs"], h["global_rmsd"]):
            values = {k: v for k, v in entry.items() if k != "layers"}
            for layer, metrics in entry["layers"].items():
                start = h["epochs"][0]["layers"][layer]["duck_score"]
                score = metrics["duck_score"]
                rows.append({
                    "run": path.parent.name, **settings, **values, "global_rmsd": global_rmsd,
                    "layer": layer, "method": ducks.get(layer, {}).get("method"), **metrics,
                    "score_kept": score / start if start and score is not None else None,
                    "n_spikes": len(h["spike_epochs"]), "diverged_epoch": h["diverged_epoch"],
                    "stopped_early": h["stopped_early"]})
    if not rows:
        raise FileNotFoundError(f"no finished runs in {runner.RESULTS / exp}")
    return pd.DataFrame(rows)


# ---------- drawing helpers ----------

def _save(fig: Figure, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=INK_2, labelsize=8, length=0)
    ax.xaxis.label.set(color=INK_2, size=9)
    ax.yaxis.label.set(color=INK_2, size=9)


def group_colors(groups: list) -> dict:
    """Numbers get light-to-dark blue, imprint methods their fixed colour, other names a fixed order."""
    if all(isinstance(g, (int, float, np.number)) for g in groups):
        ramp = LinearSegmentedColormap.from_list("ramp", BLUES)
        return {g: ramp(i / max(1, len(groups) - 1)) for i, g in enumerate(groups)}
    if all(g in METHOD_COLORS for g in groups):
        return METHOD_COLORS
    if len(groups) > len(CATEGORICAL):
        raise ValueError(f"{len(groups)} groups is too many for one plot; split it")
    return dict(zip(groups, CATEGORICAL))


def snapshot_epochs(run_dir) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in (Path(run_dir) / "snapshots").glob("epoch_*.pt"))


def load_snapshot(run_dir, param: str, epoch: int) -> torch.Tensor:
    """The as_2d weight at that epoch; epoch -1 means the last one."""
    available = snapshot_epochs(run_dir)
    if not available:
        raise FileNotFoundError(f"no snapshots in {run_dir} (they are not in git: re-run the experiment)")
    epoch = available[-1] if epoch == -1 else epoch
    if epoch not in available:
        raise ValueError(f"{run_dir} has no snapshot for epoch {epoch}, only {available}")
    return torch.load(Path(run_dir) / "snapshots" / f"epoch_{epoch:04d}.pt")[param].float()


def draw_duck(ax, w: torch.Tensor, imprint) -> None:
    """Signed weights in blue/grey/red, or |weights| in grey. Each panel has its own colour scale,
    so compare shapes between panels, not colour strength."""
    v = duck_view(w, imprint).numpy()
    limit = float(np.nanpercentile(np.abs(v), 99)) or 1.0
    if imprint.method in ("mask", "magnitude"):
        ax.imshow(v, cmap="Greys", vmin=0, vmax=limit)
    else:
        ax.imshow(v, cmap=DIVERGING, vmin=-limit, vmax=limit)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[:].set(color=AXIS, linewidth=0.6)


# ---------- plots ----------

def plot_curves(df: pd.DataFrame, y: str, hue: str, path, x: str = "epoch", logy: bool = False,
                title: str | None = None) -> None:
    """Mean line per group of hue; the band spans the lowest and highest seed.

    For a per-layer quantity, filter df to one layer first.
    """
    df = df.dropna(subset=[hue])
    if y in LAYER_COLUMNS:
        if df["layer"].nunique() > 1:
            raise ValueError(f"{y} is measured per layer: filter df to one layer first")
    else:
        df = df.drop_duplicates(["run", "epoch"])

    fig = Figure(figsize=(5.2, 3.1))
    ax = fig.subplots()
    groups = sorted(df[hue].unique())
    colors = group_colors(groups)
    for group in groups:
        stats = df[df[hue] == group].groupby(x)[y].agg(["mean", "min", "max"])
        ax.plot(stats.index, stats["mean"], color=colors[group], linewidth=1.6, label=f"{group}",
                solid_capstyle="round", solid_joinstyle="round")
        ax.fill_between(stats.index, stats["min"], stats["max"], color=colors[group], alpha=0.12,
                        linewidth=0)
    if logy:
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        few_decades = high / low < 100        # then label 2, 3, 5 as well, not only powers of ten
        ax.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(2, 0.5)) if few_decades
                                     else NullFormatter())
    if x == "epoch":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(LABELS.get(x, x)); ax.set_ylabel(LABELS.get(y, y))
    _style(ax)
    if title:
        ax.set_title(title, color=INK, size=10, loc="left")
    if len(groups) > 1:
        legend = ax.legend(title=hue.replace("_", " "), frameon=False, fontsize=8, labelcolor=INK_2,
                           loc="upper left", bbox_to_anchor=(1.01, 1.02))
        legend.get_title().set(color=INK_2, size=8)
    _save(fig, path)


def heatmap_grid(run_dirs, param: str, epochs: list[int], path, labels: list[str] | None = None,
                 title: str | None = None) -> None:
    """Rows = runs, columns = epochs (-1 = last). Under each picture: how much of the score is left."""
    run_dirs = [Path(d) for d in run_dirs]
    labels = labels or [d.name for d in run_dirs]
    fig = Figure(figsize=(1.55 * len(epochs) + 0.6, 1.75 * len(run_dirs) + 0.2), layout="constrained")
    axes = fig.subplots(len(run_dirs), len(epochs), squeeze=False)
    for row, run_dir, label in zip(axes, run_dirs, labels):
        imprint = load_imprints(run_dir / "imprints.pt")[param]
        scores = {e["epoch"]: e["layers"][param]["duck_score"] for e in read_history(run_dir)["epochs"]}
        for ax, wanted in zip(row, epochs):
            epoch = snapshot_epochs(run_dir)[-1] if wanted == -1 else wanted
            draw_duck(ax, load_snapshot(run_dir, param, wanted), imprint)
            ax.set_title(f"epoch {epoch}", color=INK, size=8)
            if scores.get(epoch) is not None and scores[0]:
                ax.set_xlabel(f"{scores[epoch] / scores[0]:.0%} of score", color=INK_2, size=7)
        row[0].set_ylabel(label, color=INK, size=8)
    if title:
        fig.suptitle(title, color=INK, size=10)
    _save(fig, path)


def duck_gif(run_dir, param: str, path) -> None:
    """One frame per snapshot."""
    imprint = load_imprints(Path(run_dir) / "imprints.pt")[param]
    frames = []
    for epoch in snapshot_epochs(run_dir):
        fig = Figure(figsize=(3, 3.3))
        ax = fig.subplots()
        draw_duck(ax, load_snapshot(run_dir, param, epoch), imprint)
        ax.set_title(f"epoch {epoch}", color=INK, size=10)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=120, facecolor="white", format="png")
        frames.append(iio.imread(buffer.getvalue())[..., :3])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Pause on the last frame, so it can be compared with the first.
    iio.imwrite(path, np.stack(frames), duration=[600] * (len(frames) - 1) + [2000], loop=0)


def init_vs_final_scatter(run_dir, param: str, path, title: str | None = None) -> None:
    """Final against initial weights (like the base paper's Fig. 3), as a 2-D histogram."""
    w0 = load_snapshot(run_dir, param, 0).flatten().numpy()
    w1 = load_snapshot(run_dir, param, -1).flatten().numpy()
    fig = Figure(figsize=(4.2, 3.4))
    ax = fig.subplots()
    top = float(np.percentile(np.abs(w1), 99.9))
    side = float(np.abs(w0).max())
    *_, image = ax.hist2d(w0, w1, bins=100, range=[[-side, side], [-top, top]], cmap=SEQUENTIAL,
                          norm=LogNorm(), rasterized=True)
    ax.plot([-side, side], [-side, side], color=INK, linewidth=1, label="unchanged weight")
    edges = np.linspace(-side, side, 21)
    which = np.digitize(w0, edges[1:-1])
    points = [((edges[i] + edges[i + 1]) / 2, np.median(w1[which == i])) for i in range(20) if (which == i).sum() > 10]
    ax.plot(*zip(*points), color=CATEGORICAL[1], linewidth=1.6, label="median final weight")
    ax.set_ylim(-top, top)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("initial weight"); ax.set_ylabel("final weight")
    _style(ax)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    bar = fig.colorbar(image, ax=ax)
    bar.set_label("number of weights", color=INK_2, size=8)
    bar.ax.tick_params(colors=INK_2, labelsize=7)
    bar.outline.set_visible(False)
    if title:
        ax.set_title(title, color=INK, size=10, loc="left")
    _save(fig, path)
