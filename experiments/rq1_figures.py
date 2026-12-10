"""RQ1: all figures and results/rq1/summary.csv, from the finished runs.

    python -m experiments.rq1_figures

Run rq1_imprint_methods and rq1_width_sweep first: the pictures need the weight snapshots, which are
not in git. The HASYv2 figures are added once rq1_hasy has finished runs.
"""
import numpy as np
import torch

from ducklab import plots, runner
from ducklab.duck import Imprint, load_imprints
from ducklab.metrics import duck_score
from ducklab.plots import (heatmap_grid, init_vs_final_scatter, load_histories, load_snapshot,
                           plot_curves, snapshot_epochs)

RQ1 = runner.RESULTS / "rq1"
FIGURES = runner.RESULTS.parent / "figures"
DUCK_LAYER = "fc2.weight"


def live_score_kept(run) -> float:
    """Score kept, counting only rows of the layer that contain duck. With the mask method the other
    rows are dead neurons: they stay exactly zero, which flatters the full score."""
    imprint = load_imprints(RQ1 / run / "imprints.pt")[DUCK_LAYER]
    if imprint.order is not None:
        return float("nan")          # "permute" scatters the duck over all rows
    live = imprint.mask2d.sum(1) > 0
    part = Imprint(imprint.mask2d[live], imprint.method)
    first, last = (duck_score(load_snapshot(RQ1 / run, DUCK_LAYER, e)[live], part) for e in (0, -1))
    return last / first


def weight_changes(run) -> dict:
    """Do large weights grow and keep their sign, as the paper reports? Weights that start at 0 are
    left out. drift: average change away from zero, in units of the initial std."""
    w0, w1 = (load_snapshot(RQ1 / run, DUCK_LAYER, e).flatten().numpy() for e in (0, -1))
    w0, w1 = w0[w0 != 0], w1[w0 != 0]
    large = np.abs(w0) >= np.quantile(np.abs(w0), 0.9)
    return {
        "slope_final_vs_initial": np.polyfit(w0, w1, 1)[0],
        "largest10pct_sign_kept": np.mean(np.sign(w0) == np.sign(w1), where=large),
        "largest10pct_drift": np.mean(np.sign(w0) * (w1 - w0), where=large) / w0.std(),
    }


def summarise(df):
    """One row per run: where it ended, and what happened to the duck in fc2."""
    rows = []
    for run, g in df[df.layer == DUCK_LAYER].groupby("run"):
        first, last = g.iloc[0], g.iloc[-1]
        start = load_snapshot(RQ1 / run, DUCK_LAYER, 0)
        duck_rows = load_imprints(RQ1 / run / "imprints.pt")[DUCK_LAYER].mask2d.sum(1) > 0
        rows.append({
            "run": run, "experiment": run.split("_")[0], "dataset": last.dataset, "width": last.width,
            "method": last.method, "seed": last.seed, "epochs": last.epoch,
            "train_loss": last.train_loss, "best_train_loss": g.train_loss.min(),
            "test_loss": last.test_loss, "train_acc": last.train_acc, "test_acc": last.test_acc,
            "test_acc_epoch1": g[g.epoch == 1].test_acc.max(),      # empty if not measured
            # One epoch can land on a loss spike, so also average the last five.
            "train_loss_last5": g.train_loss.tail(5).mean(), "test_acc_last5": g.test_acc.tail(5).mean(),
            "score_start": first.duck_score, "score_end": last.duck_score, "score_kept": last.score_kept,
            "score_kept_live_rows": live_score_kept(run),
            "ssim_start": first.duck_ssim, "ssim_end": last.duck_ssim,
            "rmsd": last.rmsd, "rmsd_rel": last.rmsd_rel, "global_rmsd": last.global_rmsd,
            "spectral_norm_start": torch.linalg.matrix_norm(start, 2).item(),
            "dead_rows_start": (start.abs().sum(1) == 0).float().mean().item(),
            "rows_with_duck": duck_rows.float().mean().item(),
            "n_spikes": last.n_spikes, "diverged_epoch": last.diverged_epoch,
            "stopped_early": last.stopped_early, "minutes": last.time_s / 60,
            **weight_changes(run),
        })
    return plots.pd.DataFrame(rows)


def hasy_figures(fc2):
    """E1.3. The loss is measured every 5 epochs, so short spikes in between are not visible."""
    hasy = fc2[fc2.run.str.startswith("hasy_")]
    if hasy.empty:
        print("no finished HASYv2 runs yet, skipping their figures")
        return
    pixels = hasy.pixels.map({"unit": "pixels 0 to 1", "standard": "standardised"})
    hasy = hasy.assign(network=hasy.width.astype(int).astype(str) + ", " + pixels)
    for y, name, logy in (("train_loss", "loss", True), ("global_rmsd", "rmsd", False),
                          ("score_kept", "duckscore", False)):
        plot_curves(hasy, y, "network", FIGURES / f"rq1_hasy_{name}.png", logy=logy, title="HASYv2")
    runs = hasy.drop_duplicates("run")
    available = set.intersection(*(set(snapshot_epochs(RQ1 / r)) for r in runs.run))
    heatmap_grid([RQ1 / r for r in runs.run], DUCK_LAYER,
                 [e for e in (0, 20, 100, 250) if e in available] + [-1],
                 FIGURES / "rq1_hasy_heatmaps.png", labels=list(runs.network))


def main():
    df = load_histories("rq1")
    summary = summarise(df)
    summary.to_csv(RQ1 / "summary.csv", index=False, float_format="%.5g", lineterminator="\n")

    fc2 = df[df.layer == DUCK_LAYER]
    methods = fc2[fc2.run.str.startswith("methods_")]
    disturb = fc2[fc2.run.str.startswith("disturb_")]
    widths = fc2[fc2.run.str.startswith("width_")]

    names = ["permute", "mask", "additive", "magnitude"]
    heatmap_grid([RQ1 / f"methods_w512_{m}_s0" for m in names], DUCK_LAYER, [0, 1, 5, -1],
                 FIGURES / "rq1_heatmaps_methods.png", labels=names)
    sweep = (32, 64, 256, 1024)
    heatmap_grid([RQ1 / f"width_w{w}_s0" for w in sweep], DUCK_LAYER, [0, 1, 20, -1],
                 FIGURES / "rq1_heatmaps_widths.png", labels=[f"width {w}" for w in sweep])

    plot_curves(disturb, "test_acc", "method", FIGURES / "rq1_probe_disturbance.png",
                title="Width 1024: test accuracy by duck method")
    plot_curves(methods, "test_acc", "method", FIGURES / "rq1_methods_acc.png",
                title="Width 512: test accuracy by duck method")
    # Six spiky lines are unreadable, so the loss plot shows three widths.
    plot_curves(widths[widths.width.isin([32, 128, 1024])], "train_loss", "width",
                FIGURES / "rq1_loss_vs_epoch.png", logy=True)
    plot_curves(widths, "rmsd", "width", FIGURES / "rq1_rmsd_vs_epoch.png")
    plot_curves(widths, "rmsd_rel", "width", FIGURES / "rq1_rmsd_rel_vs_epoch.png")
    plot_curves(widths, "score_kept", "width", FIGURES / "rq1_duckscore_vs_epoch.png")

    for w in (64, 512):
        init_vs_final_scatter(RQ1 / f"width_w{w}_s0", DUCK_LAYER,
                              FIGURES / f"rq1_init_vs_final_w{w}.png", title=f"Width {w}, 150 epochs")
        plots.duck_gif(RQ1 / f"width_w{w}_s0", DUCK_LAYER, FIGURES / f"rq1_duck_w{w}.gif")
    hasy_figures(fc2)
    print(f"{len(summary)} runs summarised in {RQ1 / 'summary.csv'}, figures in {FIGURES}")


if __name__ == "__main__":
    main()
