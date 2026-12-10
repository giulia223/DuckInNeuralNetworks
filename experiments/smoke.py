"""Smoke test: does the whole pipeline work? Trains a small MLP with a masked duck for 3 epochs.

    python -m experiments.smoke
"""
from functools import partial

from ducklab import plots, runner
from ducklab.models import mlp
from ducklab.runner import DuckSpec, InitSpec, run_experiment
from ducklab.train import TrainConfig


def main():
    run_dir = run_experiment(
        "smoke", "w256_mask_s0", partial(mlp.build, width=256), "fashion_mnist", 2000,
        TrainConfig(epochs=3), [DuckSpec(name, "mask") for name in mlp.DEFAULT_DUCK_LAYERS],
        InitSpec("glorot_uniform"), extra_config={"width": 256}, resume=False)
    figure = runner.RESULTS.parent / "figures" / "smoke_duck.png"
    plots.heatmap_grid([run_dir], "fc2.weight", [0, 3], figure, labels=["width 256"])
    last = plots.read_history(run_dir)["epochs"][-1]
    print(f"test accuracy {last['test_acc']:.3f}, picture in {figure}")


if __name__ == "__main__":
    main()
