"""RQ1, experiment E1.1: how do the four ways of drawing the duck compare?

    python -m experiments.rq1_imprint_methods [--dry-run | --quick] [--only TEXT]

methods_*  width 512, duck in fc1 and fc2, 30 epochs
disturb_*  width 1024, duck in fc2 only: does the duck itself disturb training?
A "permute" run never changes the weights, so it is the control without a duck.
"""
from functools import partial

from ducklab.models import mlp
from ducklab.runner import DuckSpec, InitSpec, run_all
from ducklab.train import TrainConfig


def make_run(width: int, method: str, seed: int, layers: list[str]) -> dict:
    return dict(
        model_fn=partial(mlp.build, width=width), dataset="fashion_mnist", subset=20_000,
        cfg=TrainConfig(epochs=30, lr=0.1, seed=seed),
        ducks=[DuckSpec(layer, method) for layer in layers],
        init=InitSpec("glorot_uniform"), extra_config={"width": width, "imprint": method})


def build_runs() -> dict[str, dict]:
    runs = {}
    for method in ("permute", "mask", "additive", "magnitude"):
        for seed in (0, 1):
            runs[f"methods_w512_{method}_s{seed}"] = make_run(512, method, seed, ["fc1.weight", "fc2.weight"])
    for method in ("permute", "additive"):
        for seed in (0, 1, 2):
            runs[f"disturb_w1024_{method}_s{seed}"] = make_run(1024, method, seed, ["fc2.weight"])
    return runs


if __name__ == "__main__":
    run_all("rq1", build_runs())
