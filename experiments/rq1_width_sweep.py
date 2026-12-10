"""RQ1, experiment E1.2: does the duck survive better in wide networks, as the paper reports?

    python -m experiments.rq1_width_sweep [--dry-run | --quick] [--only TEXT]

width_*  Fashion-MNIST, widths 32 to 1024, two seeds
mnist_*  a check on MNIST, two widths
The duck is drawn with the paper's method (weights outside it set to zero), in the hidden-to-hidden layer.
"""
from functools import partial

from ducklab.models import mlp
from ducklab.runner import DuckSpec, InitSpec, run_all
from ducklab.train import TrainConfig

WIDTHS = (32, 64, 128, 256, 512, 1024)


def make_run(dataset: str, width: int, seed: int) -> dict:
    return dict(
        model_fn=partial(mlp.build, width=width), dataset=dataset, subset=10_000,
        cfg=TrainConfig(epochs=150, lr=0.1, seed=seed),
        ducks=[DuckSpec("fc2.weight", "mask")],
        init=InitSpec("glorot_uniform"), extra_config={"width": width, "imprint": "mask"})


def build_runs() -> dict[str, dict]:
    runs = {f"width_w{w}_s{s}": make_run("fashion_mnist", w, s) for s in (0, 1) for w in WIDTHS}
    runs |= {f"mnist_w{w}_s0": make_run("mnist", w, 0) for w in (64, 512)}
    return runs


if __name__ == "__main__":
    run_all("rq1", build_runs())
