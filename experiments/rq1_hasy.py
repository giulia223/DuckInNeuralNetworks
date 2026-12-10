"""RQ1, experiment E1.3: does a mid-size network suddenly diverge on HASYv2 and lose its duck?

    python -m experiments.rq1_hasy [--dry-run | --quick] [--only TEXT]

The paper saw divergence only on this dataset: at widths of about 100 to 300, after hundreds of epochs.
hasy_w225_unit      should diverge, according to the paper
hasy_w225_standard  same, with standardised pixels: does the result depend on the pixel scaling?
hasy_w512_unit      should stay stable

"unit" keeps pixels between 0 and 1, so the white background is 1. The paper does not state its
scaling; this is what the Keras example it builds on does.

About 3 hours on a laptop CPU (45, 80 and 55 minutes), the one exception to the 5-minute rule.
Run it overnight, plugged in and with the lid open. Finished
runs are kept if you stop it; only the run in progress is lost.
"""
import ctypes
import sys
from functools import partial

from ducklab.models import mlp
from ducklab.runner import DuckSpec, InitSpec, run_all
from ducklab.train import TrainConfig

SNAPSHOTS = [0, 1, 2, 5, 10, 20] + list(range(50, 501, 50))


def make_run(width: int, scaling: str) -> dict:
    return dict(
        model_fn=partial(mlp.build, in_dim=32 * 32, width=width, n_classes=369),
        dataset={"unit": "hasyv2_unit", "standard": "hasyv2"}[scaling], subset=None,
        cfg=TrainConfig(epochs=500, lr=0.1, eval_every=5, max_minutes=180, snapshot_epochs=SNAPSHOTS),
        ducks=[DuckSpec("fc2.weight", "mask")], init=InitSpec("glorot_uniform"),
        extra_config={"width": width, "imprint": "mask", "pixels": scaling})


def build_runs() -> dict[str, dict]:
    return {f"hasy_w{w}_{scaling}_s0": make_run(w, scaling)
            for w, scaling in ((225, "unit"), (512, "unit"), (225, "standard"))}


def keep_awake() -> None:
    """Ask Windows not to fall asleep while this program runs. Closing the lid still does it."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


if __name__ == "__main__":
    keep_awake()
    run_all("rq1", build_runs())
