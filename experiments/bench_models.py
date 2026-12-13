"""B3: time one training epoch (plain loop) and one full test-set evaluation of each model, on the
docs/PROJECT.md §7 subset sizes, to check the §4 budget (<= 5 min per run, <= 40 min per script).

Uses random tensors of the right shape, so no dataset download is needed.
    python -m experiments.bench_models            # writes results/bench/bench.csv
    python -m experiments.bench_models --quick    # 512 images, prints only
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ducklab.models import cnn, mlp, resnet, vit
from ducklab.train import pick_device

# name, build, optimizer, input shape, train size, test size, epochs in the plan
CONFIGS = [
    ("mlp_w256", lambda: mlp.build(width=256), "sgd", (1, 28, 28), 20000, 10000, 15),
    ("mlp_w1024", lambda: mlp.build(width=1024), "sgd", (1, 28, 28), 20000, 10000, 20),
    ("cnn", lambda: cnn.build(), "sgd_m", (1, 28, 28), 20000, 10000, 8),
    ("resnet8", lambda: resnet.build(), "sgd_m", (3, 32, 32), 10000, 10000, 10),
    ("vit_tiny", lambda: vit.build(), "sgd_m", (3, 32, 32), 10000, 10000, 10),
    ("vit_tiny_adamw", lambda: vit.build(), "adamw", (3, 32, 32), 10000, 10000, 10),
]
OUT = Path("results/bench/bench.csv")


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def make_opt(model, kind):
    if kind == "sgd":
        return torch.optim.SGD(model.parameters(), lr=0.1)
    if kind == "sgd_m":
        return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def bench_one(build, opt_kind, shape, n_train, n_test, device, batch_size=128):
    torch.manual_seed(0)
    model = build().to(device)
    opt = make_opt(model, opt_kind)
    x = torch.randn(n_train, *shape, device=device)
    y = torch.randint(0, 10, (n_train,), device=device)
    xt = torch.randn(n_test, *shape, device=device)

    model.train()
    t0 = time.perf_counter()
    for batch in torch.randperm(n_train, device=device).split(batch_size):
        opt.zero_grad()
        F.cross_entropy(model(x[batch]), y[batch]).backward()
        opt.step()
    train_s = time.perf_counter() - t0

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for chunk in xt.split(1000):
            model(chunk)
    eval_s = time.perf_counter() - t0
    return train_s, eval_s


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="512 images, print only")
    args = parser.parse_args(argv)

    device = pick_device("auto")
    threads = min(8, os.cpu_count() or 1)
    if device.type == "cpu":
        torch.set_num_threads(threads)

    rows = []
    for name, build, opt_kind, shape, n_train, n_test, epochs in CONFIGS:
        if args.quick:
            n_train, n_test = 512, 512
        train_s, eval_s = bench_one(build, opt_kind, shape, n_train, n_test, device)
        # a run evaluates train and test sets once before training and after every epoch
        eval_per_epoch = eval_s * (1 + n_train / n_test)
        est_min = (epochs * train_s + (epochs + 1) * eval_per_epoch) / 60
        rows.append({
            "model": name, "input": "x".join(map(str, shape)), "n_train": n_train, "epochs": epochs,
            "train_s_per_epoch": round(train_s, 2), "eval_s_test_set": round(eval_s, 2),
            "est_run_min": round(est_min, 2), "device": device.type, "cpu": cpu_name(),
            "threads": threads, "torch": torch.__version__,
        })
        print(f"{name:15s} train {train_s:6.1f} s/epoch  eval {eval_s:5.1f} s  run ~{est_min:5.1f} min",
              flush=True)

    if not args.quick:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
