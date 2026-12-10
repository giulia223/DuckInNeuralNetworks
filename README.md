# Duck in the Weights

How much does a neural network's random starting point shape what it becomes after training?
We put a picture of a duck into the initial weights, train the network, and check whether the duck is still there.
If it is, training barely moved those weights. If it is gone, training rewrote them.

We start by reproducing [Jesus et al. (2021)](https://arxiv.org/abs/2012.02550), who did this with the letter "a" in small fully connected networks, and have no public code that we know of.
We then look at the initialization scheme and scale, other architectures (CNN, ResNet, ViT) and optimizers, and the order in which training data is shown (curriculum learning).

Course project for *Archaeology of Intelligent Machines*, University of Bucharest, by Giulia and Silviu.

**Status:** the shared code works (`v0.1-core`). The first experiments are done (`results/rq1/FINDINGS.md`): wide networks keep the duck, narrow ones lose it.

![The duck in weight matrices of different widths, from epoch 0 to 150](figures/rq1_heatmaps_widths.png)

## Setup

Python 3.10 or newer. A GPU is not needed.

```bash
git clone https://github.com/giulia223/DuckInNeuralNetworks.git
cd DuckInNeuralNetworks
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

## Reproduce

Run scripts from the repository root. Datasets are downloaded to `data/` on first use.

| Command | Output | Time on a laptop CPU |
|---|---|---|
| `python -m experiments.smoke` | `figures/smoke_duck.png` | about 10 s |
| `python -m experiments.rq1_imprint_methods` | 14 runs in `results/rq1/` | 13 min |
| `python -m experiments.rq1_width_sweep` | 14 runs in `results/rq1/` | 13 min |
| `python -m experiments.rq1_hasy` | 3 runs in `results/rq1/` (not finished yet) | about 3 hours |
| `python -m experiments.rq1_figures` | `results/rq1/summary.csv` and all `figures/rq1_*` (needs both commands above) | 1 min |

More rows follow as experiments are finished.

## Where things are

| Path | Content |
|---|---|
| `docs/PROJECT.md` | full plan, code interface, who does what |
| `ducklab/` | shared code: duck, data, training, metrics, plots, models |
| `experiments/` | one script per experiment |
| `results/`, `figures/` | outputs |
| `progress/` | task status for each person |
| `report/`, `slides/` | report, reading notes, presentation |
