# Duck in the Weights

How much does a neural network's random starting point shape what it becomes after training?
We put a picture of a duck into the initial weights, train the network, and check whether the duck is still there.
If it is, training barely moved those weights. If it is gone, training rewrote them.

We start by reproducing [Jesus et al. (2021)](https://arxiv.org/abs/2012.02550), who did this with the letter "a" in small fully connected networks, and have no public code that we know of.
We then look at the initialization scheme and scale, other architectures (CNN, ResNet, ViT) and optimizers, and the order in which training data is shown (curriculum learning).

Course project for *Archaeology of Intelligent Machines*, University of Bucharest, by Giulia and Silviu.

**Status:** repository skeleton. No results yet.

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

To be filled in as experiments are finished: one command per figure, with its run time on a laptop.
Scripts run from the repository root, as `python -m experiments.<name>`.

## Where things are

| Path | Content |
|---|---|
| `docs/PROJECT.md` | full plan, code interface, who does what |
| `ducklab/` | shared code: duck, data, training, metrics, plots, models |
| `experiments/` | one script per experiment |
| `results/`, `figures/` | outputs |
| `progress/` | task status for each person |
| `report/`, `slides/` | report, reading notes, presentation |
