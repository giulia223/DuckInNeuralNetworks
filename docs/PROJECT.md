# Duck in the Weights — PROJECT.md

> Single source of truth for the project. Both team members (and their Claude Code sessions) work from this file.
> It lives at `docs/PROJECT.md` in https://github.com/giulia223/DuckInNeuralNetworks. All other paths below are relative to the repo root.
> **Updated Dec 10, 2026** after reading the base paper and running pilots: see the change log in §12, and `report/notes/notes_a.md` for the evidence.
> Course: **Archaeology of Intelligent Machines** (University of Bucharest), instructors Sergiu, Sasha, Mircea (+ Alex).
> Deadlines: **preliminary plan: Dec 12, 2026** · **final project: Jan 18, 2027**.

---

## 0. How to use this file

**Humans**
- **Person A** = Giulia (owns the repo, the shared core + initialization experiments).
- **Person B** = Silviu (owns new architectures + curriculum learning).
- Each person opens a Claude Code session in their clone of the repo and pastes the matching prompt from §0.1.

**Claude (in Claude Code)**
- Read this whole file first. Do only the tasks of the person you work for (§8 for A, §9 for B), in order.
- **Only create or edit files owned by your person (§5.2).** If you need a change in a file you don't own, write it in `progress/<A|B>.md` under "Requests for the other person" and continue with something else.
- Respect the **compute rules in §4**: nothing may run for hours. Benchmark before every full run.
- After each task: run `pytest -q`, commit with message `A3: <what>` (task id first), push to your branch, and tick the task in `progress/<A|B>.md` with 1–3 lines of notes (settings actually used, timings, surprises).
- Never invent citations, numbers or results. Report results exactly as measured, including negative or "no effect" results.
- Tasks marked **[HUMAN]** must be written by the person themselves (they are graded on them). Leave a clearly marked placeholder `% TODO [HUMAN]: ...` instead of writing them.

### 0.1 Prompts to paste into Claude Code

Person A:
```
Read docs/PROJECT.md fully. You work for Person A. Start with task A0 and continue through §8 in order.
Only touch files owned by A (§5.2). Follow the compute rules in §4 and the interface contract in §6 exactly.
Commit after each task with the task id in the message and update progress/A.md.
```

Person B:
```
Read docs/PROJECT.md fully. You work for Person B. Start with task B0 and continue through §9 in order.
Only touch files owned by B (§5.2). Follow the compute rules in §4 and code against the interface contract in §6.
Tasks marked "needs v0.1-core" must wait until the tag v0.1-core exists on origin (git fetch --tags); do the unblocked tasks first.
Commit after each task with the task id in the message and update progress/B.md.
```

---

## 1. Course context

### 1.1 The project topic, as given by the instructors

> Draw a duck in a neural network's weights
> How weight initialization affects training
> Try more models than this paper: https://arxiv.org/abs/2012.02550
> Update: consider curriculum learning.

### 1.2 Instructions from the professors, as given

> 5. prepare the project, a presentation, and a report [using this template](https://www.overleaf.com/read/dfsmrfysqdgb#de94a7); we will post a link where you can upload your preliminary plan
> 6. try to place everything in a digital storage space somewhere: a git repo, a drive, some file on a server etc.; don't send large files by email, send only URLs.
>
> While doing your reports, consider covering the following:
> 1. related work and papers on the subject
> 2. what data is available, how large is your dataset, to make a preliminary exploratory data analysis
> 3. what types of modeling strategies, evaluation metrics you can use based on the compute resources that you have
> 4. results, qualitative evaluation, automatic evaluation, actual model comparisons
> 5. questions and bottlenecks
>
> This is an opportunity to identify problems, bottlenecks, and to receive feedback and advice from us.

### 1.3 What the report template requires (full template in Appendix A)

- ACL-style LaTeX (`\documentclass[11pt]{article}`, `\usepackage[review]{acl}`; drop `review` for the final version). In English, at least two pages.
- **Mandatory sections:** Abstract, 1 Introduction, 2 Approach, 3 Limitations, 4 Conclusions and Future Work, References.
- **Introduction must cover:** the problem; a bullet list of contributions **per member**; summary of the approach; why we chose it; related work with citations; since we reproduce a paper: what we understood and **what we did not understand**; **each author: what they learned and what they want to learn next**.
- **Approach must cover:** link to the repo; software tools; how long training/processing took; ML/DL tools and architectures; tricks tried (gradient clipping, batch norm, …); an evaluation report; tables/images that convince the reader (cite external images).
- **Limitations:** real ones (scalability, compute, etc.), not just "English only".
- **Conclusions (informal, honest):** what we'd do differently, how to improve, did we like it (seriously), what we learned, suggestions for the course.
- Delete the template's own instruction sections ("How to start", "Evaluation Criteria", "About this template" and everything after it except the bibliography) from the final report.
- Team max 3 people; email the instructors to announce team + proposal and wait for approval.

**Grading (each member individually):** 25% project complexity · 25% open-source reproducible code · 25% report quality · 25% how each member presents their own contribution (each member must speak; contributions must be highlighted in the report). A member with no contribution risks failing.

---

## 2. The duck problem

### 2.1 The base paper

Jesus, Antunes, da Costa, Dorogovtsev, Mendes, Aguiar. *Effect of the initial configuration of weights on the training and function of artificial neural networks.* arXiv:2012.02550 (2020); published in *Mathematics* 9(18):2246 (2021). **No public code.**

- **Question:** how far do weights move from their random initial values during training?
- **Setup:** MLPs with 2 hidden ReLU layers (width 10–1000), softmax output; plain SGD, lr 0.1, batch 128, ~1,000 epochs (deliberately deep into overfitting); Glorot-uniform weights, zero biases; Keras/TensorFlow. Datasets: MNIST, Fashion-MNIST, HASYv2.
- **Metric:** root-mean-square deviation from init, `RMSD(t) = sqrt( (1/m) * Σ_j (w_j(t) − w_j(0))² )`.
- **Imprint experiment:** they set to zero every initial weight outside the shape of the letter "a" in a weight matrix, then trained. In a wide network (512 units) the "a" was still clearly visible after 1,000 epochs and the loss was unaffected; in a mid-size network (256) it faded, mainly during a sudden divergence of the loss.
- **Findings:** wide nets ("strong learners") reach low loss and stay close to init; narrow nets ("weak learners") drift far and train badly; mid-size nets ("unstable learners") train, then suddenly diverge, with RMSD jumping together with the loss. Final weights scatter around the diagonal `w_final ≈ w_init`; large initial weights tend to grow and keep their sign. Only loss is reported (no accuracy).
- **Where the divergence happens:** only on **HASYv2** (Sec. 5: untrainability "could only be observed on networks training with the HASYv2 dataset"), at roughly 330–450 epochs for widths 150–250 (Fig. 2c), i.e. 390k+ steps. The width threshold (~300) is specific to that dataset and architecture. The letter figure is also HASYv2. On Fashion-MNIST expect gradual fading, with short loss spikes that recover (as in the paper's Fig. 1a), not lasting divergence.
- **RMSD caveat:** Glorot std is 1/√n for an n×n layer, so raw RMSD is smaller in wide nets partly because their weights start smaller. We always report RMSD / std(W₀) as well.

### 2.2 Why a duck

The duck is a **visual probe**: a picture stamped into the initial weights. If it survives training, training barely moved the weights; if it disappears, the network rewrote that layer. Any recognizable picture works; a duck is simply easy to recognize. Two possible origins of the topic, **both guesses until the instructors confirm**: (1) Will Depue's posts from summer 2026 showing that a smiley drawn into an MNIST classifier's initial weights is still visible after training (https://x.com/willdepue/status/2076581570782056523; replies collected at https://digg.com/ai/xjh0j7z1), which is also where our `permute` method (§6) comes from; (2) Vaucanson's *Digesting Duck* (1739), a famous fake "intelligent" automaton, which fits the course's archaeology theme (good hook for the intro and the talk).

### 2.3 Key related work (verify every reference before adding it to a .bib)

- Lazy vs. rich training: Chizat, Oyallon & Bach 2019 (*On lazy training in differentiable programming*); Jacot, Gabriel & Hongler 2018 (Neural Tangent Kernel); Lee et al. 2019 (wide networks evolve as linear models); Li & Liang 2018 (over-parameterized nets stay near init); Woodworth et al. 2020 (init scale moves nets between kernel and rich regimes); Geiger et al. 2020 (both regimes measured on MNIST/Fashion-MNIST/CIFAR-10; closest to RQ2).
- Initialization: Glorot & Bengio 2010; He et al. 2015; Saxe, McClelland & Ganguli 2014 (orthogonal); Mishkin & Matas 2016 (LSUV).
- Re-initialization robustness: Zhang, Bengio & Singer 2022, JMLR 23 (*Are all layers created equal?*; preprint 2019).
- Late loss jumps: Cohen et al. 2021 (edge of stability); Thilak et al. 2022 (slingshot mechanism); Liu et al. 2026 (slingshot as a float32 artefact).
- Distance from init and generalization: Nagarajan & Kolter 2019; Neyshabur et al. 2019.
- Lottery tickets / early phase: Frankle & Carbin 2019; Frankle, Schwab & Morcos 2020.
- Curriculum learning: Bengio et al. 2009; Hacohen & Weinshall 2019; Wu, Dyer & Neyshabur 2021 (*When do curricula work?*).
- Architectures: He et al. 2016 (ResNet); Dosovitskiy et al. 2021 (ViT).

---

## 3. What we will do

**Main question:** how much does the initial configuration of weights shape the trained network, and how does this depend on initialization scheme/scale, architecture, optimizer, and the order in which data is presented (curriculum learning)? The duck makes the answer visible and measurable.

| RQ | Question | Hypothesis | Owner |
|---|---|---|---|
| RQ1 | Do the paper's results reproduce in PyTorch, with a duck instead of an "a"? | Fashion-MNIST: the duck fades more the narrower the MLP, without divergence. HASYv2: a mid-size MLP (~225) diverges and loses the duck, a wide one (512) does not | A |
| RQ2 | How do init scheme and init scale affect training and duck survival? | Small scale → more feature learning, duck fades. Wider layers → "lazier", duck survives. Larger scale should also be lazier in theory, but at a fixed lr of 0.1 it may be unstable instead (the pilot suggests so) | A |
| RQ3 | Does it hold beyond MLPs (CNN, ResNet, ViT), and with Adam / weight decay? | Duck survives best in large over-parameterized matrices (classifier heads, Transformer MLPs), worst in early conv layers; Adam and weight decay erase it faster than plain SGD | B |
| RQ4 | Does curriculum learning change how far weights travel? | Easy→hard ordering learns faster early and moves weights less; little effect on final accuracy with the full budget; larger effect with a short budget | B |

**Contributions (for the report's contribution list)**
- Person A: open-source PyTorch re-implementation of the paper (it has none); the duck toolkit (4 imprint methods, duck-survival metrics, visualizations) and a test of which methods disturb training; RQ1 replication incl. width sweep and HASYv2 divergence runs; RQ2 initialization scheme × scale study.
- Person B: CNN / ResNet-8 / ViT-tiny models with duck imprinting; RQ3 architecture and optimizer study; curriculum learning pipeline (difficulty scoring + pacing); RQ4 curriculum study; exploratory data analysis.

---

## 4. Compute rules (laptops only — mandatory)

- Code must run on **CPU**, and use CUDA or Apple MPS automatically if available (`device="auto"`). On CPU call `torch.set_num_threads(min(8, os.cpu_count()))`: on A's laptop 6–14 threads were faster than all 20.
- **Per run: ≤ 5 minutes. Per experiment script: ≤ 40 minutes. Per person total compute: ≤ ~2 hours.**
- **One agreed exception:** E1.3 (`rq1_hasy.py`, A), 3 overnight runs, about 3 hours in total on A's laptop (measured; the first estimate of 18 and 35 minutes was too low), `max_minutes=180`. The paper's divergence cannot be reproduced without it.
- Every experiment script must support:
  - `--quick`: 1–2 epochs on ≤ 2,000 samples, 1 seed, finishes in < 1 minute (smoke test).
  - `--resume` (default on): skip runs whose `history.json` already exists, so a sleeping laptop loses nothing.
  - `--dry-run`: print the list of runs + estimated total time, run nothing.
- Before every full run: time 1 epoch of the largest config (use `--quick` timings or `experiments/bench_models.py`), multiply out, and if the estimate exceeds the budget, reduce **in this order**: training subset size → epochs → seeds. Record the final settings in `config.json` and in `progress/<A|B>.md`.
- Every run also has a hard wall-clock guard `max_minutes` (default 6): training stops, history is saved with `"stopped_early": "time_budget"`.
- Datasets are loaded once into in-memory tensors (no augmentation, `num_workers=0`), which is fast on CPU.
- Never commit datasets or raw weight snapshots (see `.gitignore` in A0).

---

## 5. Repository

### 5.1 Layout

```
DuckInNeuralNetworks/
├── docs/PROJECT.md             # this file (A owns; edits only by agreement)
├── README.md                   # A: setup + how to reproduce every figure
├── requirements.txt            # A
├── pyproject.toml / pytest.ini # A
├── .gitignore                  # A
├── assets/duck.png             # A: the 64x64 binary duck mask
├── ducklab/
│   ├── __init__.py             # A (empty)
│   ├── duck.py                 # A: mask, reshaping, imprinting
│   ├── data.py                 # A: datasets
│   ├── init.py                 # A: init schemes
│   ├── metrics.py              # A: rmsd, rmsd_rel, duck_score, ssim
│   ├── train.py                # A: TrainConfig, train()
│   ├── runner.py               # A: DuckSpec, InitSpec, run_experiment()
│   ├── plots.py                # A: shared plotting + loading results
│   ├── curriculum.py           # B: difficulty scores + pacing
│   └── models/
│       ├── __init__.py         # A (empty)
│       ├── mlp.py              # A
│       ├── cnn.py              # B
│       ├── resnet.py           # B
│       └── vit.py              # B
├── experiments/
│   ├── smoke.py                # A
│   ├── rq1_imprint_methods.py  # A
│   ├── rq1_width_sweep.py      # A
│   ├── rq1_hasy.py             # A
│   ├── rq1_figures.py          # A
│   ├── rq2_init_sweep.py       # A
│   ├── bench_models.py         # B
│   ├── eda.py                  # B
│   ├── rq3_architectures.py    # B
│   └── rq4_curriculum.py       # B
├── tests/
│   ├── test_duck.py test_metrics.py test_train.py test_mlp.py   # A
│   └── test_models_b.py test_curriculum.py                      # B
├── results/<experiment>/<run_id>/{config.json,history.json,snapshots/}  # snapshots gitignored
├── results/<experiment>/summary.csv, FINDINGS.md   # committed
├── figures/rq1_*.png rq2_*.png (A) · eda_*.png rq3_*.png rq4_*.png (B)
├── progress/A.md  progress/B.md
├── report/
│   ├── main.tex prelim.tex       # A
│   ├── acl.sty acl_natbib.bst    # A copies from Overleaf [HUMAN step]
│   ├── refs_a.bib (A) refs_b.bib (B)
│   ├── notes/  notes_a.md (A) related_work_b.md (B)
│   └── sections/  (ownership in §10)
└── slides/a.md (A) · slides/b.md (B)   # Marp markdown
```

### 5.2 Ownership and git rules

- **A owns:** everything not listed for B.
- **B owns:** `ducklab/curriculum.py`, `ducklab/models/{cnn,resnet,vit}.py`, `experiments/{bench_models,eda,rq3_architectures,rq4_curriculum}.py`, `tests/{test_models_b,test_curriculum}.py`, `results/{eda,bench,rq3*,rq4*}/`, `figures/{eda,rq3,rq4}_*`, `progress/B.md`, `report/refs_b.bib`, `report/notes/related_work_b.md`, report section files marked B in §10, `slides/b.md`.
- Branches: A works on `a-dev`, B on `b-dev`; both merge into `main` via pull request (or fast-forward) **after pulling main**. Because no file has two owners, merges should never conflict.
- A tags `v0.1-core` on `main` when the core (A1–A8) is done and tested. The interface in §6 is frozen from then on; any later change is additive only (new optional args with defaults) and is noted in `progress/A.md`.

---

## 6. Interface contract (A implements, B codes against it)

```python
# ---------- ducklab/duck.py ----------
def make_duck_mask(size: int = 64) -> torch.Tensor:
    """Binary {0.,1.} float tensor (size, size). Procedurally drawn duck facing left
    (no external image). Also saved to assets/duck.png by A1."""

def load_duck() -> torch.Tensor:          # reads assets/duck.png -> (64, 64) float {0,1}

def as_2d(w: torch.Tensor) -> torch.Tensor:
    """2-D view used for imprinting, scoring and plotting.
    Linear (out, in) -> unchanged.
    Conv2d (o, i, kh, kw) -> w.permute(0, 2, 1, 3).reshape(o*kh, i*kw)
    (so each kernel is a kh x kw tile). Other 2-D params unchanged.
    Returns a copy (do not rely on it being a view)."""

def from_2d(w2d: torch.Tensor, shape: torch.Size) -> torch.Tensor:   # exact inverse of as_2d

def fit_mask(mask: torch.Tensor, shape2d: tuple[int, int]) -> torch.Tensor:
    """Resize mask into shape2d keeping aspect ratio, centered, zero padding,
    nearest-neighbour, result stays binary."""

@dataclass
class Imprint:
    """Everything needed to see the duck again later. Computed once, before training, then fixed."""
    mask2d: torch.Tensor                 # fitted binary mask, shape of as_2d(W)
    method: str
    order: torch.Tensor | None = None    # only for "permute"

def imprint_(param: torch.nn.Parameter, method: str, strength: float | None = None,
             mask: torch.Tensor | None = None, seed: int = 0) -> Imprint:
    """In-place, under torch.no_grad().
    method:
      "permute"   : W unchanged. Default for RQ2-RQ4. Pick a fixed ordering that places the largest
                    initial weights on the duck's pixels (random order inside and outside the duck,
                    seeded). Training is identical to a run without a duck, so the run is its own
                    no-duck control.
      "mask"      : W <- W * M                           (paper's method, default for RQ1; strength ignored).
                    Rows without any duck become dead neurons (34% of fc2) and never train.
      "additive"  : W <- W + s * std(W) * (M - mean(M))  (default s = 2.0). WARNING: raises the spectral
                    norm a lot in wide layers and can break training (§12). Only used in E1.1.
      "magnitude" : W <- W * (1 + s * M)                 (default s = 1.0; duck weights larger)
    M = fit_mask(mask or load_duck(), as_2d(W).shape)."""

def view_2d(w: torch.Tensor, imprint: Imprint | None) -> torch.Tensor:
    """as_2d(w), re-ordered with imprint.order for "permute". Use it for ALL scoring and plotting.
    as_2d(w).flatten()[order].view(shape) is the picture."""

def save_imprints(imprints: dict[str, Imprint], path) ; def load_imprints(path) -> dict[str, Imprint]

# ---------- ducklab/metrics.py ----------
def rmsd(w_t: torch.Tensor, w_0: torch.Tensor) -> float
def rmsd_rel(w_t: torch.Tensor, w_0: torch.Tensor) -> float      # rmsd / std(w_0), comparable across widths
def duck_view(w: torch.Tensor, imprint: Imprint) -> torch.Tensor     # x below: what scores and plots use
def duck_score(w: torch.Tensor, imprint: Imprint) -> float:
    """Pearson correlation between x and mask2d (flattened), where v = view_2d(w, imprint) and
    x = v for "permute" and "additive", |v| for "mask" and "magnitude".
    The starting value depends on the method (pilot: mask ~0.83, permute ~0.77, additive ~0.66,
    magnitude ~0.50), so compare methods by score_kept = score(t) / score(0), never by raw score."""
def duck_ssim(w: torch.Tensor, imprint: Imprint) -> float:
    """SSIM (skimage) between min-max-normalised x (same x as duck_score) and mask2d,
    both downsampled so the longer side is <= 256."""

# ---------- ducklab/data.py ----------
def get_datasets(name: str, subset: int | None = None, seed: int = 0, root: str = "data"):
    """name in {"mnist", "fashion_mnist", "cifar10", "hasyv2"}.
    Add "_unit" (e.g. "hasyv2_unit") to keep pixels in 0..1 instead of normalising them.
    hasyv2 (E1.3 only): https://zenodo.org/records/259444, 32x32, 369 classes, official fold-1 split;
    read straight from the archive and cached as one tensor file.
    Returns (train_ds, test_ds, meta). Both are TensorDataset(x, y), x normalised float32
    with shape (N, C, H, W), y int64. If subset: a fixed seeded random subset of the TRAIN
    set of that size (test set always full). meta = {"in_shape": (C,H,W), "n_classes": int,
    "name": name, "train_indices": LongTensor of original indices}."""

# ---------- ducklab/init.py ----------
def apply_init(model: nn.Module, scheme: str, scale: float = 1.0, zero_bias: bool = True) -> None:
    """scheme in {"glorot_uniform", "glorot_normal", "he_normal", "he_uniform",
    "lecun_normal", "orthogonal", "default"}; applied to every Linear/Conv2d weight
    (and attention in_proj/out_proj weights), then multiplied by scale.
    "default" = leave PyTorch's init, only apply scale. Norm layers are not touched."""

# ---------- ducklab/train.py ----------
@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    optimizer: str = "sgd"          # "sgd" | "adam" | "adamw"
    lr: float = 0.1
    momentum: float = 0.0
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "auto"            # auto -> cuda > mps > cpu
    max_minutes: float = 6.0
    snapshot_epochs: list[int] | None = None   # None -> {0,1,2,5,10,20,50,100,...,last}
    diverge_factor: float = 10.0    # loss spike if train_loss > factor * best so far ...
    diverge_min_loss: float = 0.1   # ... and above this. Diverged = a spike that never recovers (see history)
    early_log_steps: tuple[int, ...] = (10, 50, 100)   # layer metrics inside epoch 1, where much of the change happens
    eval_every: int = 1             # evaluate every k epochs (first and last always); E1.3 uses more

def train(model, train_ds, test_ds, cfg: TrainConfig, duck_layers: dict[str, Imprint | None],
          out_dir: Path, epoch_indices: Callable[[int], Sequence[int]] | None = None,
          run_config: dict | None = None) -> dict:
    """duck_layers: {param_name: Imprint | None} (None = layer is tracked for RMSD only, no duck).
    epoch_indices(e) -> train-set indices for epoch e (1-based), in the exact order to use;
    if None, a seeded random permutation of all indices each epoch.
    Evaluates once BEFORE training (epoch 0) and then every eval_every epochs.
    Writes out_dir/history.json (schema below) and snapshots; returns the history dict.
    Stops on NaN/inf loss ("stopped_early": "nan"; the last logged epoch is the last good one)
    or time budget ("time_budget")."""

# history.json schema
{
  "config": {...all run settings...},
  "epochs": [
    {"epoch": 0, "examples_seen": 0, "train_loss": f, "train_acc": f,
     "test_loss": f, "test_acc": f, "time_s": f,
     "layers": {"<param_name>": {"rmsd": f, "rmsd_rel": f, "duck_score": f|null, "duck_ssim": f|null}}},
    ...
  ],
  "early": [{"step": int, "layers": {...same as above...}}],   # from early_log_steps
  "global_rmsd": [f per logged epoch],   # over all tracked layers (default: every weight matrix, like the paper)
  "spike_epochs": [int],                 # epochs with a loss spike; most recover
  "diverged_epoch": int | null,          # start of a spike lasting to the end (>= 3 evaluations), or NaN
  "stopped_early": null | "nan" | "time_budget"
}
# snapshots: out_dir/snapshots/epoch_XXX.pt = {param_name: as_2d(weight).half()} for duck layers (gitignored)
# out_dir/imprints.pt = {param_name: Imprint} (gitignored), needed by the plots

# ---------- ducklab/runner.py ----------
@dataclass
class DuckSpec:  param: str; method: str = "permute"; strength: float | None = None
@dataclass
class InitSpec:  scheme: str = "glorot_uniform"; scale: float = 1.0

def run_experiment(exp: str, run_id: str, model_fn: Callable[[], nn.Module], dataset: str,
                   subset: int | None, cfg: TrainConfig, ducks: list[DuckSpec],
                   init: InitSpec | None = None, track: list[str] | None = None,
                   epoch_indices=None, extra_config: dict | None = None,
                   resume: bool = True, results_root: Path | None = None) -> Path:
    """Order: seed -> model_fn() -> apply_init (if init) -> imprint ducks -> train().
    Output dir results/<exp>/<run_id>/. Skips if history.json exists (resume);
    raises if that run was made with different settings.
    track: param names to log RMSD for (default: every Linear/Conv2d weight), plus all duck params."""

def run_all(exp: str, runs: dict[str, dict], argv=None) -> argparse.Namespace:
    """Command line for experiment scripts: gives them --quick, --dry-run, --resume/--no-resume, --only TEXT.
    runs = {run_id: keyword arguments of run_experiment, without exp and run_id}.
    --quick writes to results/<exp>_quick (gitignored)."""

# ---------- ducklab/plots.py ----------
def load_histories(exp: str) -> pd.DataFrame          # one row per (run, epoch, layer)
def plot_curves(df, y: str, hue: str, path, x: str = "epoch", logy=False, title=None)
    # filter df to one layer first when y is measured per layer (rmsd, rmsd_rel, duck_score, duck_ssim, score_kept)
def heatmap_grid(run_dirs, param: str, epochs: list[int], path, labels=None, title=None)  # rows=runs, cols=epochs, -1=last
def duck_gif(run_dir, param: str, path)
def init_vs_final_scatter(run_dir, param: str, path, title=None)  # paper Fig. 3 style, 2-D histogram

# ---------- every model file (models/*.py) ----------
def build(**kwargs) -> nn.Module
DEFAULT_DUCK_LAYERS: list[str]   # parameter names (model.named_parameters()) to imprint
```

---

## 7. Experiment specs (exact settings; reduce per §4 only if the budget requires it)

Common: batch 128, no augmentation, test set always full, duck method **`permute`** unless stated (RQ1 uses **`mask`**, like the paper). Every comparison needs a no-duck control: a `permute` run already is one. Run ids encode the settings, e.g. `w512_mask_s0`. Report `rmsd_rel` and `score_kept` next to raw values. Run scripts as modules from the repo root: `python -m experiments.<name>`.

### RQ1 — replication (A)
- **E1.1 imprint methods** — `experiments/rq1_imprint_methods.py`. MLP 784-512-512-10, Glorot-uniform, zero bias, SGD lr 0.1, Fashion-MNIST subset 20k, 30 epochs. Methods {permute (= no-duck control), mask, additive, magnitude}, duck in `fc1.weight` and `fc2.weight`, seeds {0, 1} → 8 runs. Plus **does the probe disturb training?**: width 1024, duck in `fc2.weight` only, {permute, additive}, seeds {0, 1, 2} → 6 runs; also log the spectral norm of `fc2.weight` right after the imprint.
- **E1.2 width sweep** — `experiments/rq1_width_sweep.py`. Same MLP with widths {32, 64, 128, 256, 512, 1024}, **mask** method in `fc2.weight` (hidden × hidden, like the paper), Fashion-MNIST subset 10k, 150 epochs (the overfitting regime; about 15 min in total), seeds {0, 1} → 12 runs. Expect gradual fading with smaller width, and short loss spikes that recover, not lasting divergence. Plus MNIST check: widths {64, 512}, seed 0 → 2 runs.
- **E1.3 HASYv2 divergence** — `experiments/rq1_hasy.py` (the §4 exception, run in the background). MLP 1024-w-w-369, full fold-1 training set, **mask** in `fc2.weight`, SGD lr 0.1, 500 epochs, `eval_every=5`, seed 0 → 3 runs: width 225 (should diverge) and 512 (should not) with pixels from 0 to 1 (`hasyv2_unit`), and width 225 with standardised pixels (`hasyv2`). The paper does not state its pixel scaling; in a 30-epoch pilot 0 to 1 matched its curves better. If 225 does not diverge within 500 epochs, report that. **Optional**, only if it does: rerun 225 with lr 0.05, and with the loss computed in float64, to see which one removes the divergence. Note that Keras clips probabilities at 1e-7, so the paper's plateau near 16 may look different in PyTorch.
- **Outputs:** `figures/rq1_heatmaps_methods.png` (rows=method, cols=epochs 0/1/5/final), `rq1_heatmaps_widths.png`, `rq1_loss_vs_epoch.png`, `rq1_rmsd_vs_epoch.png`, `rq1_duckscore_vs_epoch.png`, `rq1_init_vs_final_w64.png` and `_w512.png`, `rq1_duck_w512.gif`, `rq1_duck_w64.gif`, `rq1_probe_disturbance.png` (accuracy by method at width 1024), `rq1_hasy_loss.png`, `rq1_hasy_rmsd.png`, `rq1_hasy_duckscore.png`, `rq1_hasy_heatmaps.png`; `results/rq1/summary.csv` (run, final train/test loss & acc, final RMSD, duck_score final and final/initial ratio, diverged_epoch); `results/rq1/FINDINGS.md`: what reproduced, what didn't, with numbers.

### RQ2 — initialization (A)
- `experiments/rq2_init_sweep.py`. MLP widths {128, 1024}, Fashion-MNIST subset 20k, 20 epochs, SGD lr 0.1, `permute` duck in `fc2.weight`. Schemes {glorot_uniform, he_normal, lecun_normal, orthogonal} × scales {0.25, 1, 4}, seed 0; plus seed 1 for scale 1 → 32 runs (~30–60 s each). Diverged/NaN runs are results, not errors (the pilot already gave NaN for Glorot, width 1024, scale 4).
- **Outputs:** `figures/rq2_acc_grid.png` and `rq2_survival_grid.png` (heatmap: scheme × scale, one panel per width), `rq2_acc_vs_survival.png` (scatter), `rq2_curves_scale.png` (test acc vs epoch by scale); `results/rq2/summary.csv` incl. epochs to reach 80% test accuracy; `results/rq2/FINDINGS.md`.
- **Optional E2.2** (only if B's `models/cnn.py` is merged and time allows): CNN on Fashion-MNIST subset 20k, 8 epochs, the 4 schemes at scale {0.5, 1, 2}.

### RQ3 — architectures & optimizers (B)
- Models (B1):
  - `cnn`: conv(1→32,3,pad1)-ReLU-maxpool-conv(32→64,3,pad1)-ReLU-maxpool-fc(64·7·7→128)-ReLU-fc(128→10); `in_channels` arg so it also runs on CIFAR (then fc in = 64·8·8). `DEFAULT_DUCK_LAYERS = ["conv2.weight", "fc1.weight"]`.
  - `resnet8`: CIFAR-style ResNet: stem conv 3→16, three stages (16, 32, 64 channels) × 1 BasicBlock each, BatchNorm, global avg pool, fc(64→10). `DEFAULT_DUCK_LAYERS = ["layer1.0.conv1.weight", "layer3.0.conv2.weight", "fc.weight"]`.
  - `vit_tiny`: patch 4 on 32×32 (64 patches), dim 128, depth 4, heads 4, MLP 256, learned pos-emb, CLS token, pre-norm; write attention by hand with a `qkv` Linear(128→384) so it has an imprintable 2-D weight. `DEFAULT_DUCK_LAYERS = ["blocks.0.attn.qkv.weight", "blocks.3.attn.qkv.weight", "blocks.3.mlp.fc1.weight"]`.
- `experiments/rq3_architectures.py`:
  - cnn: Fashion-MNIST subset 20k, 8 epochs; resnet8 and vit_tiny: CIFAR-10 subset 10k, 10 epochs.
  - Variants per model: `permute_sgd` (also the no-duck control), `permute_adam`, `permute_sgd_wd` (wd 5e-4), `mask_sgd` (a duck that really changes the weights). SGD = lr 0.05, momentum 0.9 (cnn, resnet8); ViT SGD = lr 0.05 momentum 0.9 and Adam = AdamW lr 1e-3. `default` init (PyTorch) at scale 1.
  - Seeds: {0, 1} for cnn, {0} for resnet8 and vit_tiny. → 16 runs. **Optional** `permute_muon` for one model: Depue reports that Muon erases the picture, unlike the other optimizers.
- **Outputs:** `figures/rq3_heatmaps_<model>.png` (rows = duck layers, cols = epochs 0/1/final), `rq3_survival_by_layer.png` (bar: final/initial duck score per layer per variant), `rq3_acc_by_variant.png`, `rq3_rmsd_vs_epoch.png`; `results/rq3/summary.csv`; `results/rq3/FINDINGS.md`. Note that low accuracy of ViT on 10k CIFAR images is expected and fine; we compare variants against each other.
- **Optional E3.2** (only if time and download allowed): torchvision ResNet-18 ImageNet-pretrained, `permute` duck in `fc.weight` and `layer4.1.conv2.weight`, fine-tune on CIFAR-10 subset 5k at 32×32 for 2 epochs. Question: does fine-tuning erase a duck planted in pretrained weights?

### RQ4 — curriculum learning (B)
- **Difficulty scores** (`curriculum.py`, B2): split the training subset into 2 halves; train a small MLP (in→128→10, Adam lr 1e-3, 3 epochs) on each half and score the other half with per-example cross-entropy (cross-fitting). Lower loss = easier. Save scores to `results/rq4/scores_<dataset>.npy`.
- **Pacing:** epoch `e` of `E` uses the fraction `f(e) = min(1, f0 + (1 − f0) · (e − 1) / (ramp · E))`, `f0 = 0.2`, `ramp = 0.5`, of the training set:
  - `curriculum`: the easiest `f(e)` fraction · `anti`: the hardest `f(e)` fraction · `random_paced`: a random `f(e)` fraction (same example count as curriculum) · `standard`: all data every epoch.
  - Within an epoch, the selected indices are shuffled (seeded).
- `experiments/rq4_curriculum.py`: models MLP width 256 (A's `models/mlp.py`, SGD lr 0.1, 15 epochs) and cnn (SGD lr 0.05 m 0.9, 8 epochs), Fashion-MNIST subset 20k, `permute` duck in default layers, 4 orderings × seeds {0, 1} → 16 runs. **Short-budget variant:** MLP only, 3 epochs, 4 orderings × 2 seeds → 8 runs.
- **Compare by `examples_seen`, not epochs** (paced runs see fewer examples per epoch).
- **Outputs:** `figures/rq4_acc_vs_examples.png`, `rq4_rmsd_vs_examples.png`, `rq4_survival_by_ordering.png`, `rq4_easy_hard_examples.png` (grid of 16 easiest and 16 hardest images); `results/rq4/summary.csv`; `results/rq4/FINDINGS.md`.
- **Optional:** same with 20% random label noise (where curricula are reported to help most).

---

## 8. Person A — roadmap and tasks

Estimated: ~2–3 h of Claude coding + ~1.5 h of laptop runs. **Do A0–A8 first and fast: B's experiments wait for `v0.1-core`.**

- [ ] **A0 — Init repo** (~15 min)
  - [HUMAN] Create the public GitHub repo (done: https://github.com/giulia223/DuckInNeuralNetworks); add Silviu as collaborator; send Silviu the URL.
  - Create the layout from §5.1: `requirements.txt` (torch, torchvision, numpy, pandas, matplotlib, scikit-image, imageio, tqdm, pytest), `pytest.ini`, `.gitignore` (`data/`, `results/**/snapshots/`, `__pycache__/`, `.venv/`, `*.pt`, LaTeX build files), `README.md` (title, one-paragraph summary from §2–3, setup: `python -m venv .venv && pip install -r requirements.txt`, "Reproduce" section to be filled later), empty `ducklab/__init__.py`, `ducklab/models/__init__.py`, `progress/A.md`, `progress/B.md` (each a copy of that person's task list with checkboxes; B maintains B.md afterwards), `report/`, `slides/`, `figures/`, `results/`. Keep this file at `docs/PROJECT.md`.
  - Commit `A0: repo skeleton`, push to `main`, create branch `a-dev`.
  - DoD: `git clone` + `pip install -r requirements.txt` + `pytest` works (one import test, because pytest exits with an error when it finds no tests).
- [ ] **A1 — `ducklab/duck.py`** per §6. Procedural duck on a 64×64 canvas (x = column, y = row): body ellipse center (36, 42) radii (20, 12); head circle center (20, 22) r 9; neck ellipse center (24, 32) radii (6, 8); beak triangle (12, 20), (3, 23), (12, 26); tail triangle (52, 36), (61, 28), (55, 44); eye circle (18, 19) r 2 cleared to 0. Save `assets/duck.png`, then **look at the image** and adjust until it clearly reads as a duck. Tests: `as_2d`/`from_2d` round trip for Linear and Conv shapes; `fit_mask` output is binary with the right shape; each imprint method changes the weights as specified (mask zeros outside, additive mean ≈ unchanged, magnitude doubles inside, permute leaves W bit-identical and `view_2d` shows the duck).
- [ ] **A2 — `ducklab/data.py`** per §6 (torchvision download to `data/`, normalise with dataset mean/std, cache tensors). Test: shapes and subset determinism (same seed → same indices). `hasyv2` can wait until A10b.
- [ ] **A3 — `ducklab/init.py`** per §6. Test: after `glorot_uniform` the weight std ≈ `sqrt(2/(fan_in+fan_out))`; scale multiplies std.
- [ ] **A4 — `ducklab/models/mlp.py`**: `build(in_dim=784, width=512, n_classes=10)` → Flatten, `fc1` (in→w), ReLU, `fc2` (w→w), ReLU, `fc3` (w→10). `DEFAULT_DUCK_LAYERS = ["fc2.weight"]`. Test forward shape.
- [ ] **A5 — `ducklab/metrics.py`** per §6. Tests: `rmsd(w, w) == 0`; on a large Glorot-uniform matrix `duck_score` is 0.83 ± 0.02 right after a mask imprint (not 1: weights inside the duck still vary) and 0.77 ± 0.02 for permute; ≈ 0 for random weights without a duck; `rmsd_rel` unchanged when W and W₀ are scaled together.
- [ ] **A6 — `ducklab/train.py` + `ducklab/runner.py`** per §6, incl. epoch-0 evaluation, `examples_seen`, divergence flag, NaN stop, time guard, snapshots, resume. Test: 1-epoch run on 512 random samples writes a valid `history.json`; a custom `epoch_indices` is respected (examples_seen matches); a `permute` run and a run without a duck give identical losses.
- [ ] **A7 — `ducklab/plots.py`** per §6 (matplotlib only; heatmaps always through `view_2d`, with a diverging colormap centered at 0 for permute/additive, grayscale |W| for mask/magnitude; GIF via imageio, 1 frame per snapshot).
- [ ] **A8 — `experiments/smoke.py`** + tag: MLP width 256, Fashion-MNIST subset 2k, 3 epochs, mask duck → saves `figures/smoke_duck.png` (heatmap epochs 0 and 3). Must finish in < 1 min. Then: `pytest` green → merge `a-dev` into `main` → `git tag v0.1-core && git push --tags` → write "core ready" in `progress/A.md` and **[HUMAN] tell B**.
- [ ] **A9 — RQ1 E1.1** script + `--quick` check + `--dry-run` estimate + full run.
- [ ] **A10 — RQ1 E1.2** script + check + estimate + full run (the longest A run; if > 40 min reduce per §4).
- [ ] **A10b — RQ1 E1.3 HASYv2**: `hasyv2` loader, script, `--quick` check, then the 2 long runs in the background (start them early; they can run while writing).
- [ ] **A11 — RQ1 figures, `summary.csv`, `FINDINGS.md`** (compare explicitly with the paper's claims in §2.1).
- [ ] **A12 — RQ2** script + run + figures + `summary.csv` + `FINDINGS.md`.
- [ ] **A13 — (optional) E2.2** CNN init sweep, after B's `cnn.py` is on `main`.
- [ ] **A14 — Preliminary report (due Dec 12)** — needs B7 (by Dec 11 evening).
  - [HUMAN] In Overleaf: Menu → Download → Source for the template; put `acl.sty` and `acl_natbib.bst` in `report/`.
  - Write `report/prelim.tex` from the template (Appendix A) with title, both authors, and sections covering the instructors' 5 points (§1.2): related work (`prelim_a.tex`: paper summary + init/lazy-training related work), data & EDA and compute (`\input{sections/prelim_b}`), modeling strategy + metrics (from §3, §6, §7), first results (A8/A9 figures if available, else smoke figure), questions & bottlenecks (§11). Bibliography `refs_a,refs_b`. Compile (Overleaf or `latexmk -pdf`) and check it is ≥ 2 pages.
  - [HUMAN] Upload the PDF to the instructors' link and email them with the repo URL and the questions in §11.
- [ ] **A15 — Final report, A's sections** (see §10) + `refs_a.bib` (verify every entry; add DOIs/URLs).
- [ ] **A16 — `slides/a.md`** (Marp, 5–6 slides): the paper in one slide, the duck method, RQ1 results (GIF/heatmaps), RQ2 result, one takeaway.
- [ ] **A17 — Final assembly** (after S3): merge B's work, write `main.tex` with all `\input`s, draft `04_conclusions.tex` (leave [HUMAN] parts), complete the README "Reproduce" section (one command per figure, expected run time on a laptop), compile, check that every figure in the report exists in `figures/`. Remove the `review` option.

## 9. Person B — roadmap and tasks

Estimated: ~2–3 h of Claude coding + ~1.5–2 h of laptop runs. **B0–B4 and B7 do not depend on A's code; start them immediately.**

- [ ] **B0 — Setup** (~5 min): [HUMAN] accept the GitHub invite. Clone, create venv, `pip install -r requirements.txt`, branch `b-dev`. If A0 is not pushed yet, start B1–B4 in a local folder and move the files in once it is.
- [ ] **B1 — Models** `ducklab/models/cnn.py`, `resnet.py`, `vit.py` per §7 RQ3, each with `build(**kw)` and `DEFAULT_DUCK_LAYERS` (names must exist in `named_parameters()`). Tests in `tests/test_models_b.py`: forward shapes on (2, C, H, W); every name in `DEFAULT_DUCK_LAYERS` exists and is 2-D or 4-D; parameter counts printed.
- [ ] **B2 — `ducklab/curriculum.py`** (pure PyTorch, no dependency on A's code):
  ```python
  def difficulty_scores(x: Tensor, y: Tensor, n_classes: int, seed: int = 0) -> np.ndarray  # cross-fit, §7 RQ4
  def make_epoch_indices(scores: np.ndarray, ordering: str, epochs: int,
                         f0: float = 0.2, ramp: float = 0.5, seed: int = 0) -> Callable[[int], list[int]]
  # ordering in {"curriculum", "anti", "random_paced", "standard"}; epochs are 1-based
  ```
  Tests: fractions follow `f(e)`; curriculum picks the lowest scores; anti picks the highest; random_paced has the same count as curriculum; standard returns a permutation of all indices; deterministic with seed.
- [ ] **B3 — `experiments/bench_models.py`**: time 1 training epoch of each model (mlp from A once available; cnn, resnet8, vit_tiny) on the §7 subset sizes on this laptop with a plain loop; save `results/bench/bench.csv` and use it to confirm/adjust §7 settings to the §4 budget. Note the laptop CPU/GPU in the CSV.
- [ ] **B4 — `experiments/eda.py`** (uses torchvision directly): for MNIST, Fashion-MNIST, CIFAR-10: train/test sizes, class counts, pixel mean/std per channel, one sample grid per dataset (2 rows × 10 classes) → `figures/eda_<dataset>.png`, `results/eda/eda.md` (table). Also make `figures/eda_duck_preview.png` only if `assets/duck.png` exists (else skip).
- [ ] **B5 — Related work (B part)**: verify (web search) and add to `report/refs_b.bib`: Bengio et al. 2009, Hacohen & Weinshall 2019, Wu, Dyer & Neyshabur 2021, Zhang, Bengio & Singer 2022 (JMLR), He et al. 2016, Dosovitskiy et al. 2021, plus 1–2 sources on Vaucanson's Digesting Duck. Write `report/notes/related_work_b.md` (3–5 sentences per paper, in our own words).
- [ ] **B6 — RQ3** *(needs v0.1-core)*: `experiments/rq3_architectures.py` with `--quick/--dry-run/--resume`, using `run_experiment`; run; figures; `results/rq3/summary.csv`; `FINDINGS.md`.
- [ ] **B7 — Preliminary input (by Dec 11 evening)**: `report/sections/prelim_b.tex`: datasets + EDA table/figure, compute available (bench numbers), the RQ3/RQ4 plan, curriculum related work in 1 paragraph. Push to `main` and **[HUMAN] tell A**.
- [ ] **B8 — RQ4** *(needs v0.1-core)*: compute scores, `experiments/rq4_curriculum.py`, run main + short-budget variants; figures incl. easy/hard grid; `summary.csv`; `FINDINGS.md`.
- [ ] **B9 — Final report, B's sections** (§10).
- [ ] **B10 — `slides/b.md`** (Marp, 5–6 slides): the Vaucanson hook, architectures + where the duck survives (RQ3), curriculum result (RQ4), comparison table, one takeaway.

### Dependencies and sync points

| Sync | When | What |
|---|---|---|
| S1 `v0.1-core` | A, after A8 (first ~1–1.5 h) | B6, B8 unblocked |
| S2 prelim inputs | Dec 11 evening | B7 on `main` → A14 compiles and submits by Dec 12 |
| S3 results freeze | when A12 and B8 are done | both `FINDINGS.md` final → write report sections, A17 |
| S4 final | before Jan 18 | report PDF + slides + repo link sent |

Only cross-dependencies: B6/B8 need S1; B8 uses A's `models/mlp.py`; A13 (optional) needs B1; A14 needs B7; A17 needs B9. Everything else is independent.

---

## 10. Report plan (`report/sections/`)

| File | Owner | Content |
|---|---|---|
| `00_abstract.tex` | A (last) | ~150 words: question, duck probe, models, headline numbers |
| `01a_intro.tex` | A | problem, why a duck, why we chose it, summary of approach, **contribution list per member** (from §3) |
| `01b_related_init.tex` | A | base paper in detail, lazy training/NTK, init schemes, distance-from-init, lottery tickets |
| `01c_related_curriculum_history.tex` | B | curriculum learning, re-init robustness, ResNet/ViT, Vaucanson's duck |
| `01d_not_understood.tex` | **[HUMAN] both** | what we did not understand in the paper (candidates: their Appendix B fitting method, why mid-size nets diverge at lr 0.1, why the loss then stays flat near 16, the "relative age effect" analogy) |
| `01e_learned_a.tex` / `01e_learned_b.tex` | **[HUMAN] each** | what I learned, what I want to learn next |
| `02a_setup_data.tex` | B | repo link, tools, datasets + EDA, hardware, training times (from histories + bench), tricks (BatchNorm in ResNet, weight decay, none else) |
| `02b_duck_method.tex` | A | imprint methods (figure of the duck mask) and why `permute` is the default, `as_2d`, metrics with formulas |
| `02c_results_rq1_rq2.tex` | A | RQ1, RQ2 figures + tables, comparison with the paper |
| `02d_results_rq3_rq4.tex` | B | RQ3, RQ4 figures + tables |
| `03_limitations_a.tex` / `03_limitations_b.tex` | A / B | small models/datasets, few seeds, shortened training vs. paper's 1,000 epochs, duck score depends on imprint method, one difficulty heuristic, laptop compute |
| `04_conclusions.tex` | A drafts, **[HUMAN] both** finish | what we'd do differently, improvements, did we like it, what we learned, course suggestions |

Writing rules for Claude: English; every number must come from `results/**/summary.csv` or `history.json`; every figure from `figures/`; cite with `\citet` / `\citep`; no invented references.

## 11. Open questions / bottlenecks to send to the instructors

- Is the duck a specific reference (Will Depue's smiley-face posts? Vaucanson?), or is any picture fine? Do you want a particular duck image?
- "Consider curriculum learning": is data ordering (easy→hard) what you have in mind?
- Is our scope (RQ1–RQ4, 2 people) right, or should we drop the ViT or the curriculum part?
- We run on laptops, so training is much shorter than the paper's 1,000 epochs (except for a 150-epoch width sweep on a 10k subset, and two 500-epoch HASYv2 runs, the only dataset where the paper saw divergence). Is that acceptable?
- Is it fine that the duck is visible through a fixed reordering of the weights, chosen before training, so that it cannot affect training?

---

## 12. Change log

**Dec 10, 2026 (A)**, before `v0.1-core`. Evidence and caveats are in `report/notes/notes_a.md`; the pilot numbers are for planning only and must be re-measured with `ducklab`.

| Change | Why | Affects B? |
|---|---|---|
| Default duck method is `permute` (RQ1: `mask`) instead of `additive` s=2 | Pilot, width 1024, 10 epochs, seeds 0/1/2: additive 0.553 / 0.831 / 0.590 test accuracy vs. 0.848 / 0.842 / 0.801 without a duck. Full runs (30 epochs): nearly catches up with a duck in one layer, but one of two seeds never learned with ducks in two layers (`results/rq1/FINDINGS.md`) | **Yes:** RQ3 and RQ4 |
| `Imprint` object and `view_2d`; `duck_score` / `duck_ssim` take an `Imprint` | `permute` must remember its ordering | **Yes**, if B calls the metrics directly; `run_experiment` is used as before |
| RQ3 variants: the no-duck run is replaced by `mask_sgd` for every model; run count corrected to 16 (the old list added up to 17, not 13) | A `permute` run is already the no-duck control | **Yes:** RQ3 |
| `rmsd_rel`, `score_kept`, early logging in epoch 1, all weight matrices tracked by default | Raw RMSD and raw scores are not comparable across widths and methods; much of the change happens early | No extra work |
| New E1.3 on HASYv2, with an exception to the compute rules | The paper's divergence appears only there | No |
| `max_minutes` ignores time the laptop spends asleep; `"<dataset>_unit"` names keep pixels in 0..1 | Overnight runs; the paper does not state its pixel scaling | No, only additions |
| A5 test expects 0.83, not 1 | Weights inside the duck still vary | No |
| `spike_epochs` added; `diverged_epoch` now means the loss never recovers | The old rule (one epoch above 10× the best loss) marked healthy Fashion-MNIST runs as diverged | Only if B reads these fields |
| `run_all` gives every script its command-line options | Same behaviour in all scripts | Use it in B6 and B8 |
| Thread count `min(8, cpu_count)` | All 20 threads were slower on A's laptop | Use it in B3 |

---

## Appendix A — Report template (as given; the Overleaf original is at https://www.overleaf.com/read/dfsmrfysqdgb#de94a7)

```latex
% This must be in the first 5 lines to tell arXiv to use pdfLaTeX, which is strongly recommended.
\pdfoutput=1
% In particular, the hyperref package requires pdfLaTeX in order to break URLs across lines.

\documentclass[11pt]{article}

% Remove the "review" option to generate the final version.
\usepackage[review]{acl}

% Standard package includes
\usepackage{times}
\usepackage{latexsym}

% For proper rendering and hyphenation of words containing Latin characters (including in bib files)
\usepackage[T1]{fontenc}
% For Vietnamese characters
% \usepackage[T5]{fontenc}
% See https://www.latex-project.org/help/documentation/encguide.pdf for other character sets

% This assumes your files are encoded as UTF8
\usepackage[utf8]{inputenc}

% This is not strictly necessary, and may be commented out,
% but it will improve the layout of the manuscript,
% and will typically save some space.
\usepackage{microtype}

% If the title and author information does not fit in the area allocated, uncomment the following
%
%\setlength\titlebox{<dim>}
%
% and set <dim> to something 5cm or larger.

\title{Instructions for Submitting a \\ Project Description to the \\
Archaeology of Intelligent Machines \\
		\hfill \\
		\hfill \\
		\small{Year}}

  \author{First Author \\
  \texttt{email} \\\And
  Second Author \\
  \texttt{email}  \\\And 
  Third Author \\
  \texttt{email} \\\And 
  Fourth Author \\
  \texttt{email} \\
  \texttt{@s.unibuc.ro}
  }

\begin{document}
\maketitle
\begin{abstract}
\textbf{Important to read:} this document is the template that contains the report of your project. The abstract contains a short summary of your theme and report. It is important to submit the description in English and to write at least two pages. If you have difficulties in writing in English, Romanian may also be used. It is mandatory to add an Abstract, Sections \ref{section:intro}, \ref{section:approach}, \ref{section:limitations}, \ref{section:conclusions}, and References.
\end{abstract}


\section*{How to start}
\begin{enumerate}
	\item gather some colleagues and make a team of \textbf{maximum 3 people}
	\item choose a topic that you would like to research (see the project list on the website or propose your own)
	\item make sure your topic does not overlap with other topics that are in progress and that have been chosen by your colleagues
	\item email Sergiu, Sasha, Mircea to announce your team, your proposal and to discuss how to approach it
	\item after you obtain the approval, start working on it
	\item prepare the project, the report (using this template), and a presentation
	\item place everything in a digital storage space somewhere: a git repo, a google drive, some file on a server etc.; don't send large files by email, send only URLs
	\item current deadline \textbf{December 12} mid-term; January 18 (to finalize most of the projects)
\end{enumerate}

\section*{Evaluation Criteria}
Project members are evaluated individually. If there's a person who did not have any contribution to the project, they risk failing the course.
\begin{enumerate}
	\item 25\% project complexity
    \item 25\% open-source code to reproduce the results
	\item 25\% the quality of this report in English using the current template 
	\item 25\% how you talk about / present your contribution per individual member (each member must say something), contribution to the project is measured per individual member and should be highlighted in the report
\end{enumerate}

\subsubsection*{What is this thing called "contribution"?}
You may create something new, extend something already created, or understand $\rightarrow$ teach $\rightarrow$ present something that already exists \textbf{in relation to topics discussed in class}. 

Use your imagination. Below are a few examples:
\begin{enumerate}
	\item creates something from scratch (code, data, resources, evaluation)
	\item add something new to an existing idea, extend it in some way
	\item implement an existing idea that does not have open-source or reproducible code; make it reproducible, add clear instructions
	\item take an existing idea and make a detailed presentation for other people to understand, analyze its building blocks, present each part in details; think of this as a standalone tutorial
	\item take an existing idea and compile a survey of all the things that have been tried in literature (read all the possible literature and summarize it)
\end{enumerate}


Archaeology of Intelligent Machines is an experimental course, there's no good or bad topic that you can choose, you may go deeply into the underlying mathematical foundations of an algortighm, in its history, or in its contemporary socio-political impact.




\newpage

\section{Introduction}
\label{section:intro}

\textbf{This section is mandatory in your report.} In the introduction make sure to cover the following parts:
\begin{itemize}
	\item what is the problem that we are trying to solve
	\item a bullet point list of contributions that we made, per each member
	\item a summary of the approach
	\item why we chose to approach this project
	\item what other research has been done on this idea
	\item citations with previous work like this \cite{Aho:72} and mention in a paragraph what the previous work is about
	\item if your project's aim is to reproduce an existing paper, you \textbf{must}:
	\subitem - try to understand as much as possible what has been done in the paper
	\subitem - highlight what you \textbf{did not} understand from the approach\footnote{It's okay \textbf{not} to know and to admit it (don't be afraid, you will not be evaluated based on what you did not understand.)}
	\item each author must mention what they learned and what they would want to learn in the future, related to this project
\end{itemize}



\section{Approach}
\label{section:approach}

\textbf{This section is mandatory in your report.}  In this section you must describe the approach you have taken to create this project.
Make sure to explain every step in the process, just like you would explain it to your younger self or someone who does not know anything about the topic.

Cover at least the following aspects:
\begin{enumerate}
 	\item a link to a git /drive repository where your code/data is located
	\item what software tools you have used
	\item how long did the training / processing took?
	\item what kind of machine learning / deep learning tools you used and what architecture
	\item what tricks you tried (gradient clipping, batch normalization), if any
	\item an evaluation report of your method
	\item insert tables, images\footnote{if you take images from the web or from an external source, please cite the source appropriately}, or anything that may convince a reader about the validity of your work
\end{enumerate}

\section{Limitations}
\label{section:limitations}
\textbf{This section is mandatory in your report.}
While we are open to different types of limitations, just mentioning that a set of results have been shown for English only probably does not reflect what we expect. In addition, limitations such as low scalability, the requirement of large GPU resources, or other things that inspire crucial further investigation are welcome. 

\section{Conclusions and Future Work}
\label{section:conclusions}

\textbf{This section is mandatory in your report}, but it is more informal, don't be afraid to be honest, the evaluation will biased positively by your honesty. 
Try to cover some of the following aspects:
\begin{itemize}
	\item now that we did this project, is there anything we could have done different?
	\item is there any way of improving this project?
	\item did we like this project or not? (seriously)
	\item did we learn anything new by doing this?
	\item suggestions for future projects at this course
	\item how could things have been more enjoyable?
\end{itemize}


\newpage


\section{About this template}

The templates include the \LaTeX{} source of this document (\texttt{acl.tex}),
the \LaTeX{} style file used to format it (\texttt{acl.sty}),
an ACL bibliography style (\texttt{acl\_natbib.bst}),
an example bibliography (\texttt{custom.bib}),
and the bibliography for the ACL Anthology (\texttt{anthology.bib}).



\subsection{Compiling \LaTeX{}}

To produce a PDF file, pdf\LaTeX{} is strongly recommended (over original \LaTeX{} plus dvips+ps2pdf or dvipdf). Xe\LaTeX{} also produces PDF files, and is especially suitable for text in non-Latin scripts.

Use any engine, including overleaf to generate a pdf file. Use that pdf file to submit your final project.

\subsection{Preamble}

The first line of the file must be
\begin{quote}
	\begin{verbatim}
	\documentclass[11pt]{article}
	\end{verbatim}
\end{quote}

To load the style file in the review version:
\begin{quote}
	\begin{verbatim}
	\usepackage[review]{acl}
	\end{verbatim}
\end{quote}
For the final version, omit the \verb|review| option:
\begin{quote}
	\begin{verbatim}
	\usepackage{acl}
	\end{verbatim}
\end{quote}

To use Times Roman, put the following in the preamble:
\begin{quote}
	\begin{verbatim}
	\usepackage{times}
	\end{verbatim}
\end{quote}
(Alternatives like txfonts or newtx are also acceptable.)

Please see the \LaTeX{} source of this document for comments on other packages that may be useful.

Set the title and author using \verb|\title| and \verb|\author|. Within the author list, format multiple authors using \verb|\and| and \verb|\And| and \verb|\AND|; please see the \LaTeX{} source for examples.

By default, the box containing the title and author names is set to the minimum of 5 cm. If you need more space, include the following in the preamble:
\begin{quote}
	\begin{verbatim}
	\setlength\titlebox{<dim>}
	\end{verbatim}
\end{quote}
where \verb|<dim>| is replaced with a length. Do not set this length smaller than 5 cm.

\subsection{Document Body}

\subsection{Footnotes}

Footnotes are inserted with the \verb|\footnote| command.\footnote{This is a footnote.}

\subsection{Tables and figures}

See Table~\ref{tab:accents} for an example of a table and its caption.
\textbf{Do not override the default caption sizes.}

\begin{table}
	\centering
	\begin{tabular}{lc}
		\hline
		\textbf{Command} & \textbf{Output}\\
		\hline
		\verb|{\"a}| & {\"a} \\
		\verb|{\^e}| & {\^e} \\
		\verb|{\`i}| & {\`i} \\ 
		\verb|{\.I}| & {\.I} \\ 
		\verb|{\o}| & {\o} \\
		\verb|{\'u}| & {\'u}  \\ 
		\verb|{\aa}| & {\aa}  \\\hline
	\end{tabular}
	\begin{tabular}{lc}
		\hline
		\textbf{Command} & \textbf{Output}\\
		\hline
		\verb|{\c c}| & {\c c} \\ 
		\verb|{\u g}| & {\u g} \\ 
		\verb|{\l}| & {\l} \\ 
		\verb|{\~n}| & {\~n} \\ 
		\verb|{\H o}| & {\H o} \\ 
		\verb|{\v r}| & {\v r} \\ 
		\verb|{\ss}| & {\ss} \\
		\hline
	\end{tabular}
	\caption{Example commands for accented characters, to be used in, \emph{e.g.}, Bib\TeX{} entries.}
	\label{tab:accents}
\end{table}

\subsection{Hyperlinks}

Users of older versions of \LaTeX{} may encounter the following error during compilation: 
\begin{quote}
	\tt\verb|\pdfendlink| ended up in different nesting level than \verb|\pdfstartlink|.
\end{quote}
This happens when pdf\LaTeX{} is used and a citation splits across a page boundary. The best way to fix this is to upgrade \LaTeX{} to 2018-12-01 or later.

\subsection{Citations}

\begin{table*}
	\centering
	\begin{tabular}{lll}
		\hline
		\textbf{Output} & \textbf{natbib command} & \textbf{Old ACL-style command}\\
		\hline
		\citep{Gusfield:97} & \verb|\citep| & \verb|\cite| \\
		\citealp{Gusfield:97} & \verb|\citealp| & no equivalent \\
		\citet{Gusfield:97} & \verb|\citet| & \verb|\newcite| \\
		\citeyearpar{Gusfield:97} & \verb|\citeyearpar| & \verb|\shortcite| \\
		\hline
	\end{tabular}
	\caption{\label{citation-guide}
		Citation commands supported by the style file.
		The style is based on the natbib package and supports all natbib citation commands.
		It also supports commands defined in previous ACL style files for compatibility.
	}
\end{table*}

Table~\ref{citation-guide} shows the syntax supported by the style files.
We encourage you to use the natbib styles.
You can use the command \verb|\citet| (cite in text) to get ``author (year)'' citations, like this citation to a paper by \citet{Gusfield:97}.
You can use the command \verb|\citep| (cite in parentheses) to get ``(author, year)'' citations \citep{Gusfield:97}.
You can use the command \verb|\citealp| (alternative cite without parentheses) to get ``author, year'' citations, which is useful for using citations within parentheses (e.g. \citealp{Gusfield:97}).

\subsection{References}

\nocite{Ando2005,borschinger-johnson-2011-particle,andrew2007scalable,rasooli-tetrault-2015,goodman-etal-2016-noise,harper-2014-learning}

The \LaTeX{} and Bib\TeX{} style files provided roughly follow the American Psychological Association format.
If your own bib file is named \texttt{custom.bib}, then placing the following before any appendices in your \LaTeX{} file will generate the references section for you:
\begin{quote}
	\begin{verbatim}
	\bibliographystyle{acl_natbib}
	\bibliography{custom}
	\end{verbatim}
\end{quote}

You can obtain the complete ACL Anthology as a Bib\TeX{} file from \url{https://aclweb.org/anthology/anthology.bib.gz}.
To include both the Anthology and your own .bib file, use the following instead of the above.
\begin{quote}
	\begin{verbatim}
	\bibliographystyle{acl_natbib}
	\bibliography{anthology,custom}
	\end{verbatim}
\end{quote}

Please see Section~\ref{sec:bibtex} for information on preparing Bib\TeX{} files.

\subsection{Bib\TeX{} Files}
\label{sec:bibtex}

Unicode cannot be used in Bib\TeX{} entries, and some ways of typing special characters can disrupt Bib\TeX's alphabetization. The recommended way of typing special characters is shown in Table~\ref{tab:accents}.

Please ensure that Bib\TeX{} records contain DOIs or URLs when possible, and for all the ACL materials that you reference.
Use the \verb|doi| field for DOIs and the \verb|url| field for URLs.
If a Bib\TeX{} entry has a URL or DOI field, the paper title in the references section will appear as a hyperlink to the paper, using the hyperref \LaTeX{} package.




\section*{Acknowledgements}
No need to add this to your project, but this template is keeping it to give the right credits.

This document has been adapted
by Steven Bethard, Ryan Cotterell and Rui Yan
from the instructions for earlier ACL and NAACL proceedings, including those for 
ACL 2019 by Douwe Kiela and Ivan Vuli\'{c},
NAACL 2019 by Stephanie Lukin and Alla Roskovskaya, 
ACL 2018 by Shay Cohen, Kevin Gimpel, and Wei Lu, 
NAACL 2018 by Margaret Mitchell and Stephanie Lukin,
Bib\TeX{} suggestions for (NA)ACL 2017/2018 from Jason Eisner,
ACL 2017 by Dan Gildea and Min-Yen Kan, 
NAACL 2017 by Margaret Mitchell, 
ACL 2012 by Maggie Li and Michael White, 
ACL 2010 by Jing-Shin Chang and Philipp Koehn, 
ACL 2008 by Johanna D. Moore, Simone Teufel, James Allan, and Sadaoki Furui, 
ACL 2005 by Hwee Tou Ng and Kemal Oflazer, 
ACL 2002 by Eugene Charniak and Dekang Lin, 
and earlier ACL and EACL formats written by several people, including
John Chen, Henry S. Thompson and Donald Walker.
Additional elements were taken from the formatting instructions of the \emph{International Joint Conference on Artificial Intelligence} and the \emph{Conference on Computer Vision and Pattern Recognition}.

% Entries for the entire Anthology, followed by custom entries
\bibliography{anthology,custom}
\bibliographystyle{acl_natbib}


\end{document}
```
