# Progress: Person B (Silviu)

Task list copied from `docs/PROJECT.md` §9. Tick a task when it is done and add 1–3 lines of notes under it.

## Requests for the other person

- None yet.

## Tasks

- [x] **B0 — Setup** (~5 min): [HUMAN] accept the GitHub invite. Clone, create venv, `pip install -r requirements.txt`, branch `b-dev`. If A0 is not pushed yet, start B1–B4 in a local folder and move the files in once it is.
  - **Notes (Dec 13):** Fedora, Python 3.14, CPU-only torch 2.15.0 (8 cores, no GPU). Branch `b-dev`. All 80 tests of the core pass.
- [x] **B1 — Models** `ducklab/models/cnn.py`, `resnet.py`, `vit.py` per §7 RQ3, each with `build(**kw)` and `DEFAULT_DUCK_LAYERS` (names must exist in `named_parameters()`). Tests in `tests/test_models_b.py`: forward shapes on (2, C, H, W); every name in `DEFAULT_DUCK_LAYERS` exists and is 2-D or 4-D; parameter counts printed.
  - **Notes (Dec 13):** as specified. Parameters: cnn 421,642 (Fashion-MNIST) / 545,098 (CIFAR), resnet8 78,042, vit_tiny 546,186. `cnn.build` takes `img_size` (default 28 for 1 channel, 32 for 3). ViT attention is checked against `F.scaled_dot_product_attention`; every duck layer is in `runner.weight_names`, so its RMSD is tracked.
- [x] **B2 — `ducklab/curriculum.py`** (pure PyTorch, no dependency on A's code):
  ```python
  def difficulty_scores(x: Tensor, y: Tensor, n_classes: int, seed: int = 0) -> np.ndarray  # cross-fit, §7 RQ4
  def make_epoch_indices(scores: np.ndarray, ordering: str, epochs: int,
                         f0: float = 0.2, ramp: float = 0.5, seed: int = 0) -> Callable[[int], list[int]]
  # ordering in {"curriculum", "anti", "random_paced", "standard"}; epochs are 1-based
  ```
  Tests: fractions follow `f(e)`; curriculum picks the lowest scores; anti picks the highest; random_paced has the same count as curriculum; standard returns a permutation of all indices; deterministic with seed.
  - **Notes (Dec 13):** as specified, plus `pace_fraction(e, E)`. Count per epoch = round(f(e)·N). Test: on two clusters with 5% flipped labels, the cross-fitted scores put >= 90% of the flipped examples among the hardest.
- [x] **B3 — `experiments/bench_models.py`**: time 1 training epoch of each model (mlp from A once available; cnn, resnet8, vit_tiny) on the §7 subset sizes on this laptop with a plain loop; save `results/bench/bench.csv` and use it to confirm/adjust §7 settings to the §4 budget. Note the laptop CPU/GPU in the CSV.
  - **Notes (Dec 13):** i5-1135G7, 8 threads, CPU only; bench takes ~4 min (random tensors, no download). Per epoch at §7 sizes: mlp w256 1.6 s, cnn 14 s, resnet8 26 s, vit_tiny 52 s (+ 26 s to evaluate the 10k test set). Estimated runs incl. evaluation every epoch: cnn 4.1, resnet8 8.1, vit_tiny 18 min, so **RQ3 as specified is ~2.3 h, over budget**; B6 reduces subset first, then epochs, and uses `eval_every`. RQ4 fits (mlp 0.5 min/run, cnn ~4 min/run).
- [x] **B4 — `experiments/eda.py`** (uses torchvision directly): for MNIST, Fashion-MNIST, CIFAR-10: train/test sizes, class counts, pixel mean/std per channel, one sample grid per dataset (2 rows × 10 classes) → `figures/eda_<dataset>.png`, `results/eda/eda.md` (table). Also make `figures/eda_duck_preview.png` only if `assets/duck.png` exists (else skip).
  - **Notes (Dec 13):** all three datasets are balanced except MNIST (5,421-6,742 per class). `eda_duck_preview.png` shows the duck in each duck layer at true proportions: 27% of a square layer, 13% of cnn `conv2` and vit `mlp.fc1`, 9% of vit `qkv`, 4% of resnet `fc`, 1% of cnn `fc1`. Pixel statistics are computed in chunks: a float64 copy of CIFAR-10 (1.2 GB) was killed for lack of memory on this 7.4 GB laptop. The CIFAR-10 download took 18 min (~150 kB/s).
- [ ] **B5 — Related work (B part)**: verify (web search) and add to `report/refs_b.bib`: Bengio et al. 2009, Hacohen & Weinshall 2019, Wu, Dyer & Neyshabur 2021, Zhang, Bengio & Singer 2022 (JMLR), He et al. 2016, Dosovitskiy et al. 2021, plus 1–2 sources on Vaucanson's Digesting Duck. Write `report/notes/related_work_b.md` (3–5 sentences per paper, in our own words).
- [ ] **B6 — RQ3** *(needs v0.1-core)*: `experiments/rq3_architectures.py` with `--quick/--dry-run/--resume`, using `run_experiment`; run; figures; `results/rq3/summary.csv`; `FINDINGS.md`.
  - **In progress (Dec 13):** 15 of 16 runs done; `vit_tiny_mask_sgd_s0` was stopped when the laptop ran low on memory (rerun: `--only vit_tiny_mask`, ~3.5 min, then `--figures`). Settings reduced per §4 (cnn 10k, resnet8 5k, vit 3k; eval every 4-5 epochs); the runner's `--dry-run` said 79 min but caps runs at `max_minutes` and assumes evaluation every epoch, real time ~37 min for 15 runs. Findings: the duck survives in ResNet `fc` and the ViT (which barely trains), Adam does not erase it faster, weight decay slightly; with BatchNorm the zeroed rows of a `mask` duck come back to life and invert the picture.
- [ ] **B7 — Preliminary input (by Dec 11 evening)**: `report/sections/prelim_b.tex`: datasets + EDA table/figure, compute available (bench numbers), the RQ3/RQ4 plan, curriculum related work in 1 paragraph. Push to `main` and **[HUMAN] tell A**.
- [x] **B8 — RQ4** *(needs v0.1-core)*: compute scores, `experiments/rq4_curriculum.py`, run main + short-budget variants; figures incl. easy/hard grid; `summary.csv`; `FINDINGS.md`.
  - **Notes (Dec 13):** settings exactly as §7; 24 runs in 31 min (`--dry-run` estimated 37). See `results/rq4/FINDINGS.md`: at equal examples, curriculum moves the duck layers 10-12% less than random_paced (all layers, both seeds); final accuracy is the same for all orderings; but curriculum starts slower and is the worst with a 3-epoch budget, because the easiest 20% contains only 6 of the 10 classes (no T-shirt, pullover, coat or shirt). Next: a class-balanced curriculum and the label-noise variant.
- [ ] **B9 — Final report, B's sections** (§10).
- [ ] **B10 — `slides/b.md`** (Marp, 5–6 slides): the Vaucanson hook, architectures + where the duck survives (RQ3), curriculum result (RQ4), comparison table, one takeaway.
