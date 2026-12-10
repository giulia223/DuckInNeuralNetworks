# Progress: Person A (Giulia)

Task list copied from `docs/PROJECT.md` §8. Tick a task when it is done and add 1–3 lines of notes under it.

## Requests for the other person

- **Core ready (Dec 10):** tag `v0.1-core`. B6 and B8 are unblocked. Start from `docs/PROJECT.md` §6, and `experiments/smoke.py` as an example. `ducklab.runner.run_all` gives your scripts `--quick`, `--dry-run`, `--resume` and `--only`.
- **Silviu:** download CIFAR-10 early; the server was very slow on Dec 10.
- **Silviu:** the duck keeps its shape, so it is small in long, thin layers: it covers 1% of the CNN's `fc1` (128x3136), 4% of the ResNet's `fc`, 9% of the ViT's `qkv`, against 27% of a square layer. `permute` still works but starts from a lower score (0.18 / 0.34 / 0.49 against 0.77), so compare layers by `score_kept`. `mask` would set 99% of the CNN's `fc1` to zero, so I suggest masking only `conv2` in the CNN's `mask_sgd` runs.
- **Silviu:** please read `docs/PROJECT.md` §12 before starting. The default duck method, the RQ3 variants and part of the §6 interface changed on Dec 10. Object now if something does not work for you; §6 is frozen at `v0.1-core`.
- **Silviu, by Dec 11 evening:** `report/sections/prelim_b.tex` (B7). `report/prelim.tex` includes it automatically, and `report/refs_b.bib` too. Please also send your full name and email for the title.

## Tasks

- [x] **A0 — Init repo** (~15 min)
  - **Notes (Dec 10):** fresh clone + clean venv + `pip install` + `pytest` passes on Windows, Python 3.13, torch 2.15.0. `docs/PROJECT.md` updated, see its §12. **Still open [HUMAN]:** invite Silviu and send the URL.
  - [HUMAN] Create the public GitHub repo (done: https://github.com/giulia223/DuckInNeuralNetworks); add Silviu as collaborator; send Silviu the URL.
  - Create the layout from §5.1: `requirements.txt` (torch, torchvision, numpy, pandas, matplotlib, scikit-image, imageio, tqdm, pytest), `pytest.ini`, `.gitignore` (`data/`, `results/**/snapshots/`, `__pycache__/`, `.venv/`, `*.pt`, LaTeX build files), `README.md` (title, one-paragraph summary from §2–3, setup: `python -m venv .venv && pip install -r requirements.txt`, "Reproduce" section to be filled later), empty `ducklab/__init__.py`, `ducklab/models/__init__.py`, `progress/A.md`, `progress/B.md` (each a copy of that person's task list with checkboxes; B maintains B.md afterwards), `report/`, `slides/`, `figures/`, `results/`. Keep this file at `docs/PROJECT.md`.
  - Commit `A0: repo skeleton`, push to `main`, create branch `a-dev`.
  - DoD: `git clone` + `pip install -r requirements.txt` + `pytest` works (one import test, because pytest exits with an error when it finds no tests).
- [x] **A1 — `ducklab/duck.py`** per §6. Procedural duck on a 64×64 canvas (x = column, y = row): body ellipse center (36, 42) radii (20, 12); head circle center (20, 22) r 9; neck ellipse center (24, 32) radii (6, 8); beak triangle (12, 20), (3, 23), (12, 26); tail triangle (52, 36), (61, 28), (55, 44); eye circle (18, 19) r 2 cleared to 0. Save `assets/duck.png`, then **look at the image** and adjust until it clearly reads as a duck. Tests: `as_2d`/`from_2d` round trip for Linear and Conv shapes; `fit_mask` output is binary with the right shape; each imprint method changes the weights as specified (mask zeros outside, additive mean ≈ unchanged, magnitude doubles inside, permute leaves W bit-identical and `view_2d` shows the duck).
  - **Notes:** shapes from the spec already read as a duck, no changes needed. Added `save_imprints` / `load_imprints`.
- [x] **A2 — `ducklab/data.py`** per §6 (torchvision download to `data/`, normalise with dataset mean/std, cache tensors). Test: shapes and subset determinism (same seed → same indices). `hasyv2` can wait until A10b.
  - **Notes:** tests use a small fake dataset, so `pytest` needs no download. MNIST and Fashion-MNIST checked for real (load in seconds once downloaded). The CIFAR-10 server was very slow on Dec 10 (~100 KB/s for 170 MB), so **Silviu should download it early**.
- [x] **A3 — `ducklab/init.py`** per §6. Test: after `glorot_uniform` the weight std ≈ `sqrt(2/(fan_in+fan_out))`; scale multiplies std.
  - **Notes:** with `default`, biases also keep PyTorch's values (only the weights are scaled).
- [x] **A4 — `ducklab/models/mlp.py`**: `build(in_dim=784, width=512, n_classes=10)` → Flatten, `fc1` (in→w), ReLU, `fc2` (w→w), ReLU, `fc3` (w→10). `DEFAULT_DUCK_LAYERS = ["fc2.weight"]`. Test forward shape.
  - **Notes:** as specified.
- [x] **A5 — `ducklab/metrics.py`** per §6. Tests: `rmsd(w, w) == 0`; on a large Glorot-uniform matrix `duck_score` is 0.83 ± 0.02 right after a mask imprint (not 1: weights inside the duck still vary) and 0.77 ± 0.02 for permute; ≈ 0 for random weights without a duck; `rmsd_rel` unchanged when W and W₀ are scaled together.
  - **Notes:** starting scores on a 512x512 Glorot layer match the pilot (0.83 / 0.77 / 0.66 / 0.50). Added `duck_view` (the picture used for scoring), so plots and scores show the same thing.
- [x] **A6 — `ducklab/train.py` + `ducklab/runner.py`** per §6, incl. epoch-0 evaluation, `examples_seen`, divergence flag, NaN stop, time guard, snapshots, resume. Test: 1-epoch run on 512 random samples writes a valid `history.json`; a custom `epoch_indices` is respected (examples_seen matches); a `permute` run and a run without a duck give identical losses.
  - **Notes:** reproduces the pilot on Fashion-MNIST (width 1024, 10 epochs: permute 0.848, additive 0.586 test accuracy). The spec's divergence rule marked healthy runs as diverged because of temporary loss spikes, so spikes and divergence are now separate. Added `run_all`, the shared command line. Evaluation on all images every epoch is a large part of the run time for short epochs; use `eval_every` if a script gets too slow.
- [x] **A7 — `ducklab/plots.py`** per §6 (matplotlib only; heatmaps always through `view_2d`, with a diverging colormap centered at 0 for permute/additive, grayscale |W| for mask/magnitude; GIF via imageio, 1 frame per snapshot).
  - **Notes:** checked by eye on real runs; colours checked for colour-blind readers. Colour scales are per picture, so compare shapes, not colour strength. The plots showed that `mask` leaves ~34% of fc2's neurons dead (see notes_a.md §4.4).
- [x] **A8 — `experiments/smoke.py`** + tag: MLP width 256, Fashion-MNIST subset 2k, 3 epochs, mask duck → saves `figures/smoke_duck.png` (heatmap epochs 0 and 3). Must finish in < 1 min. Then: `pytest` green → merge `a-dev` into `main` → `git tag v0.1-core && git push --tags` → write "core ready" in `progress/A.md` and **[HUMAN] tell B**.
  - **Notes:** runs in about 10 s. Also tested the core with Conv2d, BatchNorm, attention and Adam/AdamW, because B's models need them.
- [x] **A9 — RQ1 E1.1** script + `--quick` check + `--dry-run` estimate + full run.
  - **Notes:** 14 runs in 12.5 min, settings as in the spec. The additive duck slows training (one layer) or can stop it (two layers, one of two seeds).
- [x] **A10 — RQ1 E1.2** script + check + estimate + full run (the longest A run; if > 40 min reduce per §4).
  - **Notes:** 14 runs in 12.5 min, settings as in the spec. Duck score kept rises from 60% (width 32) to 90% (width 1024). No run diverged, many temporary loss spikes.
- [ ] **A10b — RQ1 E1.3 HASYv2**: `hasyv2` loader, script, `--quick` check, then the 2 long runs in the background (start them early; they can run while writing).
  - **Ready to run (Dec 10):** loader (first load takes ~7 min, then it is cached), script, figures. Full runs not started: `python -m experiments.rq1_hasy`, about 3 hours, then `python -m experiments.rq1_figures`. In a 30-epoch pilot (width 225) pixels from 0 to 1 matched the paper's test loss better (lowest ~0.91 near epoch 20) than standardised pixels, which overfit much faster. The duck kept only 44-49% of its score after 30 epochs, without divergence.
- [ ] **A11 — RQ1 figures, `summary.csv`, `FINDINGS.md`** (compare explicitly with the paper's claims in §2.1).
  - **In progress (Dec 10):** figures, `summary.csv` and `FINDINGS.md` are done for E1.1 and E1.2 (`python -m experiments.rq1_figures`). E1.3 (HASYv2) is still missing.
- [ ] **A12 — RQ2** script + run + figures + `summary.csv` + `FINDINGS.md`.
- [ ] **A13 — (optional) E2.2** CNN init sweep, after B's `cnn.py` is on `main`.
- [ ] **A14 — Preliminary report (due Dec 12)** — needs B7 (by Dec 11 evening).
  - [HUMAN] In Overleaf: Menu → Download → Source for the template; put `acl.sty` and `acl_natbib.bst` in `report/`.
  - Write `report/prelim.tex` from the template (Appendix A) with title, both authors, and sections covering the instructors' 5 points (§1.2): related work (`prelim_a.tex`: paper summary + init/lazy-training related work), data & EDA and compute (`\input{sections/prelim_b}`), modeling strategy + metrics (from §3, §6, §7), first results (A8/A9 figures if available, else smoke figure), questions & bottlenecks (§11). Bibliography `refs_a,refs_b`. Compile (Overleaf or `latexmk -pdf`) and check it is ≥ 2 pages.
  - [HUMAN] Upload the PDF to the instructors' link and email them with the repo URL and the questions in §11.
  - **Draft ready (Dec 10):** `report/prelim.tex` + `refs_a.bib`, never compiled (no LaTeX on this laptop). Still open: Silviu's `sections/prelim_b.tex`, names and emails, compiling in Overleaf, reading it through, sending it.
- [ ] **A15 — Final report, A's sections** (see §10) + `refs_a.bib` (verify every entry; add DOIs/URLs).
- [ ] **A16 — `slides/a.md`** (Marp, 5–6 slides): the paper in one slide, the duck method, RQ1 results (GIF/heatmaps), RQ2 result, one takeaway.
- [ ] **A17 — Final assembly** (after S3): merge B's work, write `main.tex` with all `\input`s, draft `04_conclusions.tex` (leave [HUMAN] parts), complete the README "Reproduce" section (one command per figure, expected run time on a laptop), compile, check that every figure in the report exists in `figures/`. Remove the `review` option.
