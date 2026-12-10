# Notes: Person A (Giulia)

Written 2026-12-10, from PROJECT.md, the base paper (arXiv v1 read in full, published version searched for differences), related work, and short pilot runs on the laptop.
**Pilot numbers are only for planning.** They come from throwaway code, mostly with one seed. Re-measure with `ducklab` before putting any of them in the report.

## 1. The project in short

We stamp a duck into a network's initial weights, train, and check whether it is still there. If it is, training barely moved that layer. If it is gone, training rewrote it.

- **Professors' brief:** "Draw a duck in a neural network's weights", how initialization affects training, try more models than arXiv:2012.02550, consider curriculum learning.
- **A (me):** shared `ducklab` core, RQ1 (reproduce the paper), RQ2 (init scheme × scale), assembling the report.
- **B (Silviu):** CNN / ResNet / ViT and optimizers (RQ3), curriculum learning (RQ4), EDA.
- **Grading:** 25% each for complexity, reproducible open-source code, report, and how I present my own part.
- **Order:** A0–A8, then tag `v0.1-core`, because B6 and B8 wait for it. Then A9–A12.
- **Preliminary plan due Dec 12.** It needs Silviu's `prelim_b.tex` by the evening of Dec 11.

## 2. What the base paper shows

Jesus et al., *Mathematics* 9(18):2246, 2021, doi 10.3390/math9182246.

| | Paper |
|---|---|
| Model | MLP, 2 equal hidden ReLU layers of 10–1000 units, softmax |
| Training | SGD, lr 0.1, batch 128, typically 1000 epochs, Keras/TensorFlow |
| Init | Glorot uniform, zero biases |
| Data | MNIST, Fashion-MNIST, HASYv2 (369 classes, about 150k training images, 32×32) |
| Imprint | weights outside the letter "a" set to 0, in the hidden→hidden matrix |
| Measure | RMSD from init over all the network's weights; loss only, no accuracy plots |

- **Wide** nets reach low loss and stay near init. The "a" is visible after 1000 epochs at width 512.
- **Narrow** nets train poorly and drift far.
- **Mid-size** nets train well, then diverge. RMSD jumps at the same moment and the "a" disappears (width 256).
- Final weights cluster around `w_final = w_init`. Large initial weights tend to grow and keep their sign.
- The authors list other architectures, harder datasets and depth as future work. That is our opening.

### Details PROJECT.md does not mention
1. **Divergence happened only on HASYv2.** Sec. 5 says the untrainability regime "could only be observed on networks training with the HASYv2 dataset". The letter figure (Fig. 1) is also HASYv2.
2. **It comes late.** In Fig. 2c it appears at roughly 330–450 epochs for widths 150–250, and around 1000 epochs for width 100. At about 1180 steps per epoch, that is 390k+ steps. The threshold of about 300 units is specific to that dataset and architecture.
3. **Raw RMSD is not comparable across widths.** Glorot std is 1/√n for an n×n layer, so wide nets start with smaller weights and get a smaller RMSD partly for that reason. We should also report **RMSD / std(W₀)**.

### What I did not understand (candidates for `01d_not_understood.tex`, to be written by me)
- Why mid-size nets diverge. The paper says only "overshooting". Possible explanations:
  - lr 0.1 too large for the curvature reached (Edge of Stability, Cohen et al. 2021);
  - float32 rounding in the loss (Liu et al. 2026). Weaker fit: they mostly use Adam and say mini-batch noise makes it less likely.
  - Test: rerun one diverging config with a lower lr, and one with the loss computed in float64.
- Why the loss then sits flat at about 16. **My guess:** −ln(1e-7) = 16.12, and 1e-7 is Keras's default epsilon for clipping probabilities. I confirmed the constant in the Keras 2.3.1 source, not that the authors' run hit it. PyTorch's cross-entropy has no such clip, so our plateau may look different.
- The Appendix B method for fitting the peak, and how far the "relative age effect" analogy goes.

## 3. Where the duck idea probably comes from

In summer 2026 Will Depue posted: "kinda funny you can draw a smiley face in your neural net before training and it'll be there afterwards", using an MNIST classifier, and said it works across inits, weight decay, LR and optimizers.
This looks like a more direct source than Vaucanson's duck, but it is **a guess, so ask the professors**.

- https://x.com/willdepue/status/2076581570782056523 (seen through search results, not opened directly)
- https://digg.com/ai/xjh0j7z1 (collects the replies)

Two useful points from the replies:
- **Muon erases the picture**, unlike the other optimizers he tried. Possible extra for Silviu's RQ3.
- **Permutation trick:** leave the random init alone, find an ordering of the weights that forms the picture, train normally, then apply the same ordering to view the result.

These are social media posts, not a paper. Our contribution is measuring the effect: metrics, seeds, controls, architectures.

## 4. Pilot results

i7-12700H, CPU only (no CUDA), PyTorch 2.12, Fashion-MNIST, SGD lr 0.1.

### 4.1 The additive duck (our old default, s = 2) can break training

> **Correction after the full runs:** these pilot numbers are after only 10 epochs. With 30 epochs and the duck in one layer, the additive runs nearly catch up (0.839 against 0.862), so there it slows training rather than breaking it. With the duck in two layers (width 512), one of two seeds never learned. Use the numbers in `results/rq1/FINDINGS.md`.

20k images, 10 epochs, duck in `fc2`:

| Width | Method | Test acc | duck_score start → end | RMSD / std₀ |
|---|---|---|---|---|
| 256 | none | 0.841 | – | 0.20 |
| 256 | mask | 0.829 | 0.83 → 0.74 | 0.46 |
| 256 | additive | 0.851 | 0.66 → 0.65 | 0.14 |
| 1024 | none | 0.848 | – | 0.12 |
| 1024 | mask | 0.847 | 0.83 → 0.79 | 0.26 |
| 1024 | **additive** | **0.553** | 0.66 → 0.64 | 0.26 |
| 1024 | magnitude | 0.854 | 0.50 → 0.49 | 0.08 |
| 1024 | permutation | 0.848 | 0.77 → 0.76 | 0.12 |

- Additive at width 1024, seeds 0/1/2: **0.553 / 0.831 / 0.590**. No duck: 0.848 / 0.842 / 0.801.
- Likely reason: the duck is a large structured pattern, so it dominates the matrix. The spectral norm goes from 2.0 to 21 at width 1024 (2.0 to 10.5 at width 256), and the effect grows with width.
- Weaker ducks at 1024 (seed 0): s = 1 → 0.818, s = 0.5 → 0.841, s = 0.25 → 0.850, but the starting score falls to 0.41 / 0.22 / 0.11.
- The permutation run matches the no-duck run exactly, as it should: the weights are never changed.

### 4.2 The planned width sweep (E1.2) shows fading, not divergence
Mask duck, 10k images, 150 epochs, seed 0:

| Width | Train loss | Score kept | RMSD / std₀ |
|---|---|---|---|
| 32 | 0.0470 | 58% | 2.36 |
| 64 | 0.0013 | 68% | 1.65 |
| 256 | 0.0008 | 77% | 0.88 |
| 512 | 0.0007 | 84% | 0.63 |

The width trend matches the paper. None of these four runs ended diverged. Later checks with the real code (widths 64 and 512) did show **temporary loss spikes**, e.g. 0.025 → 0.8 and back within 3 epochs, like the paper's own stable network in Fig. 1a. E1.2 is about 11.7k steps, over 30× fewer than the paper needed, and on a dataset where the paper saw no divergence.

### 4.3 Init scale (RQ2), width 256, 10 epochs, permutation duck

| Scale | Test acc | Score kept | RMSD / std₀ |
|---|---|---|---|
| 0.25 | 0.814 | 79% | 0.90 |
| 1 | 0.841 | 98% | 0.20 |
| 4 | 0.798 | 89% | 0.50 |

- Small scale fades the duck, as we predicted. **Scale 4 does not preserve it better than scale 1**, so "larger scale → lazier" may fail at a fixed lr of 0.1.
- Width 1024 at scale 4 goes to NaN even without a duck. Expect failed cells in the RQ2 grid.

### 4.4 The mask method leaves dead neurons
Found while testing the plots (widths 32, 128, 512; 20 epochs on 4k images). The duck does not reach the top and bottom of the matrix, so about **34% of the rows of `fc2` start as all zeros**. With zero bias these neurons output 0, ReLU passes no gradient, and the rows were still exactly 0 after training, in all three runs.

- A masked network is effectively narrower than its stated width.
- Those rows can never fill with noise, so the score overstates how well the duck survives. The `permute` method does not have this problem.
- The paper's letter "a" may have the same effect if it leaves empty rows. I have not checked this.

### 4.5 Compute
- E1.2 should take roughly 15 minutes in total with the real code (it also evaluates on all images every epoch), far below the 40-minute limit.
- HASYv2 at width 256 is about 2 s per full epoch, so **500 epochs ≈ 18 min and 1000 ≈ 35 min** (timed on random data of the same shape).
- 6–14 threads were faster than 20, so `set_num_threads(os.cpu_count())` from §4 is not the best setting here.

## 5. Changes made to PROJECT.md

All applied on Dec 10 (see `docs/PROJECT.md` §12). Silviu still has to see 1–3 **before `v0.1-core`**, since they touch the shared interface or Silviu's experiments.

1. **Stop using additive s = 2 as the default.** Use `mask` for RQ1 (the paper's method) and add a `permute` method for RQ2–RQ4. Keep additive in E1.1 as a finding: "the probe can disturb what it measures". Silviu's layers are smaller and I have not tested them.
2. **`permute` needs the ordering stored** and passed to `duck_score` and the plots, as an optional argument.
3. **Always run a no-duck control**, and log RMSD / std(W₀) next to RMSD.
4. **Add a small HASYv2 experiment** to RQ1: width ~225 (should diverge) and 512 (should not). It breaks the 5-minute rule, so treat it as an agreed exception run in the background. Without it, RQ1 cannot test the paper's main claim. Data: https://zenodo.org/records/259444 (about 35 MB).
5. **Reword RQ1's hypothesis:** on Fashion-MNIST we expect gradual fading with smaller width, not divergence.
6. **Track all weight matrices in RQ1.** By default `global_rmsd` covers only the duck layers, while the paper's RMSD covers the whole network.
7. **Fix the A5 test.** `duck_score` right after a mask imprint is about 0.83, not about 1, because weights inside the duck still vary. Compare methods by the fraction of score kept, not the raw score.

## 6. Related work for my sections

Title, authors and year checked against the paper itself or OpenAlex, except where marked.

**Lazy vs. feature learning (why the duck survives)**
- **Li & Liang 2018**, NeurIPS, arXiv:1808.01204. Over-parameterized two-layer ReLU nets trained with SGD end up close to their init. The base paper builds on this. *(abstract not read)*
- **Jacot, Gabriel & Hongler 2018**, NeurIPS, arXiv:1806.07572. Neural Tangent Kernel: infinitely wide nets train like a fixed kernel method.
- **Lee et al. 2019**, NeurIPS, arXiv:1902.06720. Wide nets behave like their linearization around the initial weights, also at practical sizes.
- **Chizat, Oyallon & Bach 2019**, NeurIPS, arXiv:1812.07956. Lazy training comes from scaling, not only from width, and CNNs perform worse in that regime. **Key for RQ2.**
- **Woodworth et al. 2020**, COLT, pp. 3635–3673, arXiv:2002.09277. Init scale controls the move between "kernel" and "rich" regimes. **Key for RQ2; not in PROJECT.md.**
- **Geiger et al. 2020**, *J. Stat. Mech.* 113301, arXiv:1906.08034. Tests both regimes on MNIST, Fashion-MNIST and CIFAR-10. Fully connected nets generally did better lazy, CNNs better with feature learning. **Closest to RQ2 and useful for RQ3; not in PROJECT.md.**

**Initialization**
- **Glorot & Bengio 2010**, AISTATS, pp. 249–256. The paper's init. *(details from the base paper's reference list)*
- **He et al. 2015**, ICCV, pp. 1026–1034, arXiv:1502.01852. Init scaled for ReLU.
- **Saxe, McClelland & Ganguli 2014**, ICLR, arXiv:1312.6120. Learning dynamics of deep linear nets; source for orthogonal init.
- **Mishkin & Matas 2016**, ICLR, arXiv:1511.06422. LSUV: orthogonal init, then normalize each layer's output variance.

**Distance from init, and what init decides**
- **Nagarajan & Kolter 2019**, arXiv:1901.01672 (NeurIPS 2017 workshop). SGD implicitly limits the distance from init.
- **Neyshabur et al. 2019**, arXiv:1805.12076 (2018 preprint; ICLR 2019 venue not confirmed). Why over-parameterized nets generalize better; capacity measured per unit.
- **Zhang, Bengio & Singer 2022**, *JMLR* 23, arXiv:1902.01996. Some layers can be reset to init without harm, others cannot. PROJECT.md says 2019, which is the preprint; tell Silviu, who has it in B5.
- **Frankle & Carbin 2019**, ICLR, arXiv:1803.03635. Lottery tickets: some subnetworks train well because of their initial weights.
- **Frankle, Schwab & Morcos 2020**, ICLR, arXiv:2002.10365. Large changes happen in the first few hundred iterations, so **log the duck within epoch 1**, not only per epoch.

**Late loss jumps**
- **Cohen et al. 2021**, ICLR, arXiv:2103.00065. Full-batch gradient descent runs at the edge of stability.
- **Thilak et al. 2022**, arXiv:2206.04817. "Slingshot" loss spikes late in training with adaptive optimizers.
- **Liu et al. 2026**, NeurIPS (accepted), arXiv:2605.06152. Argues those spikes are a float32 artefact.

**Data:** Thoma 2017, *The HASYv2 dataset*, arXiv:1701.08380.

**How it fits together:** theory says wide nets barely move and that scale matters as well as width. The base paper shows the width part on MLPs. We add scale (RQ2), architectures and optimizers (RQ3) and data order (RQ4).

## 7. Questions for the professors (adds to §11)

- Was the topic inspired by Will Depue's smiley-face posts?
- The paper's divergence appears only on HASYv2 after hundreds of epochs. Is one long HASYv2 run enough, with the rest on Fashion-MNIST?
- Is it fine if the duck is visible through a fixed reordering of the weights, so that it does not affect training?

## 8. Next steps

- [ ] Invite Silviu to the repo (on Dec 10 I was the only collaborator).
- [ ] Show Silviu the changes in §5 (`docs/PROJECT.md` §12).
- [ ] Email the professors the team, topic and questions, if not done yet.
- [ ] A0–A8 → `v0.1-core`.
- [ ] Overleaf: download `acl.sty` and `acl_natbib.bst`.
- [ ] Preliminary report by Dec 12. §2, §4 and §6 can feed it.
