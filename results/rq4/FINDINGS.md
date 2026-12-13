# RQ4: does curriculum learning change how far the weights travel?

Status Dec 13, 2026: main and short-budget experiments done (24 runs, 31 min on a laptop CPU, i5-1135G7).
All numbers come from `summary.csv` (means over seeds 0 and 1 unless noted). Settings exactly as in
`docs/PROJECT.md` §7: Fashion-MNIST subset 20k, `permute` duck in the default layers (so the duck never
changes training), MLP width 256 (Glorot, SGD lr 0.1, 15 epochs), CNN (PyTorch default init, SGD lr 0.05,
momentum 0.9, 8 epochs), short budget = the MLP for 3 epochs.

**Orderings.** Difficulty = cross-fitted loss of a small MLP (`ducklab/curriculum.py`). Epoch `e` uses the
fraction f(e) = min(1, 0.2 + 0.8 (e-1) / (0.5 E)): `curriculum` the easiest, `anti` the hardest,
`random_paced` a random fraction of the same size, `standard` all data. Paced runs see fewer examples
(MLP 231,733 vs 300,000), so **the fair comparison for curriculum is `random_paced`**: same number of
examples and updates, only *which* examples differ.

## Results

| Model | Ordering | Test acc after epoch 1 (4k examples; standard 20k) | Final test acc | RMSD / initial std (duck layers) | Duck score kept |
|---|---|---|---|---|---|
| MLP | curriculum | 0.502 | 0.856 | **0.191** | **0.983** |
| MLP | anti | 0.269 | 0.853 | 0.236 | 0.974 |
| MLP | random_paced | 0.673 | 0.857 | 0.218 | 0.977 |
| MLP | standard | 0.784 | 0.848 | 0.246 | 0.972 |
| CNN (conv2 / fc1) | curriculum | 0.507 | 0.890 | **1.235 / 1.510** | **0.670 / 0.554** |
| CNN | anti | 0.334 | 0.896 | 1.352 / 1.572 | 0.675 / 0.540 |
| CNN | random_paced | 0.643 | 0.886 | 1.371 / 1.699 | 0.649 / 0.514 |
| CNN | standard | 0.819 | 0.892 | 1.502 / 1.810 | 0.621 / 0.490 |
| MLP, 3 epochs | curriculum | 0.502 | 0.794 | 0.104 | 0.994 |
| MLP, 3 epochs | anti | 0.269 | 0.805 | 0.117 | 0.993 |
| MLP, 3 epochs | random_paced | 0.673 | 0.823 | 0.110 | 0.994 |
| MLP, 3 epochs | standard | 0.784 | 0.818 | 0.126 | 0.992 |

## Compared with our hypotheses (§3, RQ4)

| Hypothesis | Result |
|---|---|
| Easy→hard ordering moves the weights less | **Supported.** At the same number of examples, curriculum moves the duck layers 10-12% less than random_paced, in every layer and in both seeds (MLP 0.191 vs 0.218; CNN conv2 1.235 vs 1.371, fc1 1.510 vs 1.699). The duck survives slightly better (CNN fc1 0.554 vs 0.514). A likely reason is that easy examples have a small loss and so give small gradients; we did not test this directly |
| Easy→hard learns faster early | **Not supported.** After the first epoch (the same 4k examples for all paced runs) curriculum reaches 0.50 test accuracy, random_paced 0.67 (MLP), 0.51 vs 0.64 (CNN). See the class-balance problem below |
| Little effect on final accuracy with the full budget | **Supported.** All orderings end within one point of each other (MLP 0.848-0.857, CNN 0.886-0.896), about the spread between seeds |
| Larger effect with a short budget | **The effect is larger, but in the other direction**: with 3 epochs curriculum is the worst ordering (0.794 vs 0.823 random_paced, 0.818 standard; seeds differ by up to 0.025) |

## The difficulty score is not class-balanced

The easiest 20% of the training set (what curriculum uses in epoch 1) contains no T-shirts, pullovers,
coats or shirts at all: Trouser 38%, Bag 24%, Boot 19%, Sneaker 9%, Sandal 6%, Dress 4%. The hardest 20% is
dominated by the upper-body classes (Shirt 27%, Pullover 16%, T-shirt 14%, Coat 14%). So in its first epoch
the curriculum run sees 6 of the 10 classes, which explains most of its slow start, and `anti` the
opposite. Some of the hardest images look ambiguous or mislabelled by eye (`figures/rq4_easy_hard_examples.png`).
**Possible next step:** a class-balanced curriculum (easiest f(e) fraction *within each class*), and the
optional 20% label-noise variant of §7, where curricula are expected to help most.

## Also notable

- `anti` (hardest first) keeps the duck as well as curriculum in the CNN (0.675 / 0.540) although it moves
  the weights more: survival and RMSD do not measure the same thing (RMSD is spread over the whole layer,
  the duck score only asks whether the picture is still recognisable).
- All CNN duck layers move far more than the MLP's `fc2` (RMSD / initial std 1.2-1.8 vs 0.2), and keep
  only 49-68% of the duck vs 97-98%. This agrees with RQ1: small or thin layers are rewritten, the wide
  hidden layer of an MLP stays near its initialization.

## Limits

Two seeds, one dataset, one difficulty heuristic (not class-balanced), one pacing function (f0 = 0.2,
ramp = 0.5), 8-15 epochs. Paced runs get fewer updates than `standard`, so only paced runs are compared with
each other for weight movement.

Figures: `figures/rq4_acc_vs_examples.png`, `rq4_rmsd_vs_examples.png`, `rq4_survival_by_ordering.png`,
`rq4_easy_hard_examples.png`.
