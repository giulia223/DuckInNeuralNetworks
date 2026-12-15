# RQ3: does the duck survive beyond MLPs, and with Adam / weight decay?

Status Dec 13, 2026: all 16 runs done (~41 min on a laptop CPU, i5-1135G7; the last run was stopped once
when the laptop ran low on memory and rerun on its own).

All numbers come from `summary.csv`. CNN: mean of seeds 0 and 1; ResNet-8 and ViT-tiny: one seed.

**Settings, reduced from §7 to fit the §4 budget** (from `results/bench/bench.csv`; reduced subset first):
CNN on Fashion-MNIST 10k (§7: 20k), 8 epochs, evaluated every 4; ResNet-8 on CIFAR-10 5k (10k), 10 epochs,
every 5; ViT-tiny on CIFAR-10 3k (10k), 10 epochs, every 5. PyTorch default init. SGD lr 0.05 momentum 0.9;
`permute_adam` = Adam lr 1e-3 (AdamW for the ViT, weight decay 0.01, the PyTorch default); `permute_sgd_wd`
adds weight decay 5e-4. `mask_sgd` masks only layers where the duck covers >= 5% of the matrix; the
others keep a `permute` duck (CNN `fc1` 1%, ResNet `fc` 4%, see `figures/eda_duck_preview.png`).

## Results: duck score kept at the end (1 = as at the start)

| Model | Layer (duck coverage) | permute_sgd | permute_adam | permute_sgd_wd | mask_sgd |
|---|---|---|---|---|---|
| CNN | conv2 (13%) | 0.675 | 0.746 | 0.651 | 0.483 (mask) |
| CNN | fc1 (1%) | 0.524 | 0.498 | 0.503 | 0.580 |
| ResNet-8 | layer1.0.conv1 (27%) | 0.603 | 0.925 | 0.572 | 0.401 (mask) |
| ResNet-8 | layer3.0.conv2 (27%) | 0.743 | 0.641 | 0.725 | **-0.246** (mask) |
| ResNet-8 | fc (4%) | 0.907 | 0.998 | 0.884 | 0.728 |
| ViT-tiny | blocks.0.attn.qkv (9%) | 0.965 | 0.956 | 0.963 | 0.761 (mask) |
| ViT-tiny | blocks.3.attn.qkv (9%) | 0.997 | 0.950 | 0.997 | 0.964 (mask) |
| ViT-tiny | blocks.3.mlp.fc1 (13%) | 0.998 | 0.978 | 0.998 | 0.977 (mask) |
| **Test accuracy** | CNN / ResNet-8 / ViT | 0.878 / 0.489 / 0.343 | 0.880 / 0.478 / 0.420 | 0.880 / 0.470 / 0.350 | 0.868 / 0.409 / 0.300 |

For comparison, the MLP's `fc2` keeps 97-98% of its duck in RQ4 (`results/rq4/FINDINGS.md`).

## Compared with our hypotheses (§3, RQ3)

| Hypothesis | Result |
|---|---|
| The duck survives best in large over-parameterized matrices (classifier heads, Transformer MLPs) | **Mostly supported.** ViT `mlp.fc1` keeps 0.98-1.00 and ResNet `fc` 0.88-1.00. But the ViT result is weak evidence: on 3k images it reaches only 34-42% test accuracy, so its weights barely moved (RMSD / initial std 0.06-0.33) |
| Worst in early conv layers | **Partly.** With SGD, ResNet's first block conv keeps the least (0.60, vs 0.74 deeper and 0.91 in `fc`). The CNN's `conv2` (0.68) keeps more than its thin `fc1` (0.52) |
| Adam erases the duck faster than SGD | **Not supported as a rule.** Adam keeps *more* in 3 of 5 CNN/ResNet layers (ResNet `layer1.0.conv1` 0.93 vs 0.60), less in ResNet `layer3.0.conv2` (0.64 vs 0.74) and in the ViT (0.95-0.98 vs 0.97-1.00). One seed for ResNet and ViT |
| Weight decay erases it faster | **Small, consistent effect.** With wd 5e-4 every CNN and ResNet layer keeps 1-3 points less than plain SGD; no difference in the ViT |

## The mask duck behaves differently with BatchNorm

In the MLP the `mask` method leaves the rows outside the duck at zero forever: those neurons are dead and
ReLU passes no gradient to them (RQ1). **In ResNet-8 they come back.** In `layer3.0.conv2` the output channels
that contain no duck start all zero, then grow larger than the duck itself, while the duck fades: the score
ends negative (-0.25), i.e. the picture is inverted (`figures/rq3_heatmaps_resnet8.png`, right half). A
likely reason is the BatchNorm after the conv: a channel whose output is always zero has zero variance, so
BatchNorm scales its gradient by about 1/sqrt(eps). We did not test this directly (it could be checked by
masking a conv layer that is not followed by BatchNorm). The mask duck also costs accuracy (ResNet 0.41 vs
0.49, CNN 0.868 vs 0.878, ViT 0.30 vs 0.34). In the ViT (LayerNorm, no BatchNorm) the masked duck fades
most in the first block's `qkv` (0.76 kept, vs 0.96-0.98 in block 3) and is not inverted.

## Limits

One seed for ResNet-8 and ViT-tiny; training subsets 2-3x smaller than planned and evaluation only every
4-5 epochs, so curves have few points; ViT-tiny barely learns on 3k CIFAR images (expected, §7), so "the duck
survives in the ViT" mostly means "the ViT hardly trained". Duck coverage differs between layers (1-27%),
which changes the starting score; compare layers by score kept, not by raw score.

Figures: `figures/rq3_heatmaps_{cnn,resnet8,vit_tiny}.png`, `rq3_survival_by_layer.png`,
`rq3_acc_by_variant.png`, `rq3_rmsd_vs_epoch.png`.
