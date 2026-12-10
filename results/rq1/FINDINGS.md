# RQ1: do the paper's results reproduce, with a duck instead of an "a"?

Status Dec 10, 2026: E1.1 and E1.2 are done (28 runs, 25 minutes on a laptop CPU). **E1.3 (HASYv2) is not run yet**, so the paper's divergence result is still untested.

All numbers come from `summary.csv`. Unless noted they are means over seeds (2 seeds; 3 for the `disturb_*` runs; 1 for MNIST) at the last epoch, for the layer `fc2`. Accuracy and loss are averaged over the last 5 epochs, because single epochs can land on a loss spike.

## E1.2: width (mask method, Fashion-MNIST, 10k images, 150 epochs)

| Width | Test acc | Train loss | RMSD | RMSD / initial std | Score kept | Score kept, live rows only | Loss spikes per run |
|---|---|---|---|---|---|---|---|
| 32 | 0.825 | 0.1624 | 0.2205 | 2.36 | 60% | 39% | 14.0 |
| 64 | 0.847 | 0.0021 | 0.1112 | 1.71 | 67% | 52% | 9.5 |
| 128 | 0.855 | 0.0009 | 0.0555 | 1.21 | 71% | 59% | 7.5 |
| 256 | 0.857 | 0.0008 | 0.0285 | 0.89 | 77% | 67% | 4.5 |
| 512 | 0.861 | 0.0008 | 0.0143 | 0.63 | 84% | 76% | 5.5 |
| 1024 | 0.863 | 0.0007 | 0.0072 | 0.45 | 90% | 85% | 4.0 |

MNIST check (one seed): score kept is 77% at width 64 and 91% at width 512.

## Compared with the paper

| Paper's claim | Here |
|---|---|
| Wide nets keep the mark, narrower ones lose it | **Reproduced.** Score kept rises with every step in width, and the pictures show it |
| Wide nets stay closer to their initial weights | **Reproduced, with a caveat.** RMSD falls 31x from width 32 to 1024, but initial weights are also smaller in wide nets. Relative to the initial std the drop is 5x |
| Large initial weights grow and keep their sign | **Reproduced.** Of the largest 10%, at least 98% keep their sign at every width, and on average they move away from zero. The effect is strong in narrow nets (1.8 initial std at width 32) and small in wide ones (0.06 at width 1024) |
| The mark does not affect the quality of training | **Reproduced for accuracy** at width 512, 30 epochs (mask 0.846, no change to the weights 0.857; the seeds differ by more than that). Not tested on the loss after very long training |
| Mid-size nets suddenly diverge and lose the mark | **Not tested yet.** The paper saw this only on HASYv2 (E1.3). Here no run diverged. There were many temporary loss spikes, more in narrow nets |

## E1.1: the way the duck is drawn matters

Width 512, duck in `fc1` and `fc2`, 20k images, 30 epochs, 2 seeds:

| Method | Test acc after 1 epoch | Test acc at the end | Score kept |
|---|---|---|---|
| permute (weights unchanged: the control) | 0.801 | 0.857 | 97% |
| mask (paper) | 0.782 | 0.846 | 92% |
| magnitude | 0.800 | 0.868 | 97% |
| additive, s = 2 | 0.105 | 0.397 (seeds: 0.694, 0.100) | duck destroyed |

Width 1024, duck in `fc2` only, 3 seeds:

| Method | Test acc after 1 epoch | Test acc at the end | Score kept |
|---|---|---|---|
| permute | 0.811 | 0.862 | 98% |
| additive, s = 2 | 0.373 | 0.839 | 95% |

- **The additive duck disturbs training.** In one layer it slows learning a lot, and the network nearly catches up after 30 epochs. In two layers one of two seeds never learned anything. A likely reason is the spectral norm of `fc2`, which the duck raises from 2 to 15 (width 512) or 21 (width 1024). We did not test that cause directly.
- **The mask method has a hidden side effect.** 34-38% of the rows of `fc2` contain no duck, so they start as all zeros. Those neurons are dead and the rows never change. This inflates the score: counting only the live rows, width 32 keeps 39%, not 60%.
- **Scores of different methods are not directly comparable**: "mask" can lose its duck by filling the empty background, "permute" only by re-ordering weights.

## Limits

Two seeds, 10k-20k training images, and 150 epochs at most against 1000 in the paper (about 11,900 updates in E1.2). One layer, one dataset plus a small MNIST check.
