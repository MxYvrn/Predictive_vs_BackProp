# Results: Predictive Coding vs Backprop, depth sweep on MNIST

**Run date:** 2026-12-27 · **Total time:** 2 h 9 min (12 runs) · **Machine:** 2019 MacBook Pro, Intel i9-9980HK (8 cores), 32 GB RAM, CPU only, PyTorch 2.2.2

## Summary

- **Up to 12 hidden layers, PC nearly matches backprop** (within 1–3 points of
  accuracy), and its weight updates point mostly the same way as backprop's.
  It is 10–34× slower.
- **At 16+ layers, PC fails in two separate ways:**
  1. **Signal starvation (predicted).** The bottom layers get no learning
     signal at all: 3 layers at depth 16, 9 at depth 24.
  2. **Inference blow-up (not predicted).** Partway through training, the
     inference loop becomes unstable, the energy explodes (to 10⁸–10¹⁵), and
     accuracy falls to chance (~10%).
- **Backprop also degrades at 24 layers** (90% final, 94.7% best), but
  gradually, while PC collapsed.
- **The laptop was limited by compute, not memory.** Peak memory never
  passed 1.1 GB of the 32 GB.

## Setup

Both algorithms train the **same network**: identical sizes, He
initialization, random seed (0) and batch order. Only the learning rule differs.

| Setting | Backprop | Predictive coding |
|---|---|---|
| Architecture | 784 → 256 × depth → 10, ReLU | same |
| Depths | 2, 4, 8, 12, 16, 24 | same |
| Weight optimizer | Adam, lr 1e-3 | Adam, lr 1e-3 (fed PC's local updates) |
| Batch size / epochs | 128 / 10 | 128 / 10 |
| Loss | cross-entropy | squared-error energy, output hard-clamped to one-hot label |
| Inference | n/a | T = max(20, 3 × depth) steps, η_x = 0.1 |

Before training, `test_pc.py` verified the hand-written PC updates exactly
against autograd, and confirmed that with a soft output nudge PC reproduces
backprop's gradients (cosine 1.000000). Training uses the standard hard clamp,
which only approximates backprop. The per-layer cosine below measures how close
it gets.

## Accuracy

| Depth | Params | Backprop final | Backprop best | PC final | PC best (epoch) |
|---|---|---|---|---|---|
| 2 | 269k | 97.9% | 98.0% | 95.0% | 97.2% (5) |
| 4 | 401k | 97.9% | 97.9% | 97.4% | 97.6% (8) |
| 8 | 664k | 97.9% | 97.9% | 96.8% | 97.7% (9) |
| 12 | 927k | 97.4% | 97.8% | 95.9% | 96.0% (9) |
| 16 | 1.19M | 97.6% | 97.8% | **9.8%** | 88.5% (9) |
| 24 | 1.72M | 90.0% | 94.7% | **9.6%** | 57.7% (2) |

![Final test accuracy vs depth](results/figures/1_accuracy_vs_depth.png)

![Learning curves](results/figures/3_learning_curves.png)

## Time and memory

| Depth | PC inference steps T | Backprop s/epoch | PC s/epoch | PC slowdown | Backprop peak RAM | PC peak RAM |
|---|---|---|---|---|---|---|
| 2 | 20 | 1.2 | 11 | 10× | 564 MB | 596 MB |
| 4 | 20 | 1.7 | 19 | 11× | 591 MB | 640 MB |
| 8 | 24 | 3.2 | 42 | 13× | 637 MB | 724 MB |
| 12 | 36 | 5.0 | 103 | 21× | 696 MB | 818 MB |
| 16 | 48 | 10.0 | 184 | 18× | 759 MB | 903 MB |
| 24 | 72 | 11.2 | 376 | 34× | 859 MB | 1077 MB |

Peak RAM includes a ~370 MB baseline (Python, PyTorch and the dataset), so the
models themselves used at most ~700 MB. PC's cost grows with depth × T: each
inference step costs about one forward and backward pass, and deeper networks
were given more steps. The 24-layer PC run alone took 63 minutes.

![Training time per epoch](results/figures/2_time_vs_depth.png)

## Finding 1: the learning signal doesn't reach the bottom layers

The cosine similarity between PC's weight update and the true backprop
gradient, per layer, shows how much useful signal each layer receives
(1 = the same direction as backprop, 0 = no signal).

![PC vs backprop cosine per layer](results/figures/5_pc_bp_cosine.png)

- **Depth 2–12:** cosine of 0.4–0.9 in **every** layer, so every layer learns
  something useful.
- **Depth 16:** layers 1–3 sit at **exactly 0** for all 10 epochs.
- **Depth 24:** layers 1–9 sit at **exactly 0** for all 10 epochs.

This is the depth problem from the theory. Each inference step moves the error
down by only one layer, and the error weakens at every layer it passes through.
At depth 16 and 24, it effectively never arrives, so the bottom layers stay at
their random initial weights, and the network learns with only its top part
(88.5% at depth 16).

The error-share chart shows the same effect. The settled error is concentrated
in the last few layers, and the lower layers hold almost none:

![Share of error per layer](results/figures/4_pc_layer_error.png)

Note that at depth 8–12, the lower layers hold less than 1% of the error but
still have high cosine. A tiny signal is enough when it points the right way,
because Adam rescales update sizes per weight. The problem at depth 16+ is that
the signal there is not small but exactly zero.

## Finding 2: deep PC inference became unstable and blew up

| Run | Healthy until | Then |
|---|---|---|
| PC, depth 16 | epoch 9: 88.5%, energy settling to ~2e-4 | epoch 10: loss 1.5e8, accuracy 9.8% |
| PC, depth 24 | epoch 2: 57.7% | unstable from epoch 4; loss up to 2.9e14 by epoch 7 |

![Energy during inference](results/figures/6_pc_energy.png)

In a healthy run, the energy falls during inference and then levels off (left
panel). In the collapsed runs, the energy **rises** during inference (right
panel), and the per-layer cosine flips between positive and negative from one
layer to the next. Both are signs that the activities are oscillating instead
of settling.

**Likely cause:** inference is gradient descent on the activities, and its
step size must stay below about 2 / (1 + ‖W‖²). Before training, I checked
that η_x = 0.1 was safely under this limit for the starting weights. But
training makes the weights grow, the limit shrinks, and once it falls below
0.1, inference overshoots and diverges. The depth-2 run shows a mild version
of this too: its accuracy dropped from 97.2% at epoch 5 to 95.0% at epoch 10.

## Backprop at depth 24

Backprop held about 98% up to 16 layers, then fell to 90% final (94.7% best, at
epoch 2) at 24 layers. Its first-layer gradient norm at depth 24 (2.15) was 3×
that at depth 16 (0.72), consistent with the usual instability of plain deep
ReLU networks without normalization or skip connections. It degraded gradually,
while PC collapsed.

## Conclusions

1. On shallow-to-moderate networks (≤ 12 layers), PC trained with purely local
   updates reaches nearly the same accuracy as backprop, at 10–20× the compute.
2. PC's practical depth limit here is between 12 and 16 layers, for two
   reasons. Fixing one (for example, a smaller η_x for stability) will not fix
   the other (the bottom layers getting zero signal).
3. The comparison with matched sizes was fair. PC did not lack capacity; it
   lacked signal in its lower layers.

## Next experiments

- **Smaller η_x** (0.05, 0.02) at depth 16 and 24: should cure the blow-up but
  not the starvation, which would separate the two failure modes.
- **Larger T** (about 150 at depth 24): does more inference time get the signal
  to the bottom layers?
- **Skip connections** in both models: the change that lets recent PC research
  (μPC) train 100+ layer networks.
- **More seeds** (1, 2) to put error bars on the shallow-depth differences.

## Reproducing

```bash
source .venv/bin/activate
python test_pc.py     # correctness checks
python sweep.py       # ~2 h 10 min on this machine
python plot.py        # charts -> results/figures/
```

Raw per-epoch data for every run is in `results/*.json`, and the run log is in
`results/sweep.log`. Divergence detection was added after this sweep, so these
runs trained through their collapse. New runs stop automatically when loss
exceeds 100× its first-epoch value (use `--keep-going` to override).
