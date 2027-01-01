# Predictive Coding vs Backprop on MNIST

Two copies of the same ReLU MLP, trained on MNIST with two different learning rules:

- **Backprop:** forward pass, cross-entropy loss, autograd, Adam.
- **Predictive coding (PC):** clamp image and label, let the hidden activities
  settle for T inference steps, then update each weight from purely local errors.

The networks are identical (same sizes, He init, seed and batch order), so any
difference comes from the learning rule. The main experiment is a **depth
sweep** (2 to 24 hidden layers of 256), to see where and why PC falls behind as
networks get deeper.

## Setup

Built for an Intel Mac (PyTorch's last Intel-Mac release is 2.2.2), runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data.py        # downloads MNIST (~11 MB) into data/
python test_pc.py     # checks the hand-written PC math against autograd
```

torchvision is not used (this machine's Python lacks the `lzma` module it
needs), so `data.py` downloads and parses the original MNIST files itself.

## Running

```bash
# one run
python train.py --algo bp --depth 6 --width 128
python train.py --algo pc --depth 6 --width 128 --T 20 --eta-x 0.1

# the full sweep (both algorithms, depths 2 4 8 12 16 24, width 256, 10 epochs)
python sweep.py                      # about 2 hours; Ctrl-C safe, finished runs are skipped
tail -f results/sweep.log            # watch progress from another terminal

# charts
python plot.py                       # -> results/figures/
```

Useful `train.py` options: `--epochs`, `--batch-size`, `--lr`, `--T` (`auto` =
max(20, 3 x depth)), `--eta-x`, `--loss mse` (backprop with PC's output
objective, as a control), `--seed`, `--max-batches N` (quick tests).

## Files

| File | What it does |
|---|---|
| `data.py` | Downloads and loads MNIST as in-memory tensors (784 pixels scaled to 0-1) |
| `models.py` | The shared MLP: weights, biases, He init, ReLU |
| `backprop.py` | Backprop training step |
| `pc.py` | PC training step: clamp, init, T inference steps, local weight update |
| `test_pc.py` | Correctness checks for the PC math |
| `train.py` | Trains one model and saves `results/<name>.json` |
| `sweep.py` | Runs the depth sweep, one process per run |
| `plot.py` | Makes the comparison charts |

## How predictive coding works here

For each layer: prediction `mu_l = W_l ReLU(x_{l-1}) + b_l`, error
`eps_l = x_l - mu_l`, energy `F = 1/2 sum ||eps_l||^2`.

1. **Clamp** `x_0` = image, `x_L` = one-hot label.
2. **Init** the hidden `x_l` with a forward pass (so hidden errors start at 0).
3. **Inference**, T times: `x_l += eta_x * (-eps_l + ReLU'(x_l) * W_{l+1}^T eps_{l+1})`.
   Weights and biases do not change during this phase.
4. **Learn**, once: `dF/dW_l = -eps_l ReLU(x_{l-1})^T`, `dF/db_l = -eps_l`, given to Adam.

At test time no label is clamped, so prediction is a plain forward pass.

## What is measured

Each run's JSON has, per epoch: test/train accuracy, loss, time, peak memory and
per-layer gradient norms. PC runs also record:

- **energy_curve**: the energy at each of the T inference steps (is it settling?)
- **layer_err**: the settled squared error in each layer (where is the error?)
- **bp_cosine**: per layer, the cosine similarity between PC's weight update
  and the true backprop gradient of the same objective (does PC still compute
  something like backprop?)

`baseline_rss_mb` is the memory before any model exists (Python, torch and the
dataset, about 370 MB), so model memory is `peak_rss_mb - baseline_rss_mb`.

## Notes from the correctness test

`test_pc.py` confirms the inference and weight updates exactly match autograd
on the energy. It also confirms the theory: with a *soft* nudge (output free,
gently pulled toward the label) and inference run to convergence, PC's updates
equal backprop's gradients (cosine 1.000000). Training uses the standard *hard*
clamp, where the match is only approximate. `bp_cosine` measures how close it
gets in practice.
