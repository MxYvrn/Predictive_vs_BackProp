"""Train one model (backprop or predictive coding) and save the results.

Examples:
    python train.py --algo bp --depth 6 --width 128
    python train.py --algo pc --depth 6 --width 128 --T 20 --eta-x 0.1
    python train.py --algo pc --depth 24 --width 256          # T = auto = max(20, 3*depth)

Results go to results/<run name>.json.
"""

import argparse
import json
import math
import os
import resource
import sys
import time

import torch

from backprop import bp_train_step
from data import batches, load_mnist
from models import MLP, make_sizes
from pc import pc_train_step

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["bp", "pc"], required=True)
    p.add_argument("--depth", type=int, default=6, help="number of hidden layers")
    p.add_argument("--width", type=int, default=128, help="neurons per hidden layer")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (weights)")
    p.add_argument("--loss", choices=["ce", "mse"], default="ce", help="backprop loss (PC always uses squared-error energy)")
    p.add_argument("--T", default="auto", help="PC inference steps; 'auto' = max(20, 3*depth)")
    p.add_argument("--eta-x", type=float, default=0.1, help="PC inference learning rate")
    p.add_argument("--cos-every", type=int, default=50, help="PC: compare update to true backprop gradient every N batches (0 = never)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-batches", type=int, default=0, help="stop each epoch after N batches (0 = full epoch; for quick tests)")
    p.add_argument("--keep-going", action="store_true", help="keep training after divergence is detected")
    p.add_argument("--name", default=None, help="results file name (default: built from the settings)")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = p.parse_args(argv)
    args.T_auto = args.T == "auto"
    if args.algo == "pc":
        args.T = max(20, 3 * args.depth) if args.T == "auto" else int(args.T)
    else:
        args.T = None
    return args


def run_name(a):
    base = f"{a.algo}_L{a.depth}_W{a.width}"
    if a.algo == "pc":
        base += f"_T{a.T}_eta{a.eta_x:g}"
    else:
        base += f"_{a.loss}"
    return base + f"_lr{a.lr:g}_s{a.seed}"


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # bytes on macOS, KB on Linux


def mean_lists(lists):
    return [sum(v) / len(v) for v in zip(*lists)] if lists else []


def main(argv=None):
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    name = a.name or run_name(a)
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, name + ".json")

    train_x, train_y, test_x, test_y = load_mnist()
    baseline_mb = peak_rss_mb()  # Python + torch + dataset, before any model exists
    model = MLP(make_sizes(a.depth, a.width), seed=a.seed)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    shuffle = torch.Generator().manual_seed(a.seed)

    print(f"{name}: {model.num_params():,} parameters, {a.depth} hidden layers x {a.width}"
          + (f", T={a.T}, eta_x={a.eta_x}" if a.algo == "pc" else f", loss={a.loss}"))

    result = {
        "name": name,
        "config": vars(a),
        "num_params": model.num_params(),
        "torch": torch.__version__,
        "init_test_acc": model.accuracy(test_x, test_y),
        "baseline_rss_mb": baseline_mb,
        "epochs": [],
        "diverged": False,
    }

    for epoch in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        logs = []
        for i, (xb, yb) in enumerate(batches(train_x, train_y, a.batch_size, shuffle)):
            if a.max_batches and i >= a.max_batches:
                break
            if a.algo == "bp":
                logs.append(bp_train_step(model, opt, xb, yb, a.loss))
            else:
                cmp = a.cos_every > 0 and i % a.cos_every == 0
                logs.append(pc_train_step(model, opt, xb, yb, a.T, a.eta_x, compare_bp=cmp))
        train_time = time.perf_counter() - t0

        test_acc = model.accuracy(test_x, test_y)
        ep = {
            "epoch": epoch,
            "test_acc": test_acc,
            "train_acc": sum(l["acc"] for l in logs) / len(logs),
            "time_s": train_time,
            "peak_rss_mb": peak_rss_mb(),
            "grad_norms": mean_lists([l["grad_norms"] for l in logs]),
        }
        if a.algo == "bp":
            ep["loss"] = sum(l["loss"] for l in logs) / len(logs)
        else:
            ep["loss"] = sum(l["ff_loss"] for l in logs) / len(logs)
            ep["energy_curve"] = mean_lists([l["energies"] for l in logs])
            ep["layer_err"] = mean_lists([l["layer_err"] for l in logs])
            cos = [l["bp_cosine"] for l in logs if "bp_cosine" in l]
            ep["bp_cosine"] = mean_lists(cos)
        result["epochs"].append(ep)

        msg = (f"  epoch {epoch:2d}  test {test_acc:.4f}  train {ep['train_acc']:.4f}  "
               f"loss {ep['loss']:.4f}  {train_time:6.1f}s  {ep['peak_rss_mb']:.0f} MB")
        if a.algo == "pc":
            e = ep["energy_curve"]
            msg += f"  energy {e[0]:.3f}->{e[-1]:.3f}"
            if ep["bp_cosine"]:
                c = ep["bp_cosine"]
                msg += f"  cos(first/last layer) {c[0]:.2f}/{c[-1]:.2f}"
        print(msg, flush=True)

        first_loss = result["epochs"][0]["loss"]
        if not math.isfinite(ep["loss"]) or ep["loss"] > 100 * first_loss:
            result["diverged"] = True
            result["diverged_epoch"] = epoch
            print("  loss blew up (diverged)" + ("" if a.keep_going else ": stopping"))
            if not a.keep_going:
                break

    result["final_test_acc"] = result["epochs"][-1]["test_acc"]
    result["best_test_acc"] = max(e["test_acc"] for e in result["epochs"])
    result["mean_epoch_time_s"] = sum(e["time_s"] for e in result["epochs"]) / len(result["epochs"])
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"saved {out_path}")
    return result


if __name__ == "__main__":
    main()
