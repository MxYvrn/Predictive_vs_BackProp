"""Make comparison charts from results/*.json.

    python plot.py                 # all runs at width 256 -> results/figures/
    python plot.py --width 128

Figures:
  1_accuracy_vs_depth.png    final test accuracy, backprop vs PC
  2_time_vs_depth.png        seconds per training epoch (log scale)
  3_learning_curves.png      test accuracy per epoch, one panel per depth
  4_pc_layer_error.png       where PC's settled error sits, layer by layer
  5_pc_bp_cosine.png         how closely PC's update matches backprop's, per layer
  6_pc_energy.png            energy during the T inference steps (last epoch)
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))

# Reference palette (validated categorical slots 1-2, sequential blue ramp)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"Backprop": "#257de0", "Predictive coding": "#f47230"}
EXTRA = ["#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "axes.edgecolor": "#bdbdbd", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def series_name(cfg):
    if cfg["algo"] == "bp":
        return "Backprop" if cfg["loss"] == "ce" else "Backprop (MSE loss)"
    if cfg.get("T_auto", False) and cfg["eta_x"] == 0.1:
        return "Predictive coding"
    return f"PC (T={cfg['T']}, eta={cfg['eta_x']:g})"


def load(results_dir, width):
    """{series: {depth: [runs over seeds]}}"""
    data = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        if r["config"]["width"] != width:
            continue
        data[series_name(r["config"])][r["config"]["depth"]].append(r)
    return data


def color_for(name, i):
    return SERIES.get(name, EXTRA[i % len(EXTRA)])


def mean(v):
    return sum(v) / len(v)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=9,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.plot([], [], color=color)  # keep color cycle untouched


def per_depth_lines(ax, data, value_fn, ylabel, logy=False, fmt="{:.3f}"):
    for i, (name, by_depth) in enumerate(sorted(data.items())):
        depths = sorted(by_depth)
        ys = [mean([value_fn(r) for r in by_depth[d]]) for d in depths]
        c = color_for(name, i)
        ax.plot(depths, ys, "-o", color=c, label=name,
                markeredgecolor="white", markeredgewidth=1.5)
        end_label(ax, depths[-1], ys[-1], fmt.format(ys[-1]), c)
    ax.set_xlabel("hidden layers (depth)")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    all_depths = sorted({d for s in data.values() for d in s})
    ax.set_xticks(all_depths)
    ax.legend(loc="best")


def fig_accuracy(data, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    per_depth_lines(ax, data, lambda r: r["final_test_acc"] * 100, "test accuracy (%)", fmt="{:.1f}%")
    ax.set_title("Final test accuracy vs depth")
    fig.savefig(os.path.join(out, "1_accuracy_vs_depth.png"))
    plt.close(fig)


def fig_time(data, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    per_depth_lines(ax, data, lambda r: r["mean_epoch_time_s"], "seconds per epoch (log scale)",
                    logy=True, fmt="{:.0f}s")
    ax.set_title("Training time per epoch vs depth")
    fig.savefig(os.path.join(out, "2_time_vs_depth.png"))
    plt.close(fig)


def fig_learning_curves(data, out):
    depths = sorted({d for s in data.values() for d in s})
    n = len(depths)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), sharey=True, squeeze=False)
    for ax, d in zip(axes.flat, depths):
        for i, (name, by_depth) in enumerate(sorted(data.items())):
            if d not in by_depth:
                continue
            runs = by_depth[d]
            n_ep = min(len(r["epochs"]) for r in runs)
            ys = [mean([r["epochs"][e]["test_acc"] * 100 for r in runs]) for e in range(n_ep)]
            ax.plot(range(1, n_ep + 1), ys, color=color_for(name, i), label=name)
        ax.set_title(f"{d} hidden layers")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy (%)")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "3_learning_curves.png"))
    plt.close(fig)


def best_epoch(run):
    return max(run["epochs"], key=lambda e: e["test_acc"])


def depth_grid(n):
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.9 * rows), sharey=True, squeeze=False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    return fig, axes


BEST, LAST = SERIES["Predictive coding"], "#9c9c9c"


def pc_layer_fig(data, out, key, fname, title, ylabel, normalise=False, ylim=None):
    """One panel per depth: the per-layer value at the best epoch (orange) and
    at the last epoch (gray, only when it differs, i.e. the run collapsed)."""
    pc = data.get("Predictive coding")
    if not pc:
        return
    depths = sorted(pc)
    fig, axes = depth_grid(len(depths))
    for ax, d in zip(axes.flat, depths):
        run = pc[d][0]
        picks = [("best epoch", best_epoch(run), BEST)]
        if run["epochs"][-1] is not picks[0][1]:
            picks.append(("last epoch", run["epochs"][-1], LAST))
        for label, ep, c in picks:
            vals = ep.get(key)
            if not vals:
                continue
            if normalise:
                s = sum(vals)
                vals = [v / s * 100 for v in vals] if s > 0 else vals
            ax.plot(range(1, len(vals) + 1), vals, "-o", color=c, markersize=3.5, linewidth=1.6,
                    label=f"{label} ({ep['epoch']}, {ep['test_acc'] * 100:.0f}%)")
        if ylim:
            ax.set_ylim(*ylim)
            ax.axhline(0, color="#bdbdbd", linewidth=1, zorder=1)
        ax.set_title(f"{d} hidden layers")
        ax.set_xlabel("layer (right end = output)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper left", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def fig_energy(data, out):
    """Energy during inference, log scale, at the best and at the last epoch."""
    pc = data.get("Predictive coding")
    if not pc:
        return
    depths = sorted(pc)
    colors = RAMP[-len(depths):] if len(depths) <= len(RAMP) else RAMP * 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, which in zip(axes, ["best", "last"]):
        for d, c in zip(depths, colors):
            run = pc[d][0]
            ep = best_epoch(run) if which == "best" else run["epochs"][-1]
            ax.plot(range(len(ep["energy_curve"])), ep["energy_curve"], color=c, linewidth=1.6,
                    label=f"{d} layers")
        ax.set_yscale("log")
        ax.set_xlabel("inference step t")
        ax.set_title("best epoch of each run" if which == "best" else "last epoch of each run")
    axes[0].set_ylabel("energy (log scale)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="depth")
    fig.suptitle("PC inference: energy over the T steps (should fall, then flatten)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "6_pc_energy.png"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)

    data = load(a.results, a.width)
    if not data:
        print(f"no results at width {a.width} in {a.results}")
        return
    fig_accuracy(data, out)
    fig_time(data, out)
    fig_learning_curves(data, out)
    pc_layer_fig(data, out, "layer_err", "4_pc_layer_error.png",
                 "PC: share of settled error in each layer",
                 "share of total error (%)", normalise=True)
    pc_layer_fig(data, out, "bp_cosine", "5_pc_bp_cosine.png",
                 "PC vs backprop: cosine similarity of weight updates, per layer",
                 "cosine similarity (1 = same direction)", ylim=(-0.4, 1.05))
    fig_energy(data, out)

    print("summary (final test accuracy, seconds/epoch):")
    for name, by_depth in sorted(data.items()):
        row = ", ".join(f"L{d}: {mean([r['final_test_acc'] for r in rs]) * 100:.1f}% "
                        f"{mean([r['mean_epoch_time_s'] for r in rs]):.0f}s"
                        for d, rs in sorted(by_depth.items()))
        print(f"  {name}: {row}")
    print(f"figures saved to {out}")


if __name__ == "__main__":
    main()
