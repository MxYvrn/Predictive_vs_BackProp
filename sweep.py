"""Run the depth sweep for both algorithms.

Each run is a separate process (so peak-memory numbers are per run), and runs
whose results file already exists are skipped, so you can stop the sweep with
Ctrl-C and start it again later without losing finished runs.

    python sweep.py                                   # the full default sweep
    python sweep.py --depths 2 4 --epochs 1           # quick test
    python sweep.py --algos pc --depths 24 --T 100    # one custom setting

Progress is printed and also appended to results/sweep.log.
"""

import argparse
import os
import subprocess
import sys
import time

from train import parse_args, run_name

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depths", type=int, nargs="+", default=[2, 4, 8, 12, 16, 24])
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--algos", nargs="+", default=["bp", "pc"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--T", default="auto")
    p.add_argument("--eta-x", default="0.1")
    p.add_argument("--extra", default="", help="extra arguments passed to train.py, e.g. \"--loss mse\"")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # cheapest first: all backprop runs, then PC from shallow to deep
    jobs = []
    for algo in a.algos:
        for depth in sorted(a.depths):
            for seed in a.seeds:
                args = ["--algo", algo, "--depth", str(depth), "--width", str(a.width),
                        "--epochs", str(a.epochs), "--seed", str(seed), "--out-dir", a.out_dir]
                if algo == "pc":
                    args += ["--T", a.T, "--eta-x", a.eta_x]
                args += a.extra.split()
                jobs.append(args)

    log_path = os.path.join(a.out_dir, "sweep.log")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"sweep start: {len(jobs)} runs")
    t_start = time.time()
    for k, args in enumerate(jobs, 1):
        name = run_name(parse_args(args))
        if os.path.exists(os.path.join(a.out_dir, name + ".json")):
            log(f"({k}/{len(jobs)}) skip {name} (already done)")
            continue
        log(f"({k}/{len(jobs)}) start {name}")
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "train.py")] + args,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = []
        for line in proc.stdout:  # stream epochs as they finish
            tail = (tail + [line.rstrip()])[-10:]
            if line.strip().startswith("epoch") or "diverged" in line:
                log("    " + line.strip())
        proc.wait()
        status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        log(f"({k}/{len(jobs)}) {status} {name} in {(time.time() - t0) / 60:.1f} min")
        if proc.returncode != 0:
            log("    " + "\n    ".join(tail))
    log(f"sweep finished in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
