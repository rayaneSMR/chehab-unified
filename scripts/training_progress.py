"""Are trainings still learning? Read from their logs, while they run or after.

    python scripts/training_progress.py A=logs/train_..._<job>.log,... D=logs/...      (one log per seed)

Every rollout of a training prints two results of the episodes it finished:
  met    share of the episodes that end within their budget ("Safe Compliance"; no budget counts as met)
  speed  mean reduction of C_exec from the starting program, in %
Runs that sample the same programs and budgets can be compared on them; their rewards cannot, since each
method defines its own.

The last --window steps are cut into --bins equal parts, and the median rollout of each part is tested for a trend
with the Mann-Kendall test (Mann 1945, Kendall 1975); its size is the Theil-Sen slope (Sen 1968), in
points per million steps. "up" and "down": p < 0.05. "flat": no trend found in this window, which does
not prove that none would appear later. Both results count, since one can rise while the other falls.
Medians, because a program that starts at C_exec 0 (only additions) and gets a multiplication has a
reduction of minus millions of %, which would drown the mean of the rollouts.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, theilslopes

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROLLOUT = re.compile(r"\[Rollout Complete @ Step ([\d,]+)")
RESULT = re.compile(r"Exec:\s*([+-]?[\d.]+)%.*Safe Compliance:\s*([\d.]+)%")


def read(path: str) -> np.ndarray:
    """(step, met, speed) per rollout."""
    rows, step = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if m := ROLLOUT.search(line):
                step = int(m.group(1).replace(",", ""))
            elif step is not None and (m := RESULT.search(ANSI.sub("", line))):
                rows.append((step, float(m.group(2)), float(m.group(1))))
                step = None
    return np.array(rows, dtype=float).reshape(-1, 3)


def trend(steps, values, start, end, bins):
    """(slope per million steps, p) of the median of each bin of (start, end]."""
    edges = np.linspace(start, end, bins + 1)
    part = [values[(steps > a) & (steps <= b)] for a, b in zip(edges, edges[1:])]
    if any(len(p) == 0 for p in part):
        return None
    level, mid = np.array([np.median(p) for p in part]), (edges[:-1] + edges[1:]) / 2e6
    if np.ptp(level) == 0:
        return 0.0, 1.0
    return theilslopes(level, mid)[0], kendalltau(mid, level)[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", nargs="+", help="label=log,log,...")
    p.add_argument("--window", type=float, default=1e6, help="steps at the end that are tested")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--every", type=float, default=500_000, help="steps per column of the learning curves")
    args = p.parse_args()

    runs = []
    for spec in args.method:
        label, _, logs = spec.partition("=")
        for log in filter(None, logs.split(",")):
            data = read(log)
            if len(data) == 0:
                print(f"{log}: no finished rollout")
                continue
            job = re.findall(r"\d+", Path(log).stem)
            runs.append((label, job[-1] if job else Path(log).stem, data))
    if not runs:
        raise SystemExit("nothing to read")
    # The same steps for every run, so that no method is judged after a longer training.
    common = min(d[-1, 0] for *_, d in runs)

    for col, title in ((1, "met (%)"), (2, "speed: C_exec reduction (%)")):
        edges = np.arange(0, max(d[-1, 0] for *_, d in runs) + args.every, args.every)
        print(f"\n{title}, median rollout of each {args.every / 1e6:g}M steps, up to step (M)")
        print(f"{'run':<14}" + "".join(f"{b / 1e6:>8.1f}" for b in edges[1:]))
        for label, job, d in runs:
            cells = [d[(d[:, 0] > a) & (d[:, 0] <= b), col] for a, b in zip(edges, edges[1:])]
            print(f"{label + ' ' + job:<14}" + "".join(f"{np.median(c):>8.1f}" if len(c) else f"{'':>8}" for c in cells))

    print(f"\nTrend over each run's last {args.window / 1e6:g}M steps (points per million steps)")
    print(f"{'run':<14} {'step':>10} {'met':>22} {'speed':>22}")
    for label, job, d in runs:
        cells = []
        for col in (1, 2):
            t = trend(d[:, 0], d[:, col], d[-1, 0] - args.window, d[-1, 0], args.bins)
            if t is None:
                cells.append("too short")
                continue
            slope, pv = t
            cells.append(f"{'flat' if pv >= 0.05 else 'up' if slope > 0 else 'down'} {slope:+.1f} (p={pv:.2f})")
        print(f"{label + ' ' + job:<14} {int(d[-1, 0]):>10,} {cells[0]:>22} {cells[1]:>22}")

    print(f"\nMethods at the same training length, steps {max(0, common - args.window):,.0f} to {common:,.0f}: "
          "mean of the seeds [lowest, highest]")
    for label in dict.fromkeys(r[0] for r in runs):
        out = []
        for col in (1, 2):
            v = [np.median(d[(d[:, 0] > common - args.window) & (d[:, 0] <= common), col])
                 for lab, _, d in runs if lab == label]
            out.append(f"{np.mean(v):6.1f} [{min(v):.1f}, {max(v):.1f}]")
        print(f"  {label:<6} met {out[0]}   speed {out[1]}")


if __name__ == "__main__":
    main()
