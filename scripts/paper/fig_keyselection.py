#!/usr/bin/env python3
"""Figure fig:exp-unified-vs-original (figures/fig_keyselection.png) and the numbers of Section
evaluation:unified-vs-original.

Lagrangian at B = 369 bits, w = [0.9, 0.1] (e2e_certified_2026-11-07) vs. CHEHAB RL without the
rotation key selection pass (original_agent_e2e_2026-11-07) and with the pass at thresholds k.
Sort 4 is excluded (the pass fails on it): 45 benchmarks.

The runs of CHEHAB RL with the pass are not in the repository. Give one e2e result file per
threshold (CSV or workbook with sheet all_runs, columns of scripts/run_benchmarks_unified.py:
benchmark, circuit_execution_time (s), rotation_keys_size (MB), compile_time (s)):

    python scripts/paper/fig_keyselection.py --pass 1=<k1.csv> --pass 2=<k2.csv> --pass 3=<k3.csv>

Without --pass, only the comparison with CHEHAB RL without the pass is printed and drawn.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BUDGET, W_KEYS = 369, 0.1
EXCLUDED = ["sort_4"]
MARKERS = {"none": ("o", "#d62728"), 1: ("^", "#2ca02c"), 2: ("s", "#9467bd"), 3: ("D", "#8c564b")}


def compare(name, ours, base):
    keys = ours.index
    speed = base.loc[keys, C.EXEC] / ours[C.EXEC]
    time_red = 1 - C.gmean(ours[C.EXEC] / base.loc[keys, C.EXEC])
    key_red = 1 - ours[C.KEYS].mean() / base.loc[keys, C.KEYS].mean()
    comp = C.gmean(ours[C.COMPILE] / base.loc[keys, C.COMPILE])
    print(f"vs. CHEHAB RL {name} ({len(keys)} benchmarks): faster or as fast on {(speed >= 1).mean():.0%}, "
          f"execution time -{time_red:.0%} (geo), rotation key size {'-' if key_red >= 0 else '+'}{abs(key_red):.0%} "
          f"(ratio of means), compilation time x{comp:.2f} (geo)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    ap.add_argument("--pass", dest="passes", action="append", default=[], metavar="K=PATH",
                    help="results of CHEHAB RL with the key selection pass at threshold K")
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    ours = C.one_per_benchmark(C.load_e2e(C.require(C.E2E_JOINT), BUDGET, W_KEYS)).drop(EXCLUDED)
    baselines = {"none": C.one_per_benchmark(C.load_e2e(C.require(C.E2E_CHEHAB_RL)))}
    for spec in args.passes:
        k, path = spec.split("=", 1)
        baselines[int(k)] = C.one_per_benchmark(C.load_e2e(C.require(path)))
    for name, base in baselines.items():
        missing = sorted(set(ours.index) - set(base.index))
        if missing:
            raise SystemExit(f"CHEHAB RL ({name}) has no result for: {', '.join(missing)}")
        compare("without the pass" if name == "none" else f"with the pass, k = {name}", ours, base)
    if not args.passes:
        print("NOTE: no --pass file given; the k = 1, 2, 3 markers are not drawn.")

    plt = C.setup_matplotlib()
    keys = C.suite_order(ours.index)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    panels = [(C.EXEC, "Execution time (s)", True), (C.KEYS, "Rotation key size (MB)", False),
              (C.COMPILE, "Compile time (s)", True)]
    for ax, (col, ylabel, log) in zip(axes, panels):
        ax.bar(x, ours.loc[keys, col], 0.6, color="#1F77B4", label="Lagrangian")
        for name, base in baselines.items():
            m, c = MARKERS[name]
            label = "CHEHAB RL (no pass)" if name == "none" else f"CHEHAB RL ($k={name}$)"
            ax.scatter(x, base.loc[keys, col], marker=m, s=14, color=c, zorder=3, label=label)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", ncol=len(baselines) + 1, frameon=False, fontsize=8)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([C.bar_label(k) for k in keys], rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    path = out / "figures" / "fig_keyselection.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
