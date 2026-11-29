#!/usr/bin/env python3
"""Figure fig:exp-joint-vs-separated (figures/exp2_bench.png) and the numbers of Section
evaluation:joint-vs-separated.

Joint agent (e2e_certified_2026-11-07) vs. the separated pipeline (e2e_separated_2026-11-08), both
at B = 230 bits. The figure is at w = [0.9, 0.1]; the text also compares the preferences
w_exec = 1.0 ... 0.6 of the separated run.

Aggregation: execution and compilation time as geometric means of per-benchmark ratios; rotation
key size as the ratio of the mean sizes (circuits without keys have an empty 0.125 MB key file, so
a geometric mean of ratios is not meaningful).

    python scripts/paper/fig_joint_vs_separated.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BUDGET, W_KEYS = 230, 0.1
BLUE, ORANGE = "#1F77B4", "#FF7F0E"


def load():
    joint = C.load_e2e(C.require(C.E2E_JOINT), BUDGET)
    sep = C.load_e2e(C.require(C.E2E_SEPARATED), BUDGET)
    return joint, sep


def numbers(joint, sep):
    rows = {}
    for wk in sorted(sep["w_keys"].unique()):
        s = C.one_per_benchmark(sep[np.isclose(sep.w_keys, wk)])
        j = C.one_per_benchmark(joint[np.isclose(joint.w_keys, wk)]).loc[s.index]
        rows[wk] = (j, s)
        print(f"w_exec = {1 - wk:.1f} ({len(s)} benchmarks): joint/separated exec {C.gmean(j[C.EXEC] / s[C.EXEC]):.3f} (geo), "
              f"keys {j[C.KEYS].mean():.1f}/{s[C.KEYS].mean():.1f} MB = {j[C.KEYS].mean() / s[C.KEYS].mean():.3f}, "
              f"compile {C.gmean(j[C.COMPILE] / s[C.COMPILE]):.3f} (geo); "
              f"no rotation key: joint {(j.rotate_rows == 0).sum()}, separated {(s.rotate_rows == 0).sum()}")
    j, s = rows[W_KEYS]
    print(f"\nAt w = [0.9, 0.1]: {1 - j[C.KEYS].mean() / s[C.KEYS].mean():.0%} less key size (\\ResJointKeyReduction), "
          f"{C.gmean(j[C.EXEC] / s[C.EXEC]) - 1:.1%} slower (\\ResJointExecSlowdown), "
          f"{1 - C.gmean(j[C.COMPILE] / s[C.COMPILE]):.0%} faster compilation")
    lo, hi = min(rows), max(rows)
    for name, idx in (("joint", 0), ("separated", 1)):
        a, b = rows[lo][idx], rows[hi][idx].loc[rows[lo][idx].index]
        print(f"{name}: w_exec {1 - lo:.1f} -> {1 - hi:.1f}: key size -{1 - b[C.KEYS].mean() / a[C.KEYS].mean():.0%}, "
              f"execution time +{C.gmean(b[C.EXEC] / a[C.EXEC]) - 1:.0%}")
    sep_s1 = C.one_per_benchmark(sep[np.isclose(sep.w_keys, W_KEYS)])
    if "stage1_keys" in sep_s1:
        nokey = sep_s1[sep_s1.rotate_rows == 0]
        print(f"separated circuits without keys whose stage-1 output had none: {(nokey.stage1_keys == 0).sum()} / {len(nokey)}")


def plot(joint, sep, out):
    plt = C.setup_matplotlib()
    j = C.one_per_benchmark(joint[np.isclose(joint.w_keys, W_KEYS)])
    s = C.one_per_benchmark(sep[np.isclose(sep.w_keys, W_KEYS)])
    keys = C.suite_order(s.index)
    x, w = np.arange(len(keys)), 0.36
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    panels = [(C.EXEC, "Execution Time", "circuit_execution_time (s)", True),
              (C.KEYS, "Rotation Key Size", "rotation_key_size (MB)", False),
              (C.COMPILE, "Compilation Time", "compile_time (s)", True)]
    for ax, (col, title, ylabel, log) in zip(axes, panels):
        jv, sv = j.loc[keys, col].to_numpy(), s.loc[keys, col].to_numpy()
        if col == C.KEYS:   # an empty key file (no rotation key) is drawn as 0
            jv, sv = np.where(j.loc[keys, "rotate_rows"] == 0, 0, jv), np.where(s.loc[keys, "rotate_rows"] == 0, 0, sv)
        ax.bar(x - w / 2, jv, w, color=BLUE, label="Lagrangian joint")
        ax.bar(x + w / 2, sv, w, color=ORANGE, label="Lagrangian separated")
        if log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 3)
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([C.bar_label(k) for k in keys], rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    path = Path(out) / "figures" / "exp2_bench.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)
    joint, sep = load()
    numbers(joint, sep)
    plot(joint, sep, out)


if __name__ == "__main__":
    main()
