#!/usr/bin/env python3
"""Figure fig:tradeoff-evolution (figures/tradeoff-evolution.pdf) and the numbers of Section
evaluation:tradeoff-evolution.

Execution time (relative to w_keys = 0, geometric mean over the 46 benchmarks) and rotation key size
(mean) of the joint agent's circuits for w_keys = 0 ... 0.9, at B = 369 bits
(e2e_certified_2026-11-07). The figure is drawn by scripts/plot_tradeoff_evolution.py.

    python scripts/paper/fig_tradeoff_evolution.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402
import plot_tradeoff_evolution as T  # noqa: E402  (scripts/plot_tradeoff_evolution.py)

BUDGET = "369"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    rows = T.load(str(C.require(C.E2E_JOINT).parent), BUDGET)
    ws, exec_vals, key_vals = T.aggregate(rows, seconds=False)
    for w, e, k in zip(ws, exec_vals, key_vals):
        print(f"w_keys = {w:.1f}: execution time x{e:.3f}, key size {k:.2f} MB")
    i = ws.index(0.2)
    print(f"\nw_keys = 0.2: key size -{1 - key_vals[i] / key_vals[0]:.0%} (\\ResKeyWeightKeyReduction), "
          f"execution time +{exec_vals[i] - 1:.0%} (\\ResKeyWeightExecIncrease)")
    i = ws.index(0.5)
    no_rot = all(float(r["rotate_rows"]) == 0 for r in rows if round(float(r["w_keys"]), 2) >= 0.5)
    print(f"w_keys = 0.5: execution time +{exec_vals[i] - 1:.0%}; no rotation for w_keys >= 0.5: {no_rot}")
    within = all(float(r["Remaining_noise_budget"]) > 0 for r in rows)
    print(f"all circuits decrypt (remaining noise budget > 0): {within}")
    T.plot(ws, exec_vals, key_vals, False, str(out / "figures" / "tradeoff-evolution.pdf"))


if __name__ == "__main__":
    main()
