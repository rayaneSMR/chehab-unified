#!/usr/bin/env python3
"""Figure fig:threshold-noise (figures/noise_distribution.png).

Initial estimated noise of the 46 benchmarks (e2e_certified_2026-11-07, column initial_noise_est)
and of the 60 near-threshold benchmarks (threshold_e2e_w0.9, column initial_noise_est), with the
budgets B = 230, 236 and 369.

    python scripts/paper/fig_noise_distribution.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BUDGETS = [(230, "--"), (236, ":"), (369, "-.")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    bench = C.load_e2e(C.require(C.E2E_JOINT)).drop_duplicates("key")["initial_noise_est"].to_numpy()
    thr = pd.read_excel(C.require(C.THRESHOLD_E2E), sheet_name="per_program")
    near = thr["initial_noise_est"].to_numpy()
    print(f"benchmarks: {len(bench)}, initial noise {bench.min():.0f}-{bench.max():.0f} bits")
    print(f"near-threshold: {len(near)}")
    for b, g in thr.groupby("B"):
        r = g.initial_noise_est / b
        print(f"  B = {b}: {len(g)} programs, initial noise {100 * r.min():.0f}-{100 * r.max():.0f}% of B, "
              f"{(g.initial_noise_est <= b).sum()} start within B")

    plt = C.setup_matplotlib()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.0))
    a1.hist(bench, bins=np.arange(0, 451, 15), rwidth=0.85, color="#1F77B4")
    a1.set_title(f"Benchmarks ({len(bench)})")
    a1.set_ylabel("Number of programs")
    a2.hist(near, bins=np.arange(175, 400, 25), rwidth=0.85, color="#FF7F0E")
    a2.set_title(f"Near-Threshold benchmarks ({len(near)})")
    for ax in (a1, a2):
        for b, ls in BUDGETS:
            ax.axvline(b, color="#333333", ls=ls, lw=1.2, label=f"$B$ = {b}")
        ax.set_xlabel("Initial estimated noise (bits)")
        ax.grid(axis="y", ls="--", lw=0.5, alpha=0.6)
        ax.set_axisbelow(True)
    a2.legend(loc="upper center", fontsize=8)
    fig.tight_layout()
    path = out / "figures" / "noise_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
