#!/usr/bin/env python3
"""Figure fig:exp-coyote (figures/exp_coyote.pdf) and the numbers of Section evaluation:coyote.

Lagrangian at B = 369 bits, w = [0.9, 0.1] (e2e_certified_2026-11-07) vs. Coyote
(RL/test_results/coyote_results.csv). The figure is drawn by scripts/plot_coyote_comparison.py,
which produced the current paper figure.

    python scripts/paper/fig_coyote.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

BUDGET, W_KEYS = 369, 0.1
COYOTE_KEYS_MB = 468.1   # full Galois key set of SEAL's create_galois_keys (scripts/measure_galois_key_set.cpp)


def numbers(ours, coyote):
    failed = set(C.COYOTE_FAILED)
    valid = [k for k in ours.index if k not in failed]
    speed = coyote.loc[valid, C.EXEC] / ours.loc[valid, C.EXEC]
    comp = coyote.loc[ours.index, C.COMPILE] / ours[C.COMPILE]
    used = lambda left: C.FRESH_NOISE_BITS - left
    noise = used(coyote.loc[valid, C.NOISE_LEFT]) / used(ours.loc[valid, C.NOISE_LEFT])
    keys = ours[C.KEYS]
    print(f"Benchmarks: {len(ours)}; Coyote fails (noise budget): {', '.join(sorted(failed))}")
    print(f"Lagrangian faster or as fast: {(speed >= 1).sum()} / {len(valid)}")
    print(f"Execution speedup, geometric mean over {len(valid)}: {C.gmean(speed):.2f}x   (\\ResCoyoteExecGeo)")
    for k, v in speed.sort_values(ascending=False).head(2).items():
        print(f"  largest gain: {k} {v:.0f}x")
    for k, v in speed[speed < 1].items():
        print(f"  slowdown: {k} {v:.2f}x")
    print(f"Compilation speedup, geometric mean over {len(ours)}: {C.gmean(comp):.1f}x   (\\ResCoyoteCompGeo)")
    for k, v in comp[comp < 1].items():
        print(f"  slower compilation: {k}: Coyote {coyote.at[k, C.COMPILE]:.1f} s, Lagrangian {ours.at[k, C.COMPILE]:.1f} s")
    print(f"Noise consumed, Coyote / Lagrangian, geometric mean: {C.gmean(noise):.1f}x   (\\ResCoyoteNoiseGeo)")
    print(f"Rotation key size: mean {keys.mean():.1f} MB, {1 - keys.mean() / COYOTE_KEYS_MB:.0%} less than "
          f"Coyote ({COYOTE_KEYS_MB} MB)   (\\ResCoyoteKeyReduction)")
    print(f"  no rotation key: {(ours['rotate_rows'] == 0).sum()} / {len(ours)}; "
          f"largest: {keys.idxmax()} {keys.max():.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    ours = C.one_per_benchmark(C.load_e2e(C.require(C.E2E_JOINT), BUDGET, W_KEYS))
    coyote = C.load_coyote(C.require(C.COYOTE))
    numbers(ours, coyote)

    import plot_coyote_comparison as plot  # scripts/plot_coyote_comparison.py
    sys.argv = ["plot_coyote_comparison.py", "--ours", str(C.E2E_JOINT), "--coyote", str(C.COYOTE),
                "--out", str(out / "figures" / "exp_coyote"), "--budget", str(BUDGET), "--w-keys", str(W_KEYS)]
    import matplotlib
    matplotlib.use("Agg")
    plot.main()


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
