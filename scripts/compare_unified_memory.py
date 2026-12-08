"""Predicted vs measured peak memory of the unified model, from the outputs of the measurement jobs
(measure_unified_lattigo.sbatch, measure_unified_heongpu.sbatch).

For each set directory given, it pairs every program's prediction (written before the run) with
the highest peak of its runs, as a memory budget must cover the worst run, and reports the error
(predicted / measured - 1): overall, per parameter set (log N, Q, P), and the largest misses.
A positive error is an overestimate (safe), a negative one an underestimate.

    python3 scripts/compare_unified_memory.py RL/fhe_rl/datasets/memory_validation/unified/lattigo/bench ...

Lattigo sets: predictions.csv + measurements.csv (peak_ram_MB). HEonGPU sets: programs.csv +
measurements.csv (exact_peak_gpu_MB, or peak_gpu_MB, the sampled one, with --sampled).
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def pairs(d: Path, sampled: bool) -> list[dict]:
    lattigo = (d / "predictions.csv").exists()
    rows = {r["index"]: r for r in csv.DictReader(open(d / ("predictions.csv" if lattigo else "programs.csv")))}
    column = "peak_ram_MB" if lattigo else ("peak_gpu_MB" if sampled else "exact_peak_gpu_MB")
    runs = defaultdict(list)
    for r in csv.DictReader(open(d / "measurements.csv")):
        if str(r["exit"]) == "0" and r.get(column, "NA") not in ("NA", ""):
            runs[r["index"]].append(float(r[column]))
    out = []
    for i, r in rows.items():
        if not r.get("unified_MB") or i not in runs:
            continue
        pred, meas = float(r["unified_MB"]), max(runs[i])
        out.append(dict(name=r["name"], params=(r["log_n"], r["q"], r["p"]), pred=pred, meas=meas,
                        err=pred / meas - 1, spread=(max(runs[i]) - min(runs[i])) / meas, at=r["unified_at_term"]))
    return out


def summary(label: str, v: list[float]) -> str:
    v = sorted(v)
    return (f"{label}: n {len(v)}, median {100 * statistics.median(v):+.1f}%, "
            f"p5 {100 * v[int(.05 * (len(v) - 1))]:+.1f}%, p95 {100 * v[int(.95 * (len(v) - 1))]:+.1f}%, "
            f"min {100 * v[0]:+.1f}%, max {100 * v[-1]:+.1f}%, under {sum(x < 0 for x in v)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--sampled", action="store_true", help="HEonGPU: the sampled peak instead of the exact one")
    parser.add_argument("--worst", type=int, default=10)
    args = parser.parse_args()
    for s in args.sets:
        d = Path(s)
        p = pairs(d, args.sampled)
        if not p:
            print(f"== {d}: no measured program")
            continue
        print(f"== {d}")
        print("   " + summary("error", [x["err"] for x in p]))
        print(f"   run-to-run spread: median {100 * statistics.median(x['spread'] for x in p):.1f}%, "
              f"max {100 * max(x['spread'] for x in p):.1f}%")
        groups = defaultdict(list)
        for x in p:
            groups[x["params"]].append(x)
        for key in sorted(groups, key=lambda k: tuple(int(v) for v in k)):
            g = groups[key]
            mb = [x["pred"] - x["meas"] for x in g]
            print(f"   logN {key[0]:>2} Q {key[1]:>2} P {key[2]}: n {len(g):3d}, measured {min(x['meas'] for x in g):8.1f}"
                  f"..{max(x['meas'] for x in g):8.1f} MB, error median {100 * statistics.median(x['err'] for x in g):+6.1f}%"
                  f" ({statistics.median(mb):+7.1f} MB), min {100 * min(x['err'] for x in g):+6.1f}%, "
                  f"max {100 * max(x['err'] for x in g):+6.1f}%")
        print("   largest misses:")
        for x in sorted(p, key=lambda x: -abs(x["err"]))[:args.worst]:
            print(f"     {x['name']:28s} {'/'.join(x['params'])}: predicted {x['pred']:8.1f} measured {x['meas']:8.1f} MB "
                  f"({100 * x['err']:+.1f}%), model peak at term {x['at'] or 'setup'}")


if __name__ == "__main__":
    main()
