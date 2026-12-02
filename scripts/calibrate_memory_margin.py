"""Calibrate the conformal margin q of the peak-RSS estimator on measured RL states.

Reads the output directories of scripts/measure_expression_memory.py (predictions.csv and
measurements.csv), e.g. the random-walk states of scripts/random_walk_states.py, and calibrates
the factor q of section 4.7 of the report (split conformal prediction):

  * a state's score is   max over its runs of the measured peak / predicted value,
    so that predicted x q covers every run of a covered state, not only a typical run;
  * the sources (the expression a walk started from, name <source>_s<step>) are split at
    random into a calibration half and a test half: the rewrites of one source are near-copies,
    so they all go to the same half, otherwise the test coverage would be too optimistic;
  * q is the ceil((n + 1)(1 - alpha))-th smallest calibration score;
  * on the test half: the fraction of states and of runs covered by predicted x q, and how much
    predicted x q overestimates (median, and per size class).

This is done for the simulation and for the bound, at 90, 95 and 99% coverage. The split with
--seed is reported in detail; --splits more random splits give the spread of the test coverage
(a single split of 30 sources can be lucky or unlucky). Finally q is the one of all the sources,
which is the value to use, and --check directories (other measured sets) are checked with it.

    python3 scripts/calibrate_memory_margin.py $V/walk_bench $V/walk_train --check $V/bench $V/train
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

LEVELS = (0.90, 0.95, 0.99)
VALUES = (("simulation", "pred"), ("bound", "bound"))


def load(out: Path) -> list[dict]:
    runs = defaultdict(list)
    for r in csv.DictReader(open(out / "measurements.csv")):
        if r["exit"] == "0" and r["peak_ram_MB"] != "NA":
            runs[r["index"]].append(float(r["peak_ram_MB"]))
    states = []
    for p in csv.DictReader(open(out / "predictions.csv")):
        if p["status"] != "ok" or not p["predicted_MB"] or p["index"] not in runs:
            continue
        source, sep, step = p["name"].rpartition("_s")
        source = source if sep and step.isdigit() else p["name"]
        states.append(dict(set=out.name, name=p["name"], source=f"{out.name}/{source}", runs=runs[p["index"]],
                           pred=float(p["predicted_MB"]), bound=float(p["bound_MB"])))
    return states


def quantile(scores: list[float], level: float) -> float:
    k = math.ceil((len(scores) + 1) * level)
    return sorted(scores)[k - 1] if k <= len(scores) else math.inf


def score(s, key):
    return max(s["runs"]) / s[key]


def evaluate(states, key, q):
    """Fraction of states and of runs covered by value x q, and overestimates (value x q / median run - 1)."""
    covered = sum(max(s["runs"]) <= s[key] * q for s in states)
    runs = [(r, s[key] * q) for s in states for r in s["runs"]]
    over = [s[key] * q / statistics.median(s["runs"]) - 1 for s in states]
    return covered / len(states), sum(r <= v for r, v in runs) / len(runs), over


def split(states, rng):
    sources = sorted({s["source"] for s in states})
    rng.shuffle(sources)
    cal = set(sources[: len(sources) // 2])
    return [s for s in states if s["source"] in cal], [s for s in states if s["source"] not in cal]


def pct(x):
    return f"{x:+.1%}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+", help="calibration data (measure_expression_memory.py outputs)")
    parser.add_argument("--check", nargs="*", default=[], help="other measured sets, checked with the final q")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits", type=int, default=200)
    args = parser.parse_args()

    states = [s for d in args.dirs for s in load(Path(d))]
    sources = {s["source"] for s in states}
    counts = ", ".join(f"{Path(d).name}: {sum(s['set'] == Path(d).name for s in states)}" for d in args.dirs)
    print(f"{len(states)} measured states from {len(sources)} sources ({counts})")

    # 1. The split with --seed, in detail.
    cal, test = split(states, random.Random(args.seed))
    print(f"\n## Split seed {args.seed}: calibration {len(cal)} states "
          f"({len({s['source'] for s in cal})} sources), test {len(test)} states "
          f"({len({s['source'] for s in test})} sources)")
    print(f"  {'value':<10} {'level':>5} {'q':>6} {'test states covered':>20} {'test runs covered':>18} "
          f"{'overestimate median (p10 ... p90)':>34} {'< 100 MB':>9} {'>= 100 MB':>9}")
    chosen = {}
    for level in LEVELS:
        cal_over = {}
        for label, key in VALUES:
            q = quantile([score(s, key) for s in cal], level)
            cov, run_cov, over = evaluate(test, key, q)
            o = sorted(over)
            small = [x for x, s in zip(over, test) if statistics.median(s["runs"]) < 100]
            large = [x for x, s in zip(over, test) if statistics.median(s["runs"]) >= 100]
            print(f"  {label:<10} {level:>5.0%} {q:6.3f} {cov:>20.1%} {run_cov:>18.1%} "
                  f"{pct(statistics.median(o)):>12} ({pct(o[len(o) // 10])} ... {pct(o[len(o) * 9 // 10])}) "
                  f"{pct(statistics.median(small)) if small else '-':>9} {pct(statistics.median(large)) if large else '-':>9}")
            cal_over[label] = statistics.median(s[key] * q / statistics.median(s["runs"]) - 1 for s in cal)
        # The rule fixed before calibration (report 4.9): at the same coverage, the value whose
        # corrected prediction overestimates less on the calibration half.
        chosen[level] = min(cal_over, key=cal_over.get)
        print(f"  -> at {level:.0%}: median overestimate on the calibration half "
              f"{', '.join(f'{k} {pct(v)}' for k, v in cal_over.items())}: {chosen[level]}")

    # 2. Spread of the test coverage over random splits.
    print(f"\n## Test coverage over {args.splits} random splits by source (mean, min, max; q mean, min, max)")
    rng = random.Random(args.seed + 1)
    results = defaultdict(list)
    for _ in range(args.splits):
        cal, test = split(states, rng)
        for level in LEVELS:
            for label, key in VALUES:
                q = quantile([score(s, key) for s in cal], level)
                results[label, level].append((evaluate(test, key, q)[0], q))
    for (label, level), r in sorted(results.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cov, qs = [c for c, _ in r], [q for _, q in r]
        print(f"  {label:<10} {level:>4.0%}: coverage {statistics.mean(cov):.1%} ({min(cov):.1%} ... {max(cov):.1%}), "
              f"q {statistics.mean(qs):.3f} ({min(qs):.3f} ... {max(qs):.3f})")

    # 3. q from all the sources (the value to use), and the other measured sets checked with it.
    print("\n## q from all the states (the value to use)")
    final = {}
    for level in LEVELS:
        for label, key in VALUES:
            final[label, level] = quantile([score(s, key) for s in states], level)
        print(f"  {level:.0%}: " + ", ".join(f"{label} q = {final[label, level]:.3f}" for label, _ in VALUES)
              + f"  (rule: {chosen[level]})")
    for d in args.check:
        other = load(Path(d))
        print(f"\n## Check: {Path(d).name} ({len(other)} measured states), with the q of all the walk states")
        for level in LEVELS:
            for label, key in VALUES:
                cov, run_cov, over = evaluate(other, key, final[label, level])
                worst = max(other, key=lambda s: score(s, key))
                print(f"  {label:<10} {level:>4.0%}: states covered {cov:.1%}, runs covered {run_cov:.1%}, "
                      f"overestimate median {pct(statistics.median(over))}; highest score {score(worst, key):.3f} "
                      f"({worst['name']}, {statistics.median(worst['runs']):.0f} MB)")


if __name__ == "__main__":
    main()
