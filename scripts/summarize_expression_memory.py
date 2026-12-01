"""Summarize the output of scripts/measure_expression_memory.py: predicted vs measured peak RSS.

For each output directory, prints one line per program (parameters, operation mix, live peak,
prediction, bound, measured median and range, error), then the error distribution overall and
by operation mix, and the rank agreement (Kendall tau) between predictions and measurements.

    python3 scripts/summarize_expression_memory.py <out dir> [<out dir> ...] [--quiet]
"""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def kendall_tau(xs, ys):
    concordant = discordant = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            s = (xs[i] - xs[j]) * (ys[i] - ys[j])
            concordant += s > 0
            discordant += s < 0
    pairs = concordant + discordant
    return (concordant - discordant) / pairs if pairs else float("nan")


def quantiles(values):
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]
    return f"median {pick(0.5):+.1%}, p10 {pick(0.1):+.1%}, p90 {pick(0.9):+.1%}, min {v[0]:+.1%}, max {v[-1]:+.1%}"


def summarize(out: Path, quiet: bool):
    preds = {r["index"]: r for r in csv.DictReader(open(out / "predictions.csv"))}
    runs = defaultdict(list)
    failed = {}
    for r in csv.DictReader(open(out / "measurements.csv")):
        if r["exit"] == "0" and r["peak_ram_MB"] != "NA":
            runs[r["index"]].append(float(r["peak_ram_MB"]))
        else:
            failed[r["index"]] = f"run exit {r['exit']}"
    status = Counter(p["status"].split(":")[0] for p in preds.values())
    print(f"### {out.name}: {len(preds)} expressions, status {dict(status)}, measured {len(runs)}, "
          f"failed runs {len(failed)}")

    rows = []
    for idx, p in preds.items():
        if idx not in runs or not p["predicted_MB"]:
            continue
        ops = Counter(t.get("op") for t in json.load(open(out / idx / "program.json"))["terms"] if t["role"] == "op")
        mix = "".join(c for c, names in (("M", ("mul", "square")), ("R", ("rotate",)), ("B", ("bootstrap",)))
                      if any(ops[n] for n in names)) or "add-only"
        measured = statistics.median(runs[idx])
        rows.append(dict(idx=idx, p=p, mix=mix, ops=sum(ops.values()), measured=measured,
                         lo=min(runs[idx]), hi=max(runs[idx]), pred=float(p["predicted_MB"]),
                         bound=float(p["bound_MB"])))
    rows.sort(key=lambda r: r["measured"])
    if not quiet:
        print(f"  {'idx':>5} {'N':>3} {'q':>2} {'keys':>4} {'ops':>5} {'mix':>8} {'live':>8} {'pred':>8} "
              f"{'bound':>8} {'measured (min-max)':>24} {'err':>7} {'bound err':>9}")
        for r in rows:
            p = r["p"]
            print(f"  {r['idx']:>5} {p['log_n']:>3} {p['q']:>2} {p['rotation_keys']:>4} {r['ops']:>5} {r['mix']:>8} "
                  f"{float(p['live_peak_MB']):8.1f} {r['pred']:8.1f} {r['bound']:8.1f} "
                  f"{r['measured']:8.1f} ({r['lo']:6.1f}-{r['hi']:6.1f}) {r['pred'] / r['measured'] - 1:+7.1%} "
                  f"{r['bound'] / r['measured'] - 1:+9.1%}")
    if not rows:
        return
    print(f"  simulation error: {quantiles([r['pred'] / r['measured'] - 1 for r in rows])}")
    print(f"  bound error:      {quantiles([r['bound'] / r['measured'] - 1 for r in rows])}")
    for mix in sorted({r["mix"] for r in rows}):
        group = [r for r in rows if r["mix"] == mix]
        print(f"  {mix:>8} ({len(group)}): simulation {quantiles([r['pred'] / r['measured'] - 1 for r in group])}")
    spread = [(r["hi"] - r["lo"]) / r["measured"] for r in rows]
    print(f"  run-to-run spread (max-min)/median: median {statistics.median(spread):.1%}, max {max(spread):.1%}")
    print(f"  Kendall tau, prediction vs measured: {kendall_tau([r['pred'] for r in rows], [r['measured'] for r in rows]):.3f}"
          f" (bound {kendall_tau([r['bound'] for r in rows], [r['measured'] for r in rows]):.3f}, "
          f"live peak {kendall_tau([float(r['p']['live_peak_MB']) for r in rows], [r['measured'] for r in rows]):.3f})")
    rewrite_ranking(rows)


def rewrite_ranking(rows):
    """Order of rewrites of the same source (names <source>_s<step>, scripts/random_walk_states.py).

    Only pairs whose measured ranges (min-max over the runs) do not overlap are counted: the
    order of the others is within the run-to-run variation, so no estimator can get it right."""
    groups = defaultdict(list)
    for r in rows:
        source, sep, step = r["p"]["name"].rpartition("_s")
        if sep and step.isdigit():
            groups[source].append(r)
    pairs = Counter()
    for group in groups.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                lo, hi = sorted((a, b), key=lambda r: r["measured"])
                if lo["hi"] >= hi["lo"]:
                    pairs["within noise"] += 1
                    continue
                for key in ("pred", "bound"):
                    pairs[key, "right" if lo[key] < hi[key] else "wrong"] += 1
    if not groups:
        return
    separated = pairs["pred", "right"] + pairs["pred", "wrong"]
    print(f"  rewrites of one source: {len(groups)} sources, {separated + pairs['within noise']} pairs, "
          f"{separated} separated by more than the run-to-run variation; ordered right by the prediction "
          f"{pairs['pred', 'right']}, by the bound {pairs['bound', 'right']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--quiet", action="store_true", help="only the summary lines")
    args = parser.parse_args()
    for d in args.dirs:
        summarize(Path(d), args.quiet)


if __name__ == "__main__":
    main()
