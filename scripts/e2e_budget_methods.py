"""End-to-end results of a comparison of budget methods: every final program, compiled, built and run encrypted.

Used by scripts/e2e_budget_methods.sbatch, around scripts/measure_expression_memory.py:

  collect <dir>   from the results of fhe_rl/compare_budget_methods.py in <dir> (one <label>_<job>.csv per
                  model), write <dir>/programs.txt: each distinct program once, the starting programs (the
                  benchmarks as written) and the final programs of every model at every budget, the shortest
                  first, so that a job stopped by its time limit has only the largest left to measure
  report <dir>    from <dir>/measured/measurements.csv: the tables, and <dir>/e2e.csv with one line per
                  model, benchmark and budget

Every reduction is measured against the starting program, compiled by the same compiler and run on the same
node: 1 - (geometric mean over the benchmarks of final / start), so 50% means half. The rotation keys are
given as their mean number, start -> final: a benchmark as written has no rotation, so no key, and a
reduction from 0 does not exist. A budget is met when the
largest peak RAM of the runs is within it; a budget given as r is r times the starting
peak the estimator predicts, the number the policy was given. The times are medians of the runs.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "RL" / "fhe_rl"))
import compare_budget_methods  # noqa: E402
from payoff import budget_amount  # noqa: E402


def models(out: Path) -> dict[str, list[Path]]:
    """{label: its files}: the models of the comparison, those with a .done stamp."""
    found = defaultdict(list)
    for stamp in sorted(out.glob("*_*.done")):
        found[stamp.stem.rsplit("_", 1)[0]].append(stamp.with_suffix(".csv"))
    if not found:
        sys.exit(f"no result of compare_budget_methods.py in {out}")
    return found


def rows_of(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect(out: Path) -> None:
    programs = {}
    for paths in models(out).values():
        for path in paths:
            for r in rows_of(path):
                programs.setdefault(r["start"], None)
                if r["final"]:
                    programs.setdefault(r["final"], None)
    (out / "programs.txt").write_text("".join(f"{e}:p{k}\n" for k, e in enumerate(sorted(programs, key=len))))
    print(f"{len(programs)} distinct programs in {out}/programs.txt")


def measured(out: Path) -> dict[str, dict]:
    """{expression: measurements}, for the programs whose every run ended well."""
    expression = {}
    for line in (out / "programs.txt").read_text().splitlines():
        e, name = line.rsplit(":", 1)
        expression[name] = e
    runs = defaultdict(list)
    for r in rows_of(out / "measured" / "measurements.csv"):
        runs[r["name"]].append(r)
    res = {}
    for name, rs in runs.items():
        if any(r["exit"] != "0" or "NA" in (r["peak_ram_MB"], r["exec_ms"], r["rotation_keys"]) for r in rs):
            continue
        res[expression[name]] = {
            "ram": max(float(r["peak_ram_MB"]) for r in rs),
            "exec": statistics.median(float(r["exec_ms"]) for r in rs),
            "keygen": statistics.median(float(r["keygen_ms"]) for r in rs),
            "keys": int(rs[0]["rotation_keys"])}
    failed = [n for n, e in expression.items() if e not in res]
    print(f"{len(res)} of {len(expression)} programs measured" +
          (f"; not measured: {' '.join(failed)} (see {out}/measured/<line>/)" if failed else ""))
    return res


def report(out: Path, draws: int) -> None:
    res = measured(out)
    table, paths = [], {}
    (out / "e2e").mkdir(exist_ok=True)
    for label, files in models(out).items():
        for path in files:
            lines = []
            for r in rows_of(path):
                s, f = res.get(r["start"]), res.get(r["final"])
                if s is None or f is None:
                    continue
                name = r["program"]
                free = r["ratio"] == "none"
                within = "" if free else f["ram"] <= float(r["budget"])
                # The same columns as the comparison on the estimates, with the measurements in them.
                lines.append({"program": name, "ratio": r["ratio"], "budget": r["budget"], "m0": s["ram"], "m": f["ram"],
                              "c0": s["exec"], "c": f["exec"], "reachable": r["reachable"], "within": within})
                table.append({"method": label, "job": path.stem.rsplit("_", 1)[1], "benchmark": name,
                              "budget": r["ratio"], "budget_MB": "" if free else round(float(r["budget"]), 1),
                              "reachable": r["reachable"], "within": within,
                              **{f"{k}_{w}": round(v[c], 3) for k, c in (("exec_ms", "exec"), ("peak_ram_MB", "ram"),
                                                                         ("rotation_keys", "keys"), ("keygen_ms", "keygen"))
                                 for w, v in (("start", s), ("final", f))},
                              "c_exec_start": r["c0"], "c_exec_final": r["c"],
                              "peak_ram_estimated_MB": round(float(r["m"]), 1)})
            if not lines:
                sys.exit(f"{path.stem}: none of its programs was measured")
            p = out / "e2e" / path.name
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(lines[0]))
                w.writeheader()
                w.writerows(lines)
            paths.setdefault(label, []).append(p)
    with open(out / "e2e.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # Only the benchmarks measured for every model at every budget, so that every line compares the same ones.
    cases = defaultdict(set)
    for r in table:
        cases[r["benchmark"]].add((r["method"], r["job"], r["budget"]))
    full = max(len(c) for c in cases.values())
    kept = {b for b, c in cases.items() if len(c) == full}
    print(f"\nReductions against the starting program, {len(kept)} benchmarks, whether or not the budget is met")
    print(f"{'budget':<13} {'method':>7} {'exec time':>10} {'peak RAM':>10} {'C_exec':>8}   {'rotation keys':>17}")

    def reduction(rs, key):
        pairs = [(float(r[f"{key}_start"]), float(r[f"{key}_final"])) for r in rs]
        logs = [np.log(b / a) for a, b in pairs if a > 0 and b > 0]
        return 1 - float(np.exp(np.mean(logs))) if logs else float("nan")

    groups = defaultdict(list)
    for r in table:
        if r["benchmark"] in kept:
            groups[(r["budget"], r["method"])].append(r)
    order = sorted({k[0] for k in groups}, key=lambda r: (r == "none", 0 if r == "none" else budget_amount(r)[0]))
    for ratio in order:
        for label in paths:
            rs = groups[(ratio, label)]
            k0, k1 = (np.mean([r[f"rotation_keys_{w}"] for r in rs]) for w in ("start", "final"))
            print(f"{'unconstrained' if ratio == 'none' else ratio:<13} {label:>7} {reduction(rs, 'exec_ms'):>10.1%} "
                  f"{reduction(rs, 'peak_ram_MB'):>10.1%} "
                  f"{reduction(rs, 'c_exec'):>8.1%}   {k0:>7.1f} -> {k1:<6.1f}")

    print("\nBudgets met by the measured peak RAM; time: measured execution time, final / start")
    compare_budget_methods.report(paths, out / "e2e", draws)
    print(f"every benchmark: {out}/e2e.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["collect", "report"])
    p.add_argument("dir", type=Path)
    p.add_argument("--draws", type=int, default=10000, help="bootstrap draws")
    args = p.parse_args()
    if args.action == "collect":
        collect(args.dir)
    else:
        report(args.dir, args.draws)


if __name__ == "__main__":
    main()
