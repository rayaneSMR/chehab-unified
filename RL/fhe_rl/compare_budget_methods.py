"""Compare memory-budget methods trained over several seeds, on the same programs and budgets.

    cd RL && python -m fhe_rl.compare_budget_methods --method A=<job>,<job>,<job> --method D=<job>,<job>,<job> \\
        --payoff fhe_rl/datasets/payoff_depth/bench.csv --out eval/compare_A_D

Which model of each run (--step):
  auto    the final models if every run has one, else as 'common' (default)
  final   RL/model_<job>_*.zip, written when a training ends
  common  the last training step that every run has reached: each run's newest readable checkpoint at or
          before it (RL/checkpoints/model_<job>_*/rl_model_<step>_steps.zip), so no method has trained longer
  <n>     the same, at step n

Each model is evaluated by its own process (eval_budget_grid.py, --workers at a time) into
<out>/<label>_<job>.csv, then the seeds are put together. A file that is complete is not computed again.

Budgets: --points values from --range, evenly spaced in log r, as training samples them; or --budgets, amounts
of memory such as 48MB,64MB,2GB, the same for every program.

What is reported, per budget r and over all of them:
  within     share of the reachable programs (r >= M_min / M0, payoff table) whose final program meets the
             budget, averaged over the seeds; [lowest, highest seed]
  too big    the same share among the reachable programs whose starting program does not fit the budget:
             those the policy has to shrink, where a policy that does nothing scores 0
  violation  mean (M - B) / B over the programs that exceed their budget
  time       C_exec of the final program over C_exec of the starting program: the geometric mean over the
             cases where every seed of every method meets the budget, so all are compared on the same ones.
             A program whose C_exec is 0 (only additions) has no such ratio and counts for the budget only

The rule for the better method is the order of the problem itself: first the budget, then the speed. The
difference of 'within' decides if its 95% interval excludes 0; otherwise the ratio of 'time' does if its
interval excludes 1; otherwise the runs do not separate the methods. The intervals are bootstraps that
draw programs and, separately for each method, seeds with replacement (Efron and Tibshirani 1993; over
seeds as in Agarwal et al. 2021).
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from .payoff import budget_amount
except ImportError:  # loaded as a plain module by scripts/e2e_budget_methods.py
    from payoff import budget_amount

RL_DIR = Path(__file__).resolve().parent.parent
STEP_RE = re.compile(r"rl_model_(\d+)_steps\.zip$")

# A result holds whole programs; the largest are longer than the 131,072 characters a CSV field may have by default.
csv.field_size_limit(sys.maxsize)


def checkpoints(job: str) -> list[tuple[int, Path]]:
    found = []
    for d in RL_DIR.glob(f"checkpoints/model_{job}_*"):
        for f in d.glob("rl_model_*_steps.zip"):
            m = STEP_RE.search(f.name)
            if m:
                found.append((int(m.group(1)), f))
    return sorted(found)


def final_model(job: str) -> Path | None:
    found = sorted(RL_DIR.glob(f"model_{job}_*.zip"))
    if len(found) > 1:
        sys.exit(f"job {job}: several final models: {', '.join(f.name for f in found)}")
    return found[0] if found else None


def choose_models(jobs: list[str], step: str) -> dict[str, tuple[str, Path]]:
    """{job: (what, path)} by the rule of --step."""
    finals = {j: final_model(j) for j in jobs}
    if step == "auto":
        step = "final" if all(finals.values()) else "common"
    if step == "final":
        missing = [j for j in jobs if finals[j] is None]
        if missing:
            sys.exit(f"no final model for job(s) {', '.join(missing)}: a training writes it when it ends (try --step common)")
        return {j: ("final", finals[j]) for j in jobs}
    # A checkpoint being written has no zip directory yet: it is not readable, and skipped.
    saved = {j: checkpoints(j) for j in jobs}
    limit = float("inf") if step == "common" else int(step)
    usable = {}
    for j in jobs:
        usable[j] = next(((s, f) for s, f in reversed(saved[j]) if s <= limit and zipfile.is_zipfile(f)), None)
        if usable[j] is None:
            sys.exit(f"job {j}: no readable checkpoint" + ("" if step == "common" else f" at or before step {step}")
                     + f" in {RL_DIR}/checkpoints/model_{j}_*")
    if step == "common":
        limit = min(s for s, _ in usable.values())
        for j in jobs:
            usable[j] = next(((s, f) for s, f in reversed(saved[j]) if s <= limit and zipfile.is_zipfile(f)), None)
            if usable[j] is None:
                sys.exit(f"job {j}: no readable checkpoint at or before the common step {limit:,}")
    return {j: (f"step {s:,}", f) for j, (s, f) in usable.items()}


def evaluate(label: str, path: Path, out: Path, ratios: str, args) -> str | None:
    """Run eval_budget_grid.py on one model; None, or what went wrong."""
    # The parameters are part of the name's stamp: a result of another model or grid is computed again.
    stamp = out.with_suffix(".done")
    key = f"{path} {ratios} {args.dataset} {args.payoff} {args.preference} {args.env_key} best\n"
    if out.exists() and stamp.exists() and stamp.read_text() == key:
        print(f"{label}: already in {out}", flush=True)
        return None
    stamp.unlink(missing_ok=True)
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        code = subprocess.run([sys.executable, "-u", "-m", "fhe_rl.eval_budget_grid", "--models", f"{label}={path}",
                               "--dataset", args.dataset, "--payoff", args.payoff, "--ratios", ratios,
                               "--preference", args.preference, "--out", str(out)], cwd=RL_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        return f"{label}: exit code {code}, see {log}"
    stamp.write_text(key)
    print(f"{label}: done", flush=True)
    return None


def load(paths: dict[str, list[Path]]):
    """Arrays over (seed, program, budget) per method, for the programs every run evaluated."""
    raw = {m: [{(r["program"], r["ratio"]): r for r in csv.DictReader(open(p, newline=""))} for p in ps]
           for m, ps in paths.items()}
    runs = [t for ts in raw.values() for t in ts]
    ratios = sorted({k[1] for k in runs[0] if k[1] != "none"}, key=lambda r: budget_amount(r)[0])
    everywhere = set.intersection(*({p for p, _ in t} for t in runs))
    programs = sorted(p for p in everywhere if all((p, r) in t for t in runs for r in ratios + ["none"]))
    dropped = len(set.union(*({p for p, _ in t} for t in runs))) - len(programs)
    if dropped:
        print(f"{dropped} program(s) left out: not evaluated by every run")

    def grid(tables, cols, value):
        return np.array([[[value(t[(p, c)]) for c in cols] for p in programs] for t in tables], dtype=float)

    first = runs[0]
    reachable = np.array([[first[(p, r)]["reachable"] == "True" for r in ratios] for p in programs])
    unknown = sum(first[(p, ratios[0])]["reachable"] == "" for p in programs)
    if unknown:
        print(f"{unknown} program(s) are not in the payoff table: not counted as reachable")
    zero = sum(float(first[(p, "none")]["c0"]) == 0 for p in programs)
    if zero:
        print(f"{zero} program(s) start at C_exec 0: no speed ratio, counted for the budget only")

    def time(x):
        return float(x["c"]) / float(x["c0"]) if float(x["c0"]) > 0 else float("nan")

    data = {m: {"within": grid(ts, ratios, lambda x: x["within"] == "True"),
                "violation": grid(ts, ratios, lambda x: max(0.0, float(x["m"]) / float(x["budget"]) - 1)),
                "time": grid(ts, ratios, time),
                "free": grid(ts, ["none"], time)}
            for m, ts in raw.items()}
    # The starting program fits or not: the same for every run, up to the noise of a measurement.
    too_big = np.array([[float(first[(p, r)]["m0"]) > float(first[(p, r)]["budget"]) for r in ratios] for p in programs])
    return programs, ratios, reachable, too_big, data


def gmean(x) -> float:
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def compare(x: dict, y: dict, reachable, both, draws: int, rng):
    """(within of y - within of x, time of y / time of x), each with its 95% bootstrap interval."""
    n = reachable.shape[0]

    def stats(sx, sy, p):
        reach = reachable[p]
        diff = ratio = np.nan
        if reach.any():
            diff = y["within"][sy][:, p][:, reach].mean() - x["within"][sx][:, p][:, reach].mean()
        ok = both[p]
        if ok.any():
            ratio = np.exp(np.log(y["time"][sy][:, p][:, ok]).mean() - np.log(x["time"][sx][:, p][:, ok]).mean())
        return diff, ratio

    kx, ky = len(x["within"]), len(y["within"])
    point = stats(np.arange(kx), np.arange(ky), np.arange(n))
    boot = np.array([stats(rng.integers(0, kx, kx), rng.integers(0, ky, ky), rng.integers(0, n, n))
                     for _ in range(draws)])
    return [(point[i], *(np.nanpercentile(boot[:, i], [2.5, 97.5]) if np.isfinite(boot[:, i]).any()
                         else (np.nan, np.nan))) for i in (0, 1)]


def report(paths: dict[str, list[Path]], out: Path, draws: int) -> None:
    programs, ratios, reachable, too_big, data = load(paths)
    # Cases where every run meets the budget; a ratio of 0 or undefined has no logarithm.
    both = np.all([d["within"].all(axis=0) & (d["time"] > 0).all(axis=0) for d in data.values()], axis=0)
    free_ok = np.all([(d["free"] > 0).all(axis=0) for d in data.values()], axis=0)
    rows = []
    print(f"\n{len(programs)} programs; reachable budgets {reachable.sum()} of {reachable.size}; "
          f"of them {(reachable & too_big).sum()} "
          f"where the starting program is too big; cases every run meets {both.sum()}")
    print(f"\n{'budget':<13} {'reachable':>9} {'method':>7} {'within [seeds]':>25} {'too big: met':>14} {'violation':>10} {'cases':>6} {'time':>7}")
    for j, r in [*enumerate(ratios), (slice(None), "all")]:
        for m, d in data.items():
            reach, ok, v = reachable[:, j], both[:, j], d["violation"][:, :, j]
            seeds = [w[:, j][reach].mean() if reach.any() else np.nan for w in d["within"]]
            shrink = reach & too_big[:, j]
            met = np.mean([w[:, j][shrink].mean() for w in d["within"]]) if shrink.any() else np.nan
            row = {"budget": r, "reachable": int(reach.sum()), "method": m, "within": np.mean(seeds),
                   "within_low": min(seeds), "within_high": max(seeds),
                   "too_big": int(shrink.sum()), "too_big_met": met,
                   "violation": v[v > 1e-9].mean() if (v > 1e-9).any() else 0.0,
                   "cases": int(ok.sum()), "time": gmean(d["time"][:, :, j][:, ok].ravel())}
            rows.append(row)
            print(f"{r:<13} {row['reachable']:>9} {m:>7} {row['within']:>9.1%} "
                  f"[{row['within_low']:>5.1%}, {row['within_high']:>5.1%}] "
                  f"{(f'{met:.0%}' if shrink.any() else '-') + f' of {shrink.sum()}':>14} {row['violation']:>10.1%} "
                  f"{row['cases']:>6} {row['time']:>7.3f}")
    for m, d in data.items():
        t = gmean(d["free"][:, free_ok].ravel())
        rows.append({"budget": "unconstrained", "method": m, "cases": int(free_ok.sum()), "time": t})
        print(f"{'unconstrained':<13} {'':>9} {m:>7} {'':>25} {'':>14} {'':>10} {int(free_ok.sum()):>6} {t:>7.3f}")
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if min(len(ps) for ps in paths.values()) == 1:
        print("\nOne training for at least one method: the intervals below cover the choice of programs, not the "
              "difference another seed would make.")
    methods = list(data)
    rng = np.random.default_rng(0)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            (d, dl, dh), (t, tl, th) = compare(data[a], data[b], reachable, both, draws, rng)
            print(f"\n{b} against {a}, all budgets:")
            print(f"  budgets met: {100 * d:+.1f} points, 95% interval [{100 * dl:+.1f}, {100 * dh:+.1f}]")
            print(f"  time where every run meets the budget: x{t:.3f}, 95% interval [{tl:.3f}, {th:.3f}] (below 1: {b} faster)")
            if dl > 0 or dh < 0:
                print(f"  -> {b if d > 0 else a} is better: it meets more budgets")
            elif th < 1 or tl > 1:
                print(f"  -> {b if t < 1 else a} is better: as many budgets met, faster programs")
            else:
                print("  -> these runs do not separate the two methods")
    print(f"\ntables: {out}/summary.csv; one file per model beside it")


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", action="append", required=True, help="label=job,job,... (one job per seed); repeat")
    p.add_argument("--step", default="auto", help="auto, final, common or a training step")
    p.add_argument("--range", default="0.357,1.116", help="lowest and highest budget r")
    p.add_argument("--points", type=int, default=8)
    p.add_argument("--budgets", help="amounts of memory instead of --range, e.g. 48MB,64MB,2GB")
    p.add_argument("--dataset", default="./fhe_rl/datasets/benchmarks.txt")
    p.add_argument("--payoff", default="./fhe_rl/datasets/payoff_depth/bench.csv")
    p.add_argument("--preference", default="1,0", help="w = [speed, keys] the policies run at")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--draws", type=int, default=10000, help="bootstrap draws")
    p.add_argument("--out", required=True, help="directory of the results")
    args = p.parse_args()

    if args.step not in ("auto", "final", "common") and not args.step.isdigit():
        p.error("--step is auto, final, common or a number of steps")
    methods = {}
    for spec in args.method:
        label, _, jobs = spec.partition("=")
        methods[label] = [j for j in re.split(r"[,\s:]+", jobs) if j]
        if not methods[label]:
            p.error(f"--method {spec}: no job")
    jobs = [j for js in methods.values() for j in js]
    if len(set(jobs)) != len(jobs):
        p.error("a job is given twice")
    if not (RL_DIR / args.payoff).exists():
        sys.exit(f"no payoff table {args.payoff} (scripts/payoff_table.sbatch makes it)")
    lo, hi = (float(x) for x in args.range.split(","))
    ratios = ",".join(f"{r:.3f}" for r in np.geomspace(lo, hi, args.points))
    if args.budgets:
        budgets = [b for b in re.split(r"[,\s:]+", args.budgets) if b]
        if not all(budget_amount(b)[1] for b in budgets):
            p.error("--budgets: amounts of memory with their unit, e.g. 48MB,64MB,2GB")
        ratios = ",".join(budgets)
    args.env_key = " ".join(f"{k}={os.environ.get(k, '')}" for k in
                            ("FHE_RL_EXTRA_RULES", "FHE_RL_EXEC_COST", "FHE_RL_NO_REVISIT"))

    models = choose_models(jobs, args.step)
    print(f"budgets: {ratios} and unconstrained | {args.env_key}")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths, tasks = {}, []
    for label, js in methods.items():
        for j in js:
            what, path = models[j]
            print(f"  {label} job {j}: {what}, {path.relative_to(RL_DIR)}")
            csv_path = out / f"{label}_{j}.csv"
            paths.setdefault(label, []).append(csv_path)
            tasks.append((f"{label}_{j}", path, csv_path, ratios, args))
    sys.stdout.flush()
    with ThreadPoolExecutor(args.workers) as pool:
        errors = [e for e in pool.map(lambda t: evaluate(*t), tasks) if e]
    if errors:
        sys.exit("\n".join(errors))
    report(paths, out, args.draws)


if __name__ == "__main__":
    main()
