"""Compare agents and simple methods on the same programs and memory limits, over several seeds, with the metrics and the rule of the
constrained agents (fhe_rl/compare_budget_methods.py of unified-ram-film, RL/MEMORY_BUDGETS.md 8.8).

    python scripts/compare_agents.py --method "plan=logs/small_agent.1,logs/small_agent.2" \\
        --method "rewrites=logs/small_agent.3,logs/small_agent.4" --method "rewrites+rule=logs/small_agent.3,logs/small_agent.4::network, trained, then rule"

A method is LABEL=one folder (or result file) per seed, then ::NAME of the method in these files (default: "network, trained").
All the times are predicted, relative to the same starting plan. A case is a program with a limit.

    within      episodes whose program fits the limit; [lowest, highest seed]
    too big     the same, only where the first program does not fit with all its data kept: there the memory is a problem
    over        by how much the others exceed the limit, as a share of it
    time        geometric mean of the time ratio over the cases where every run of every method always fits: all on the same cases
    mean        the plain mean over the cases where this method always fits: the number of the earlier documents
    keys, moved mean number of rotation keys, and MB transferred
    HV          one number for all the limits of a program: the area covered by the curve (time reached, limit), as the hypervolume of
                the multi-objective agent (time from the best seen to the start, limit from 0 to the largest, reference 1.1, divided by
                1.21; nothing that fits: no point). Higher is better
    compiled, seconds   the cost of one episode

Which one is better: first the limits, then the time. The difference of 'within' decides if its 95% interval excludes 0, else the ratio
of the times if its interval excludes 1, else the runs do not separate them. Intervals: programs, and seeds of each method, drawn again
with replacement."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(2**31 - 1)


def result_file(where: str) -> Path:
    path = Path(where)
    files = [path] if path.is_file() else [f for f in sorted(path.glob("*.csv")) if not f.name.endswith("_episodes.csv")]
    if len(files) != 1:
        sys.exit(f"{where}: {len(files)} result files, one expected")
    return files[0]


def program_names(file: Path) -> list:
    listed = file.with_name("programs.txt")
    return listed.read_text().split() if listed.exists() else []


def rows(file: Path, name: str, names: list) -> list:
    with open(file, newline="") as f:
        every = list(csv.DictReader(f))
    found = [r for r in every if r["method"] == name]
    if not found:
        sys.exit(f"{file}: no method {name!r}, only {sorted({r['method'] for r in every})}")
    known = {}                              # what a derived method ("..., then rule") does not repeat
    for r in every:
        r["program"] = names[int(r["program"])] if names else r["program"]
        if r.get("start_ms"):
            known[r["program"], r["budget_share"]] = r
    for r in found:
        r["case"] = known.get((r["program"], r["budget_share"]))
    return found


def number(x):
    return float(x) if x not in (None, "") else np.nan


def load(methods: dict) -> tuple:
    """(cases, {label: {measure: array (seed, case)}}, {case: its facts}): means over the episodes. Only the cases that every run has."""
    files = {m: [result_file(f) for f in fs] for m, (fs, _) in methods.items()}
    listed = {f: program_names(f) for fs in files.values() for f in fs}
    named = all(listed.values())
    if not named and any(listed.values()):
        print("note: some results do not have the names of their programs (programs.txt): compared by position, so all must use the same programs")
    runs = {m: [rows(f, methods[m][1], listed[f] if named else []) for f in fs] for m, fs in files.items()}
    key = lambda r: (r["program"], float(r["budget_share"]))
    cases = sorted(set.intersection(*({key(r) for r in run} for m in runs.values() for run in m)))
    if not cases:
        sys.exit("no case in common")
    facts, data = {}, {}
    for m, seeds in runs.items():
        get = {k: np.full((len(seeds), len(cases)), np.nan) for k in ("within", "time", "over", "keys", "moved", "compiled", "seconds")}
        for s, run in enumerate(seeds):
            by = {}
            for r in run:
                by.setdefault(key(r), []).append(r)
            for c, case in enumerate(cases):
                q = by[case]
                times, over = np.array([number(r["time_over_start"]) for r in q]), np.array([number(r.get("over")) for r in q])
                get["within"][s, c] = np.isfinite(times).mean()
                get["time"][s, c] = times.mean()            # nan: one of the episodes delivers nothing
                get["over"][s, c] = over[over > 0].mean() if (over > 0).any() else np.nan
                for k, column in (("keys", "keys"), ("moved", "moved_mb"), ("compiled", "compilations"), ("seconds", "seconds")):
                    get[k][s, c] = np.mean([number(r.get(column)) for r in q])
                if q[0]["case"]:
                    facts[case] = {k: number(q[0]["case"][k]) for k in ("limit_mb", "start_ms", "start_fits")}
        data[m] = get
        data[m]["curves"] = runs_curves(seeds, cases, key)
    return cases, data, facts


def runs_curves(seeds, cases, key) -> list:
    """Per seed: {(program, episode): {share: time ratio, or nan}}."""
    out, wanted = [], set(cases)
    for run in seeds:
        c = {}
        for r in run:
            if key(r) in wanted:
                c.setdefault((r["program"], r["episode"]), {})[float(r["budget_share"])] = number(r["time_over_start"])
        out.append(c)
    return out


def hypervolume(points) -> float:
    """Of points (time, memory) already scaled, both to minimize; reference 1.1 in each, divided by 1.21."""
    area, lowest = 0.0, 1.1
    for t, m in sorted(points):
        if t < 1.1 and m < lowest:
            area += (1.1 - t) * (lowest - m)
            lowest = m
    return area / 1.21


def volumes(data: dict, facts: dict) -> dict:
    """{label: mean over programs, seeds and episodes}, or nan without the starting times (results of before this script)."""
    if not facts:
        return {m: np.nan for m in data}
    ms = lambda p, s, t: t * facts[p, s]["start_ms"]
    best, worst, widest = {}, {}, {}
    for (p, s), f in facts.items():
        worst[p], widest[p] = max(worst.get(p, 0), f["start_ms"]), max(widest.get(p, 0), f["limit_mb"])
    for d in data.values():
        for curves in d["curves"]:
            for (p, _), curve in curves.items():
                best[p] = min([best.get(p, np.inf), *(ms(p, s, t) for s, t in curve.items() if np.isfinite(t))])
    scaled = lambda p, s, t: ((ms(p, s, t) - best[p]) / max(worst[p] - best[p], 1e-9), facts[p, s]["limit_mb"] / widest[p])
    return {m: float(np.mean([hypervolume([scaled(p, s, t) for s, t in curve.items() if np.isfinite(t)])
                              for curves in d["curves"] for (p, _), curve in curves.items()])) for m, d in data.items()}


def gmean(x) -> float:
    x = np.asarray(x)
    return float(np.exp(np.log(x).mean())) if x.size else np.nan


def compare(x, y, program, common, draws, rng):
    """(within y - x, time y / x), each with its 95% interval."""
    n = program.max() + 1
    of = [np.flatnonzero(program == p) for p in range(n)]

    def stats(sx, sy, c):
        ok = c[common[c]]
        return (y["within"][sy][:, c].mean() - x["within"][sx][:, c].mean(),
                np.exp(np.log(y["time"][sy][:, ok]).mean() - np.log(x["time"][sx][:, ok]).mean()) if ok.size else np.nan)
    kx, ky, every = len(x["within"]), len(y["within"]), np.arange(len(program))
    point = stats(np.arange(kx), np.arange(ky), every)
    boot = np.array([stats(rng.integers(0, kx, kx), rng.integers(0, ky, ky), np.concatenate([of[p] for p in rng.integers(0, n, n)])) for _ in range(draws)])
    return [(point[i], *(np.nanpercentile(boot[:, i], [2.5, 97.5]) if np.isfinite(boot[:, i]).any() else (np.nan, np.nan))) for i in (0, 1)]


def report(methods: dict, draws: int = 2000, out=None):
    cases, data, facts = load(methods)
    names = sorted({p for p, _ in cases})
    program = np.array([names.index(p) for p, _ in cases])
    common = np.all([np.isfinite(d["time"]).all(0) for d in data.values()], axis=0)
    big = np.array([facts.get(c, {}).get("start_fits", np.nan) == 0 for c in cases])
    hv, lines = volumes(data, facts), []
    print(f"{len(names)} programs, {len(cases)} cases; too big with all their data kept: {big.sum() if facts else 'not recorded'}; every run always fits in {common.sum()} cases. Predicted times.\n")
    print(f"{'method':22s} {'seeds':>5s} {'within [seeds]':>24s} {'too big':>8s} {'over':>6s} {'time':>6s} {'mean':>6s} {'keys':>6s} {'moved':>7s} {'HV':>6s} {'compiled':>8s} {'seconds':>7s}")
    mean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    show = lambda v, f: "-" if not np.isfinite(v) else format(v, f)
    for m, d in data.items():
        w = d["within"].mean(1)
        fits = np.isfinite(d["time"]).all(0)
        row = dict(method=m, seeds=len(w), within=w.mean(), within_low=w.min(), within_high=w.max(), too_big_met=d["within"][:, big].mean() if big.any() else np.nan,
                   over=mean(d["over"]), time=gmean(d["time"][:, common]), mean=mean(d["time"][:, fits]) if fits.any() else np.nan, keys=mean(d["keys"]), moved_mb=mean(d["moved"]),
                   hv=hv[m], compiled=mean(d["compiled"]), seconds=mean(d["seconds"]))
        lines.append(row)
        print(f"{m:22s} {len(w):5d} {row['within']:8.1%} [{row['within_low']:6.1%},{row['within_high']:6.1%}] {show(row['too_big_met'], '.0%'):>8s} {show(row['over'], '.0%'):>6s} {show(row['time'], '.3f'):>6s} "
              f"{show(row['mean'], '.3f'):>6s} {show(row['keys'], '.1f'):>6s} {show(row['moved_mb'], '.1f'):>7s} {show(row['hv'], '.3f'):>6s} {show(row['compiled'], '.1f'):>8s} {show(row['seconds'], '.1f'):>7s}")
    if min(len(d["within"]) for d in data.values()) < 2:
        print("\nOne seed for at least one method: the intervals do not contain what another training would change.")
    rng, verdicts = np.random.default_rng(0), {}
    labels = list(data)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            (d, dl, dh), (t, tl, th) = compare(data[a], data[b], program, common, draws, rng)
            better = (b if d > 0 else a) if dl > 0 or dh < 0 else (b if t < 1 else a) if th < 1 or tl > 1 else None
            why = "it fits more often" if dl > 0 or dh < 0 else "it fits as often, and is faster"
            verdicts[a, b] = better
            print(f"\n{b} against {a}: fits {100 * d:+.1f} points [{100 * dl:+.1f}, {100 * dh:+.1f}]; time x{t:.3f} [{tl:.3f}, {th:.3f}] on the {common.sum()} common cases\n"
                  f"  -> {f'{better} is better: {why}' if better else 'these runs do not separate them'}")
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0]))
            w.writeheader()
            w.writerows(lines)
    return lines, verdicts


def parse(specs) -> dict:
    found = {}
    for spec in specs:
        label, _, rest = spec.partition("=")
        files, _, name = rest.partition("::")
        found[label] = [f for f in files.split(",") if f], name or "network, trained"
        if not found[label][0]:
            sys.exit(f"--method {spec}: no result")
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", action="append", required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--out", help="csv of the first table")
    a = p.parse_args()
    report(parse(a.method), a.draws, a.out)
