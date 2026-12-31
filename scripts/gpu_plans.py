"""Programs with a memory plan, for a real GPU (HEonGPU). No training.

    python scripts/gpu_plans.py make CASES.json DIR       writes DIR/src/NNN.cu and DIR/programs.csv, with the predictions
    python scripts/gpu_plans.py report DIR RESULTS.csv    predicted against measured (scripts/run_gpu_plans.sbatch writes RESULTS.csv)

CASES.json: a list of {group, name, expression, limit_mb, plans}, plans: {name: {order, out}} as env_agent.py saves them, or "inside" /
"outside" for all the data kept on the GPU / moved out as soon as possible, or null for a method that delivers nothing within the limit.
Programs of the same group compute the same result. The same program with the same plan is written once, whatever its names.
With a plan named "starting plan" in each group (scripts/test_checkpoints.py --gpu), the report compares the methods."""
import csv
import itertools
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
START = "starting plan"
WRONG = 0.001     # largest error of a right result, relative for the values above 1; those measured on a GPU are about 1e-6
COLUMNS = ("file", "group", "name", "plan", "limit_mb", "rotation_keys", "predicted_ms", "compute_ms", "moved_mb", "predicted_peak_mb")


def make(cases: list, folder: Path, quiet: bool = False):
    import pytrs.config
    from fhe_rl.config import set_framework
    pytrs.config.framework = "unified"
    set_framework("unified")
    from fhe_rl.agent_gpu_code import compile_for_gpu, gpu_code, plan_of
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    (folder / "src").mkdir(parents=True, exist_ok=True)
    rows, written, compiled, failed, began = [], {}, {}, 0, time.time()
    for case in cases:
        for label, saved in case["plans"].items():
            if saved is None:                                           # nothing within the limit
                rows.append(("", case["group"], case["name"], label, round(case["limit_mb"], 3), *[""] * 5))
                continue
            try:
                if case["expression"] not in compiled:
                    with tempfile.TemporaryDirectory() as work:
                        source, export = compile_for_gpu(case["expression"], Path(work))
                        path = re.search(r'const char\* path = "([^"]*)";', source)     # the values of the constants, for the networks
                        values = Path(path[1]).read_bytes() if path else b""
                        compiled[case["expression"]] = source.replace(path[0], 'const char* path = "@FOLDER@/@NAME@.bin";') if path else source, export, values
                source, export, values = compiled[case["expression"]]
                plan = plan_of(export, None if isinstance(saved, str) else saved["order"], None if isinstance(saved, str) else saved["out"])
                if saved == "outside":
                    plan = Plan(plan.program, plan.order, {}, True, plan.layout)
                code = gpu_code(source, export, plan)
            except Exception as e:                                      # the others still count
                failed += 1
                print(f"note: {case['group']}, {label}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            name = written.setdefault((code, values), f"{len(written):03d}")
            if not (folder / "src" / f"{name}.cu").exists() or name == f"{len(written) - 1:03d}":
                if values:
                    (folder / "src" / f"{name}.bin").write_bytes(values)
                (folder / "src" / f"{name}.cu").write_bytes(code.replace("@NAME@", name).encode("utf-8"))
            rows.append((f"{name}.cu", case["group"], case["name"], label, round(case["limit_mb"], 3), len(plan.program.rotation_steps), round(plan.time_ms, 5),
                         round(plan.program.compute_ms, 5), round(plan.moved / MB, 3), round(plan.peak / MB, 3)))
            if not quiet:
                print(*rows[-1], flush=True)
    with open(folder / "programs.csv", "w", newline="") as f:
        csv.writer(f).writerows([COLUMNS, *rows])
    print(f"{len(rows)} programs of the methods, {len(written)} different ones in {folder / 'src'}, {failed} not made, {time.time() - began:.0f} s", flush=True)


def number(x) -> float:
    return float(x) if x not in ("", None, "null") else float("nan")


def worst_error(runs: list):
    """The largest error of the runs against the result without encryption; None if a program has no result to compare with."""
    errors = [number(r["max_error"]) for r in runs]
    return None if any(math.isnan(e) for e in errors) else max(errors)


def gmean(x) -> float:
    return math.exp(statistics.fmean(map(math.log, x))) if x else float("nan")


def interval(ratios: dict, draws: int = 4000) -> tuple:
    """Geometric mean of {(program, limit): ratio} and its 95% bootstrap interval over the programs."""
    logs, rng = {}, random.Random(0)
    for (program, _), r in ratios.items():
        logs.setdefault(program, []).append(math.log(r))
    parts, found = [(sum(v), len(v)) for v in logs.values()], []
    for _ in range(draws):
        drawn = rng.choices(parts, k=len(parts))
        found.append(math.exp(sum(a for a, _ in drawn) / sum(n for _, n in drawn)))
    found.sort()
    return gmean(list(ratios.values())), found[int(0.025 * draws)], found[int(0.975 * draws)]


def compare(rows: list, runs: dict):
    """The methods on a real GPU: rows of programs.csv, runs of their files."""
    measured, wrong, unchecked = {}, set(), set()
    for file, tries in runs.items():
        good = [r for r in tries if r["exit"] == "0"]
        error = worst_error(good) if good else None
        if error is not None and error > WRONG:
            wrong.add(file)
        elif good:
            if error is None:
                unchecked.add(file)
            measured[file] = statistics.median(number(r["median_later_ms"]) for r in good), max(number(r["peak_mb"]) for r in good)
    by = {}
    for r in rows:
        by.setdefault(r["group"], {})[r["plan"]] = r
    methods = list(dict.fromkeys(r["plan"] for r in rows))
    usable = [g for g, found in by.items() if len(found) == len(methods) and all(not r["file"] or r["file"] in measured for r in found.values())]
    print(f"{len(by)} instances (program x budget), {len(usable)} where every method was measured. Programs built and run: {len(measured)}, with a wrong result: {len(wrong)}, result NOT CHECKED: {len(unchecked)}, "
          f"without a result: {len({r['file'] for r in rows if r['file']}) - len(measured) - len(wrong)}")
    spread = sorted(max(x) / min(x) for f, tries in runs.items() if len(x := [number(r["median_later_ms"]) for r in tries if r["exit"] == "0"]) > 1)
    if spread:
        print(f"slowest / fastest of the runs of the same program: median {statistics.median(spread):.2f}, largest {spread[-1]:.2f}, above 1.2 for {sum(x > 1.2 for x in spread)} "
              f"of {len(spread)} programs (the median run counts)")
    if not usable:
        return
    start = {g: by[g][START] for g in usable}
    real = {m: {g: measured[by[g][m]["file"]][0] / measured[start[g]["file"]][0] if by[g][m]["file"] else 1.0 for g in usable} for m in methods}
    model = {m: {g: number(by[g][m]["predicted_ms"]) / number(start[g]["predicted_ms"]) if by[g][m]["file"] else 1.0 for g in usable} for m in methods}
    best = {g: min(real[m][g] for m in methods) for g in usable}
    network = lambda g: by[g][START]["name"].startswith(("fc_", "mlp_", "dense_"))
    print(f"\nTABLE 1. Normalized execution time (NET): time / time of the starting plan, geometric means, lower is better. An infeasible solution counts as 1")
    print(f"{'':42s} {'MEASURED':>9s} {'networks':>9s} {'others':>8s} | {'predicted':>9s} | {'BKS gap':>8s} | {'feasible':>8s} {'measured over the budget':>24s}")
    for m in methods:
        over = [g for g in usable if by[g][m]["file"] and measured[by[g][m]["file"]][1] > number(by[g][m]["limit_mb"]) * 1.001]
        print(f"{m:42s} {gmean(list(real[m].values())):9.3f} {gmean([real[m][g] for g in usable if network(g)]):9.3f} {gmean([real[m][g] for g in usable if not network(g)]):8.3f} | "
              f"{gmean(list(model[m].values())):9.3f} | {gmean([real[m][g] / best[g] for g in usable]) - 1:+8.1%} | {sum(bool(by[g][m]['file']) for g in usable) / len(usable):8.0%} {len(over):24d}")
    print("\nTABLE 2. New agents against the others, MEASURED, same instances. Below 1: the new agent is faster. [95% bootstrap interval over the programs]")
    for m in (m for m in methods if m.startswith("new")):
        for other in (o for o in methods if not o.startswith("new") and o != START):
            ratios = {(by[g][START]["name"], g): real[m][g] / real[other][g] for g in usable}
            mid, low, high = interval(ratios)
            won, lost = (sum(f(r) for r in ratios.values()) / len(ratios) for f in (lambda r: r < 1 / 1.02, lambda r: r > 1.02))
            print(f"{m:42s} / {other:42s} {mid:.3f} [{low:.3f}, {high:.3f}]  win {won:4.0%} tie {1 - won - lost:4.0%} loss {lost:4.0%}  {'faster' if high < 1 else 'slower' if low > 1 else 'not significant'}")
    print("\nTABLE 3. Are the predictions right?")
    one = {r["file"]: r for r in rows if r["file"] in measured}
    right = every = 0
    for found in by.values():
        files = {r["file"] for r in found.values() if r["file"] in measured}
        for a, b in itertools.combinations(sorted(files), 2):
            x, y = number(one[a]["predicted_ms"]), number(one[b]["predicted_ms"])
            if abs(x / y - 1) > 0.05:
                every += 1
                right += (x < y) == (measured[a][0] < measured[b][0])
    print(f"order of the times inside an instance: {right} of {every} pairs right ({right / max(1, every):.0%}; predicted at least 5% apart)")
    factor = sorted(measured[f][0] / number(r["predicted_ms"]) for f, r in one.items())
    peak = [abs(measured[f][1] / number(r["predicted_peak_mb"]) - 1) for f, r in one.items()]
    print(f"measured / predicted time: median {statistics.median(factor):.2f}, from {factor[0]:.2f} to {factor[-1]:.2f} | peak memory: {statistics.median(peak):.1%} of error in the median, {max(peak):.1%} at most")
    # measured = a x computation of the model + b x MB moved: least squares of the relative errors
    points = [(number(r["compute_ms"]) / measured[f][0], number(r["moved_mb"]) / measured[f][0]) for f, r in one.items()]
    cc, cm, mm, c, k = (sum(v) for v in zip(*((x * x, x * y, y * y, x, y) for x, y in points)))
    det = cc * mm - cm * cm
    if len(points) > 2 and det > 1e-12:
        a, b = (c * mm - k * cm) / det, (k * cc - c * cm) / det
        errors = [abs(a * x + b * y - 1) for x, y in points]
        speed = f"{2 ** 20 / b / 1e6:.1f} GB/s" if b > 0 else "not found"
        print(f"best correction of the formula: computation x {a:.2f}, transfers at {speed}; its error is then {statistics.median(errors):.0%} in the median")


def report(folder: Path, results: Path):
    rows = list(csv.DictReader(open(folder / "programs.csv", newline="")))
    programs, runs = {r["file"]: r for r in rows}, {}
    for r in csv.DictReader(open(results, newline="")):
        runs.setdefault(r["file"], []).append(r)
    if any(r["plan"] == START for r in rows):
        return compare(rows, runs)
    print(f"{'program':24s} {'plan':>9s} {'keys':>4s} | {'predicted ms':>12s} {'measured ms':>11s} {'ratio':>6s} {'first run':>9s} | {'limit MB':>8s} {'predicted':>9s} {'measured':>8s} | {'error':>8s}")
    measured = {}
    for file, p in programs.items():
        good = [r for r in runs.get(file, []) if r["exit"] == "0"]
        if not good:
            print(f"{p['name']:24s} {p['plan']:>9s} {p['rotation_keys']:>4s} | no result: {[r['exit'] for r in runs.get(file, [])]}")
            continue
        ms, peak = statistics.median(number(r["median_later_ms"]) for r in good), max(number(r["peak_mb"]) for r in good)
        error = worst_error(good)
        measured[file] = ms
        print(f"{p['name']:24s} {p['plan']:>9s} {p['rotation_keys']:>4s} | {number(p['predicted_ms']):12.3f} {ms:11.3f} {ms / number(p['predicted_ms']):6.2f} {statistics.median(number(r['first_ms']) for r in good):9.3f} | "
              f"{number(p['limit_mb']):8.2f} {number(p['predicted_peak_mb']):9.2f} {peak:8.2f} | {'not checked' if error is None else f'{error:8.1e}'}{'  WRONG RESULT' if error is not None and error > WRONG else ''}{'' if peak <= number(p['limit_mb']) or p['plan'] == 'inside' else '  over the limit'}")
    print("\nIs the order of the times the one predicted?")
    for group in dict.fromkeys(p["group"] for p in programs.values()):
        for title, keep in (("with the plans of the limit", lambda p: p["plan"] not in ("inside", "outside")), ("all the plans", lambda p: True)):
            files = [f for f, p in programs.items() if p["group"] == group and f in measured and keep(p)]
            pairs = [(a, b) for a, b in itertools.combinations(files, 2) if abs(number(programs[a]["predicted_ms"]) / number(programs[b]["predicted_ms"]) - 1) > 0.05]
            right = sum((measured[a] < measured[b]) == (number(programs[a]["predicted_ms"]) < number(programs[b]["predicted_ms"])) for a, b in pairs)
            print(f"  {group}, {title}: {right} of {len(pairs)} pairs (predicted at least 5% apart)")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("make", "report"):
        sys.exit(__doc__)
    if sys.argv[1] == "make":
        make(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]), Path(sys.argv[3]))
