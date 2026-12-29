"""Programs with a memory plan, for a real GPU (HEonGPU). No training.

    python scripts/gpu_plans.py make CASES.json DIR       writes DIR/src/NNN.cu and DIR/programs.csv, with the predictions
    python scripts/gpu_plans.py report DIR RESULTS.csv    predicted against measured (scripts/run_gpu_plans.sbatch writes RESULTS.csv)

CASES.json: a list of {group, name, expression, limit_mb, plans}, plans: {name: {order, out}} as env_agent.py saves them, or "inside" /
"outside" for all the data kept on the GPU / moved out as soon as possible. Programs of the same group compute the same result."""
import csv
import itertools
import json
import re
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
COLUMNS = ("file", "group", "name", "plan", "limit_mb", "rotation_keys", "predicted_ms", "compute_ms", "moved_mb", "predicted_peak_mb")


def make(cases: list, folder: Path):
    import pytrs.config
    from fhe_rl.config import set_framework
    pytrs.config.framework = "unified"
    set_framework("unified")
    from fhe_rl.agent_gpu_code import compile_for_gpu, gpu_code, plan_of
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    (folder / "src").mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        with tempfile.TemporaryDirectory() as work:
            source, export = compile_for_gpu(case["expression"], Path(work))
            for label, saved in case["plans"].items():
                plan = plan_of(export, None if isinstance(saved, str) else saved["order"], None if isinstance(saved, str) else saved["out"])
                if saved == "outside":
                    plan = Plan(plan.program, plan.order, {}, True, plan.layout)
                name = f"{len(rows):03d}"
                code = gpu_code(source, export, plan)
                constants = re.search(r'const char\* path = "([^"]*)";', code)
                if constants:                                           # the values of the constants, in a file next to the program
                    shutil.copy2(constants[1], folder / "src" / f"{name}.bin")
                    code = code.replace(constants[0], f'const char* path = "@FOLDER@/{name}.bin";')
                (folder / "src" / f"{name}.cu").write_text(code, encoding="utf-8", newline="\n")
                rows.append((f"{name}.cu", case["group"], case["name"], label, round(case["limit_mb"], 3), len(plan.program.rotation_steps), round(plan.time_ms, 5),
                             round(plan.program.compute_ms, 5), round(plan.moved / MB, 3), round(plan.peak / MB, 3)))
                print(*rows[-1], flush=True)
    with open(folder / "programs.csv", "w", newline="") as f:
        csv.writer(f).writerows([COLUMNS, *rows])


def report(folder: Path, results: Path):
    programs = {r["file"]: r for r in csv.DictReader(open(folder / "programs.csv", newline=""))}
    runs = {}
    for r in csv.DictReader(open(results, newline="")):
        runs.setdefault(r["file"], []).append(r)
    number = lambda x: float(x) if x not in ("", None, "null") else float("nan")
    print(f"{'program':24s} {'plan':>9s} {'keys':>4s} | {'predicted ms':>12s} {'measured ms':>11s} {'ratio':>6s} {'first run':>9s} | {'limit MB':>8s} {'predicted':>9s} {'measured':>8s} | {'error':>8s}")
    measured = {}
    for file, p in programs.items():
        good = [r for r in runs.get(file, []) if r["exit"] == "0"]
        if not good:
            print(f"{p['name']:24s} {p['plan']:>9s} {p['rotation_keys']:>4s} | no result: {[r['exit'] for r in runs.get(file, [])]}")
            continue
        ms, peak = statistics.median(number(r["median_later_ms"]) for r in good), max(number(r["peak_mb"]) for r in good)
        error = max(number(r["max_error"]) for r in good)
        measured[file] = ms
        print(f"{p['name']:24s} {p['plan']:>9s} {p['rotation_keys']:>4s} | {number(p['predicted_ms']):12.3f} {ms:11.3f} {ms / number(p['predicted_ms']):6.2f} {statistics.median(number(r['first_ms']) for r in good):9.3f} | "
              f"{number(p['limit_mb']):8.2f} {number(p['predicted_peak_mb']):9.2f} {peak:8.2f} | {error:8.1e}{'' if error < 0.01 else '  WRONG RESULT'}{'' if peak <= number(p['limit_mb']) or p['plan'] == 'inside' else '  over the limit'}")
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
