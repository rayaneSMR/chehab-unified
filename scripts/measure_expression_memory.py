"""Check the peak-RSS prediction of RL/fhe_rl/program_memory.py on RL expressions.

For every selected expression of a dataset (one s-expression per line, optionally ":name"):

  1. compile it to Lattigo with the RL pipeline (veclang_runner.generator.write_compiler_inputs,
     then veclang_runner),
     which also exports the program it generates (chehab-program/1);
  2. profile every parameter set that has no cost table yet (benchmarks/memory_costs), saving
     the table where the estimator looks for it (RL/fhe_rl/memory_costs);
  3. write the predictions (simulation and bound over every GC phase) for all expressions,
     before building or running anything;
  4. build each program and run it --runs times, recording the peak RAM it reports.

Results go to <out>/predictions.csv and <out>/measurements.csv (one row per run), with the
export and the logs of each expression in <out>/<index>/.

    python3 scripts/measure_expression_memory.py RL/fhe_rl/datasets/benchmarks.txt --out <dir>
    python3 scripts/measure_expression_memory.py RL/fhe_rl/datasets/final_llm_dataset.txt --sample 150 --out <dir>

The compilation uses fixed files of build/RL/veclang_runner, so only one instance may run at a
time on a checkout (a lock enforces it). Needs the RL Python environment (torch) and Go.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RL = ROOT / "RL"
RUNNER_DIR = ROOT / "build" / "RL" / "veclang_runner"
COSTS_SRC = ROOT / "benchmarks" / "memory_costs"
sys.path[:0] = [str(RL / "fhe_rl"), str(RL), str(RL / "pytrs")]
from program_memory import COSTS_DIR, MB, allocation_trace, default_costs, load, peak_bound, predict_rss, ring_of  # noqa: E402

PEAK = re.compile(r"peak_ram_memory_\(MB\): ([\d.]+)")
HAMMING = re.compile(r"ring\.Ternary\{H: (\d+)\}")
TOKEN = re.compile(r"\(|\)|[^\s()]+")
# Arity of the scalar operators in the CHEHAB benchmarks; the LLM-generated training set also has
# lines with unbalanced parentheses or other arities, which are not programs (one crashes the compiler).
ARITY = {"+": {2}, "*": {2}, "-": {1, 2}}


def well_formed(expr: str) -> bool:
    """Balanced parentheses, every node has an operator, and +, *, - have their arity."""
    stack = []
    tokens = TOKEN.findall(expr)
    for k, t in enumerate(tokens):
        if t == "(":
            if k + 1 == len(tokens) or tokens[k + 1] in "()":
                return False
            stack.append([tokens[k + 1], -1])
        elif t == ")":
            if not stack:
                return False
            op, n = stack.pop()
            if n not in ARITY.get(op, {n}):
                return False
            if stack:
                stack[-1][1] += 1
        elif stack:
            stack[-1][1] += 1
    return not stack and bool(tokens)


def read_dataset(path: Path, sample: int | None, seed: int) -> list[tuple[int, str, str]]:
    """(line index, name, expression) of the selected well-formed lines."""
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        expr, name = line.rsplit(":", 1) if ":" in line else (line, "")
        if well_formed(expr):
            rows.append((i, name.strip() or f"{path.stem}_{i}", expr.strip()))
    if sample and sample < len(rows):
        rows = sorted(random.Random(seed).sample(rows, sample))
    return rows


# veclang_runner backend argument, file it writes, line it prints once that file is written.
BACKENDS = {"lattigo": ("1", "generated_fhe.go"), "heongpu": ("2", "generated_fhe.cu")}


def compile_expression(expr: str, work: Path, timeout: int, backend: str = "lattigo") -> str | None:
    """Compile with the RL pipeline into work/program.json and the program (Lattigo: work/he/main.go
    with its go.mod; HEonGPU: work/generated_fhe.cu); None or an error."""
    (work / "expr.txt").write_text(expr + "\n")
    # The same input files as the estimator used in training (fhe_rl/compiled_memory.py).
    from veclang_runner.generator import write_compiler_inputs
    try:
        write_compiler_inputs(expr, RUNNER_DIR.parent)
    except Exception as e:
        (work / "generator.log").write_text(repr(e))
        return "generator failed"
    shutil.move(RUNNER_DIR.parent / "fhe_io_example.txt", RUNNER_DIR / "fhe_io_example.txt")
    arg, name = BACKENDS[backend]
    out = RUNNER_DIR / name
    out.unlink(missing_ok=True)
    run = subprocess.run([str(RUNNER_DIR / "veclang_runner"), "1", "1", arg, str(work / "program.json")],
                         cwd=RUNNER_DIR, capture_output=True, text=True, timeout=timeout)
    (work / "runner.log").write_text(run.stdout + run.stderr)
    # "<backend>_output: <file>" is printed once the program is written and closed. The runner then
    # runs the compiler's statistics pass (Quantifier), which aborts on operations it does not count
    # ("unhandled he operation", util/quantifier.cpp): that does not affect the
    # program, so only a missing program counts as a failure.
    if f"{backend}_output: {name}" not in run.stdout or not out.exists():
        return f"veclang_runner failed (exit {run.returncode})"
    if backend == "heongpu":
        shutil.copy2(out, work / name)
        return None
    go = out
    (work / "he").mkdir(exist_ok=True)
    shutil.copy2(go, work / "he" / "main.go")
    for f in ("go.mod", "go.sum"):
        shutil.copy2(COSTS_SRC / f, work / "he" / f)
    return None


def cost_table_path(program: dict) -> Path:
    ring = ring_of(program)
    return COSTS_DIR / f"lattigo_logn{ring.log_n}_q{ring.q}_p{ring.p}_{program['params']['ring_type']}.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample", type=int, help="random sample of this many lines (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per build or run")
    parser.add_argument("--compile_timeout", type=int, default=300,
                        help="seconds per compilation (a few seconds normally; some inputs make it loop)")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = open(RUNNER_DIR / ".measure_lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    rows = read_dataset(Path(args.dataset), args.sample, args.seed)
    print(f"{len(rows)} expressions from {args.dataset}", flush=True)

    # 1. Compile and export.
    compiled = []
    for i, name, expr in rows:
        work = out / str(i)
        work.mkdir(exist_ok=True)
        try:
            error = compile_expression(expr, work, args.compile_timeout)
        except subprocess.TimeoutExpired:
            error = "compilation timed out"
        print(f"[compile] {i} {name}: {error or 'ok'}", flush=True)
        compiled.append((i, name, work, error))

    # 2. Profile the parameter sets without a cost table (one program of each).
    costprof = out / "costprof"
    profiled: dict[Path, str | None] = {}
    for i, name, work, error in compiled:
        if error:
            continue
        program = load(work / "program.json")
        table = cost_table_path(program)
        if table.exists() or table in profiled:
            continue
        if not costprof.exists():
            subprocess.run(["go", "build", "-o", str(costprof), "."], cwd=COSTS_SRC, check=True)
        h = HAMMING.search((work / "he" / "main.go").read_text())
        res = subprocess.run([str(costprof), str(work / "program.json"), h.group(1) if h else "192"],
                             capture_output=True, text=True, timeout=args.timeout)
        if res.returncode == 0:
            table.write_text(res.stdout)
            profiled[table] = None
        else:
            profiled[table] = f"cost profiler failed: {res.stderr[-200:]}"
        print(f"[profile] {table.name}: {profiled[table] or 'ok'}", flush=True)

    # 3. Predictions, written before anything runs.
    fields = ["index", "name", "status", "log_n", "q", "p", "ring", "terms", "rotation_keys",
              "live_peak_MB", "predicted_MB", "bound_MB", "gc_cycles"]
    predictions = {}
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, name, work, error in compiled:
            row = {"index": i, "name": name, "status": error or "ok"}
            if not error:
                program = load(work / "program.json")
                ring = ring_of(program)
                row.update(log_n=ring.log_n, q=ring.q, p=ring.p, ring=program["params"]["ring_type"],
                           terms=len(program["terms"]), rotation_keys=len(program["rotation_steps"]))
                try:
                    r = predict_rss(program, default_costs(program))
                    row.update(live_peak_MB=f"{r['peak_live']:.3f}", predicted_MB=f"{r['rss']:.3f}",
                               bound_MB=f"{r['rss_bound']:.3f}", gc_cycles=r["gc_cycles"])
                    predictions[i] = row
                except (FileNotFoundError, NotImplementedError) as e:
                    row["status"] = f"not predicted: {e}"[:200]
            w.writerow(row)
    print(f"[predict] {len(predictions)} predicted", flush=True)

    # 4. Build and run.
    with open(out / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "name", "run", "peak_ram_MB", "exit", "wall_s", "build_s"])
        w.writeheader()
        for i, name, work, error in compiled:
            if i not in predictions:
                continue
            he = work / "he"
            start = time.time()
            try:
                build = subprocess.run(["go", "build", "-o", "prog", "."], cwd=he, capture_output=True,
                                       text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print(f"[build] {i}: timed out", flush=True)
                continue
            build_s = round(time.time() - start, 1)
            if build.returncode != 0:
                (work / "build.log").write_text(build.stdout + build.stderr)
                print(f"[build] {i}: failed", flush=True)
                continue
            for run in range(1, args.runs + 1):
                start = time.time()
                try:
                    res = subprocess.run(["./prog"], cwd=he, capture_output=True, text=True, timeout=args.timeout)
                    status, text = res.returncode, res.stdout + res.stderr
                except subprocess.TimeoutExpired:
                    status, text = "timeout", ""
                (work / f"run_{run}.log").write_text(text)
                m = PEAK.search(text)
                w.writerow({"index": i, "name": name, "run": run, "peak_ram_MB": m.group(1) if m else "NA",
                            "exit": status, "wall_s": round(time.time() - start, 1), "build_s": build_s})
                f.flush()
                if status != 0:
                    break
            (he / "prog").unlink(missing_ok=True)
            print(f"[run] {i} {name}: predicted {predictions[i]['predicted_MB']} MB, "
                  f"bound {predictions[i]['bound_MB']} MB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
