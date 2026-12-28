"""Check the peak-RSS prediction of the unified model (RL/fhe_rl/unified_memory.py) on RL expressions.

For every selected expression of a dataset (one s-expression per line, optionally ":name"):

  1. compile it to Lattigo with the RL pipeline (veclang_runner.generator.write_compiler_inputs,
     then veclang_runner),
     which also exports the program it generates (chehab-program/1);
  2. write the predictions for all expressions, before building or running anything: the unified
     model's peak, its components and the operation it happens at;
  3. build every program (--jobs at a time), then run them one after the other, alone, --runs times
     each, recording the peak RAM it reports, the execution time of the circuit, the time to
     generate the rotation keys and their number. The generated
     programs run with GOGC=1 (src/fheco/code_gen/gen_func_lattigo.cpp), so RSS follows the live set.
     With --probe, the program also prints its RSS after each setup step and before each operation
     (scripts/add_lattigo_probes.py), to fit the setup constants of the model.

Results go to <out>/predictions.csv and <out>/measurements.csv (one row per run), with the
export and the logs of each expression in <out>/<index>/.

    python3 scripts/measure_expression_memory.py RL/fhe_rl/datasets/benchmarks.txt --out <dir>
    python3 scripts/measure_expression_memory.py RL/fhe_rl/datasets/final_llm_dataset.txt --sample 150 --out <dir>

Each expression is compiled in its own directory (<out>/<index>/compile), so several instances
(Lattigo and HEonGPU) can run at the same time on one checkout. Needs the RL Python environment (torch) and Go.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RL = ROOT / "RL"
RUNNER_DIR = ROOT / "build" / "RL" / "veclang_runner"
COSTS_SRC = ROOT / "benchmarks" / "memory_costs"
sys.path[:0] = [str(RL / "fhe_rl"), str(RL), str(RL / "pytrs")]
from unified_memory import MB, PROFILES, load, peak_memory, ring_of  # noqa: E402
from add_lattigo_probes import patch as add_rss_probes  # noqa: E402

PEAK = re.compile(r"peak_ram_memory_\(MB\): ([\d.]+)")
EXEC = re.compile(r"circuit_execution_time_\(ms\): ([\d.]+)")
KEYGEN = re.compile(r"galois_keys_generation_time_\(ms\): ([\d.]+)")
KEYS = re.compile(r'"galois_keys":(\d+)')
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
    # The same input files as the estimator (fhe_rl/compiled_memory.py), in a directory of this
    # expression: veclang_runner reads ../vectorized_code.txt, ../inputs.txt and ./fhe_io_example.txt,
    # and writes the program, relative to the directory it runs in.
    from veclang_runner.generator import write_compiler_inputs
    compile_dir = work / "compile"
    run_dir = compile_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        write_compiler_inputs(expr, compile_dir)
    except Exception as e:
        (work / "generator.log").write_text(repr(e))
        return "generator failed"
    shutil.move(compile_dir / "fhe_io_example.txt", run_dir / "fhe_io_example.txt")
    arg, name = BACKENDS[backend]
    out = run_dir / name
    out.unlink(missing_ok=True)
    run = subprocess.run([str(RUNNER_DIR / "veclang_runner"), "1", "1", arg, str(work / "program.json")],
                         cwd=run_dir, capture_output=True, text=True, timeout=timeout)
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
    parser.add_argument("--probe", action="store_true", help="print the RSS after each setup step and operation")
    parser.add_argument("--jobs", type=int, default=1, help="compilations and builds at a time (runs are never parallel)")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows = read_dataset(Path(args.dataset), args.sample, args.seed)
    print(f"{len(rows)} expressions from {args.dataset}", flush=True)

    # 1. Compile and export.
    def compile_row(row):
        i, name, expr = row
        work = out / str(i)
        work.mkdir(exist_ok=True)
        try:
            error = compile_expression(expr, work, args.compile_timeout)
        except subprocess.TimeoutExpired:
            error = "compilation timed out"
        print(f"[compile] {i} {name}: {error or 'ok'}", flush=True)
        return i, name, work, error

    with ThreadPoolExecutor(args.jobs) as pool:
        compiled = list(pool.map(compile_row, rows))

    # 2. Predictions, written before anything runs.
    fields = ["index", "name", "status", "log_n", "q", "p", "ring", "terms", "rotation_keys",
              "unified_MB", "unified_at_term", "unified_parts"]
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
                peak = peak_memory(program, PROFILES["lattigo"]())
                row.update(unified_MB=f"{peak.total / MB:.3f}", unified_at_term=peak.at_term,
                           unified_parts=json.dumps({k: round(v, 3) for k, v in peak.as_mb().items() if k != "total"}))
                predictions[i] = row
            w.writerow(row)
    print(f"[predict] {len(predictions)} predicted", flush=True)

    # 3. Build.
    def build_program(i, work):
        """Seconds the build took, None if it failed."""
        he = work / "he"
        if args.probe:
            text, info = add_rss_probes((he / "main.go").read_text())
            (he / "main.go").write_text(text)
            print(f"[probe] {i}: {info}", flush=True)
        start = time.time()
        try:
            build = subprocess.run(["go", "build", "-o", "prog", "."], cwd=he, capture_output=True,
                                   text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"[build] {i}: timed out", flush=True)
            return None
        if build.returncode != 0:
            (work / "build.log").write_text(build.stdout + build.stderr)
            print(f"[build] {i}: failed", flush=True)
            return None
        return round(time.time() - start, 1)

    with ThreadPoolExecutor(args.jobs) as pool:
        builds = {i: pool.submit(build_program, i, work) for i, _, work, _ in compiled if i in predictions}
    print(f"[build] {sum(b.result() is not None for b in builds.values())} built", flush=True)

    # 4. Run, one program at a time.
    with open(out / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "name", "run", "peak_ram_MB", "exit", "wall_s", "build_s",
                                          "exec_ms", "keygen_ms", "rotation_keys"])
        w.writeheader()
        for i, name, work, error in compiled:
            build_s = builds[i].result() if i in builds else None
            if build_s is None:
                continue
            he = work / "he"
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
                            "exit": status, "wall_s": round(time.time() - start, 1), "build_s": build_s,
                            **{k: x.group(1) if (x := p.search(text)) else "NA" for k, p in
                               (("exec_ms", EXEC), ("keygen_ms", KEYGEN), ("rotation_keys", KEYS))}})
                f.flush()
                if status != 0:
                    break
            (he / "prog").unlink(missing_ok=True)
            print(f"[run] {i} {name}: predicted {predictions[i]['unified_MB']} MB, "
                  f"measured {m.group(1) if m else 'NA'} MB (last run)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
