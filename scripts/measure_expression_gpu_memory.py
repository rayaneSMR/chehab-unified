"""Check the peak GPU memory predicted by the unified model (RL/fhe_rl/unified_memory.py) on RL
expressions compiled to HEonGPU (CKKS).

For every selected expression of a dataset (one s-expression per line, optionally ":name"), e.g.
the rewritten states of scripts/random_walk_states.py:

  1. compile it to HEonGPU with the RL pipeline (veclang_runner backend 2), which also exports
     the program it generates (chehab-program/1, same format as for Lattigo);
  2. predict its peak with the unified model (before building or running it);
  3. add the probes of scripts/add_gpu_probes.py, which print the exact peak of HEonGPU's memory
     pool at the end of the run (and with --probe_ops the exact peak of each circuit statement),
     then build it against HEonGPU (CMake + nvcc, one build directory reused for every program);
  4. run it --runs times and record both peaks: the one the generated program reports, sampled
     every 100 us (peak_gpu_memory_(MB)), and the exact one of the pool's counters.

Results: <out>/programs.csv (one row per expression: structure and prediction) and
<out>/measurements.csv (one row per run), with the export, the CUDA source and the logs of each
expression in <out>/<index>/.

    python3 scripts/measure_expression_gpu_memory.py <states.txt> --out <dir>

Needs a GPU node, the chehabEnv conda environment activated (Python, and the CUDA toolchain the
programs are built with; no `module load cuda`), and HEonGPU 1.1 installed by scripts/setup_heongpu.sh.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

from add_gpu_probes import patch as add_gpu_probes
from measure_expression_memory import compile_expression, read_dataset
from unified_memory import MB, PROFILES, peak_memory

PEAK = re.compile(r"peak_gpu_memory_\(MB\): ([\d.]+)")
EXACT = re.compile(r"^GPROBE end (\d+) (\d+)$", re.M)

# The build of the HEonGPU benchmarks (identical in every benchmarks/*/heongpu): conda's nvcc and
# g++, NTL and GMP from conda, HEonGPU 1.1 in $HEONGPU_DIR (default ~/local/heongpu-conda, installed
# by scripts/setup_heongpu.sh), run paths set so that the program finds librmm without LD_LIBRARY_PATH.
CMAKE = Path(__file__).resolve().parent.parent / "benchmarks" / "box_blur" / "heongpu" / "CMakeLists.txt"


def structure(program: dict) -> dict:
    params = program["params"] or {}
    ops = Counter(t.get("op") for t in program["terms"] if t["role"] == "op")
    return dict(log_n=params.get("log_n"), q=len(params.get("log_q", [])), p=len(params.get("log_p", [])),
                terms=len(program["terms"]), rotation_keys=len(program["rotation_steps"]),
                inputs=sum(t["role"] == "input" for t in program["terms"]),
                ops=json.dumps(dict(sorted(ops.items()))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample", type=int, help="random sample of this many lines (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--compile_timeout", type=int, default=300)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per build or run")
    parser.add_argument("--probe_ops", action="store_true",
                        help="also print the exact peak of each circuit statement (the sampled peak is then not valid)")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_ARCH", "80")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = out / "cuda_project"
    project.mkdir(exist_ok=True)
    shutil.copy2(CMAKE, project / "CMakeLists.txt")
    configured = False

    rows = read_dataset(Path(args.dataset), args.sample, args.seed)
    print(f"{len(rows)} expressions from {args.dataset}, CUDA_ARCH {os.environ['CUDA_ARCH']}", flush=True)
    fields = ["index", "name", "status", "log_n", "q", "p", "terms", "rotation_keys", "inputs", "ops",
              "unified_MB", "unified_at_term", "unified_parts", "build_s"]
    with open(out / "programs.csv", "w", newline="") as pf, open(out / "measurements.csv", "w", newline="") as mf:
        programs = csv.DictWriter(pf, fieldnames=fields)
        programs.writeheader()
        runs = csv.DictWriter(mf, fieldnames=["index", "name", "run", "peak_gpu_MB", "exact_peak_gpu_MB",
                                              "exit", "wall_s"])
        runs.writeheader()
        for i, name, expr in rows:
            work = out / str(i)
            work.mkdir(exist_ok=True)
            row = {"index": i, "name": name}
            try:
                error = compile_expression(expr, work, args.compile_timeout, backend="heongpu")
            except subprocess.TimeoutExpired:
                error = "compilation timed out"
            if not error:
                program = json.loads((work / "program.json").read_text())
                row.update(structure(program))
                peak = peak_memory(program, PROFILES["heongpu"]())
                row.update(unified_MB=f"{peak.total / MB:.3f}", unified_at_term=peak.at_term,
                           unified_parts=json.dumps({k: round(v, 3) for k, v in peak.as_mb().items() if k != "total"}))
                text, info = add_gpu_probes((work / "generated_fhe.cu").read_text(), args.probe_ops)
                if info["missing"]:
                    print(f"[probe] {i}: no probe for {info['missing']}", flush=True)
                (project / "generated_fhe.cu").write_text(text)
                start = time.time()
                if not configured:
                    cfg = subprocess.run(["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                                          f"-DCMAKE_CUDA_ARCHITECTURES={os.environ['CUDA_ARCH']}"],
                                         cwd=project, capture_output=True, text=True)
                    (out / "cmake_configure.log").write_text(cfg.stdout + cfg.stderr)
                    if cfg.returncode != 0:
                        raise SystemExit(f"cmake configure failed, see {out / 'cmake_configure.log'}")
                    configured = True
                binary = project / "build" / "generated_fhe"
                binary.unlink(missing_ok=True)
                try:
                    build = subprocess.run(["cmake", "--build", "build", "-j", str(os.cpu_count() or 4)],
                                           cwd=project, capture_output=True, text=True, timeout=args.timeout)
                    if build.returncode != 0 or not binary.exists():
                        (work / "build.log").write_text(build.stdout + build.stderr)
                        error = "build failed"
                except subprocess.TimeoutExpired:
                    error = "build timed out"
                row["build_s"] = round(time.time() - start, 1)
            row["status"] = error or "ok"
            programs.writerow(row)
            pf.flush()
            print(f"[compile+build] {i} {name}: {row['status']}", flush=True)
            if error:
                continue
            for run in range(1, args.runs + 1):
                start = time.time()
                try:
                    res = subprocess.run([str(binary)], cwd=work, capture_output=True, text=True, timeout=args.timeout)
                    status, text = res.returncode, res.stdout + res.stderr
                except subprocess.TimeoutExpired:
                    status, text = "timeout", ""
                (work / f"run_{run}.log").write_text(text)
                m, e = PEAK.search(text), EXACT.search(text)
                runs.writerow({"index": i, "name": name, "run": run,
                               "peak_gpu_MB": m.group(1) if m and not args.probe_ops else "NA",
                               "exact_peak_gpu_MB": f"{int(e.group(2)) / MB:.3f}" if e else "NA",
                               "exit": status, "wall_s": round(time.time() - start, 1)})
                mf.flush()
                if status != 0:
                    break
            print(f"[run] {i} {name}: predicted {row['unified_MB']} MB, exact peak "
                  f"{int(e.group(2)) / MB if e else 'NA'} MB, sampled {m.group(1) if m else 'NA'} MB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
