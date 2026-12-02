"""Measure the peak GPU memory of RL expressions compiled to HEonGPU (CKKS), to design its model.

For every selected expression of a dataset (one s-expression per line, optionally ":name"), e.g.
the rewritten states of scripts/random_walk_states.py:

  1. compile it to HEonGPU with the RL pipeline (veclang_runner backend 2), which also exports
     the program it generates (chehab-program/1, same format as for Lattigo);
  2. build it against HEonGPU (CMake + nvcc, in one build directory reused for every program);
  3. run it --runs times and record the peak GPU memory it reports: the peak usage of HEonGPU's
     memory pool, sampled every 100 us by the generated program (peak_gpu_memory_(MB)).

There is no HEonGPU memory model yet: this collects the measurements and the structure of each
program (parameters, operations, rotation keys) that the model will be designed and checked on.

Results: <out>/programs.csv (one row per expression) and <out>/measurements.csv (one row per run),
with the export, the CUDA source and the logs of each expression in <out>/<index>/.

    python3 scripts/measure_expression_gpu_memory.py <states.txt> --out <dir>

Needs a GPU node, CUDA, and HEonGPU installed in $HEONGPU_DIR (default ~/local/heongpu, see
scripts/setup_heongpu.sh), plus the RL Python environment for the compilation.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

from measure_expression_memory import RUNNER_DIR, compile_expression, read_dataset

PEAK = re.compile(r"peak_gpu_memory_\(MB\): ([\d.]+)")

# Same build as run_morl_heongpu_ckks_benchmarks.py (paths of the cluster's HEonGPU, NTL and GMP).
CMAKE = """cmake_minimum_required(VERSION 3.18)
project(generated_fhe LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(DEFINED ENV{HEONGPU_DIR})
    set(HEONGPU_DIR $ENV{HEONGPU_DIR})
else()
    set(HEONGPU_DIR "$ENV{HOME}/local/heongpu")
endif()
set(NTL_DIR "$ENV{HOME}/local/ntl")
set(GMP_DIR "/share/apps/NYUAD6/spack/spack-0.23.0/opt/spack/linux-rocky8-zen/gcc-8.5.0/gmp-6.3.0-zims4vx7m6ggtn3ava2r2ksidghaly5v")
list(APPEND CMAKE_PREFIX_PATH "${HEONGPU_DIR}")
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(rmm QUIET CONFIG)
add_executable(generated_fhe generated_fhe.cu)
target_include_directories(generated_fhe BEFORE PRIVATE "${HEONGPU_DIR}/include")
target_include_directories(generated_fhe PRIVATE "${HEONGPU_DIR}/include/HEonGPU-1.1"
    "${HEONGPU_DIR}/include/GPUFFT-1.0" "${HEONGPU_DIR}/include/GPUNTT-1.0"
    "${HEONGPU_DIR}/include/RNGonGPU-1.0" "${NTL_DIR}/include" "${GMP_DIR}/include")
target_link_libraries(generated_fhe PRIVATE "${HEONGPU_DIR}/lib/libheongpu.a"
    "${HEONGPU_DIR}/lib64/libfft-1.0.a" "${HEONGPU_DIR}/lib64/libntt-1.0.a" "${HEONGPU_DIR}/lib64/librngongpu-1.0.a")
if(rmm_FOUND)
    target_link_libraries(generated_fhe PRIVATE rmm::rmm)
else()
    target_link_libraries(generated_fhe PRIVATE "${HEONGPU_DIR}/lib64/librmm.so" "${HEONGPU_DIR}/lib64/librapids_logger.so")
endif()
target_link_libraries(generated_fhe PRIVATE "${NTL_DIR}/lib/libntl.so" "${GMP_DIR}/lib/libgmp.so"
    CUDA::cudart Threads::Threads OpenSSL::Crypto OpenSSL::SSL ZLIB::ZLIB)
target_compile_definitions(generated_fhe PRIVATE LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE)
set_target_properties(generated_fhe PROPERTIES CUDA_ARCHITECTURES "$ENV{CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
"""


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
    args = parser.parse_args()
    os.environ.setdefault("CUDA_ARCH", "70")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = open(RUNNER_DIR / ".measure_lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    project = out / "cuda_project"
    project.mkdir(exist_ok=True)
    (project / "CMakeLists.txt").write_text(CMAKE)
    configured = False

    rows = read_dataset(Path(args.dataset), args.sample, args.seed)
    print(f"{len(rows)} expressions from {args.dataset}, CUDA_ARCH {os.environ['CUDA_ARCH']}", flush=True)
    fields = ["index", "name", "status", "log_n", "q", "p", "terms", "rotation_keys", "inputs", "ops", "build_s"]
    with open(out / "programs.csv", "w", newline="") as pf, open(out / "measurements.csv", "w", newline="") as mf:
        programs = csv.DictWriter(pf, fieldnames=fields)
        programs.writeheader()
        runs = csv.DictWriter(mf, fieldnames=["index", "name", "run", "peak_gpu_MB", "exit", "wall_s"])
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
                row.update(structure(json.loads((work / "program.json").read_text())))
                shutil.copy2(work / "generated_fhe.cu", project / "generated_fhe.cu")
                start = time.time()
                if not configured:
                    cfg = subprocess.run(["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"],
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
                m = PEAK.search(text)
                runs.writerow({"index": i, "name": name, "run": run, "peak_gpu_MB": m.group(1) if m else "NA",
                               "exit": status, "wall_s": round(time.time() - start, 1)})
                mf.flush()
                if status != 0:
                    break
            print(f"[run] {i} {name}: {text.count(chr(10))} lines, peak {m.group(1) if m else 'NA'} MB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
