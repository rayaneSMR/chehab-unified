"""Write the CHEHAB benchmarks of benchmarks/ as one dataset of expressions, one line "<expression>:<name>" each.

The instances are those of the end-to-end evaluation (SUITE and POLY_CONFIGS of run_benchmarks_unified.py).
Each C++ benchmark is run as that evaluation runs it, but with a stand-in for the RL agent that stops at
once: by then the compiler has written the expression it gives the agent (../expression.txt), and that is
what is kept. Needs the built benchmarks (scripts/build_e2e_benchmarks.sh).

    python scripts/extract_chehab_benchmarks.py            # writes RL/fhe_rl/datasets/chehab_benchmarks.txt
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmarks_unified import POLY, POLY_CONFIGS, POLY_INSTANCE, REPO, SUITE, compile_point, prepare_work_dir

OUT = REPO / "RL" / "fhe_rl" / "datasets" / "chehab_benchmarks.txt"


def main():
    work = REPO / f"extract_benchmarks_{os.getpid()}"
    lines, plain = [], []
    try:
        prepare_work_dir(work, [*SUITE, POLY])
        agent = work / "no_agent.sh"
        agent.write_text("#!/bin/sh\nexit 1\n")
        agent.chmod(0o755)
        env = dict(os.environ, PYTHON=str(agent))
        points = [(b, s, None, f"{b}_{s}") for b, sizes in SUITE.items() for s in sizes]
        points += [(POLY, None, c, f"tree_{c[0]}_{c[1]}_{POLY_INSTANCE}") for c in POLY_CONFIGS]
        for bench, slot, cfg, name in points:
            files = [work / "benchmarks" / f for f in ("expression.txt", "inputs.txt")]
            for f in files:
                f.unlink(missing_ok=True)
            compile_point(bench, work / "benchmarks" / bench, slot, 1.0, env, 600, cfg)
            text = files[0].read_text().strip() if files[0].exists() else ""
            if not text or "\n" in text or ":" in text:
                sys.exit(f"{name}: no single expression in {files[0]}")
            if "0" in files[1].read_text().splitlines()[1].split():
                plain.append(name)
            lines.append(f"{text}:{name}\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    OUT.write_text("".join(lines))
    print(f"{len(lines)} benchmarks in {OUT}")
    if plain:
        print(f"with plaintext inputs: {' '.join(plain)}")


if __name__ == "__main__":
    main()
