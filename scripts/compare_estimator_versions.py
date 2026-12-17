"""Check that the peak-memory estimator gives the same result as an earlier version of it.

For every program export given, the estimator of git revision REV (RL/fhe_rl/unified_memory.py and
the modules it imports, as they were at REV) and the current one compute the peak; the script
reports every program where the components, the operation at the peak or the memory at any step
differ. Used to check that a change meant to leave the predictions alone (such as moving the library
profiles into data files) does leave them alone.

    python3 scripts/compare_estimator_versions.py --ref 1503a5c0 \
        'RL/fhe_rl/datasets/memory_validation/**/program.json' \
        'RL/fhe_rl/datasets/memory_validation/*/*.json' \
        'RL/fhe_rl/datasets/memory_validation/unified/heongpu/nets/*/*.json'

Both versions read the cached Lattigo bootstrap counts of the current tree (RL/fhe_rl/bootstrap_counts).
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "RL" / "fhe_rl"
MODULES = ("unified_memory.py", "heongpu_bootstrap.py", "lattigo_bootstrap.py")


def load_version(rev: str, into: Path):
    """The estimator module as it was at rev, importable from `into`."""
    for name in MODULES:
        show = subprocess.run(["git", "show", f"{rev}:RL/fhe_rl/{name}"], cwd=ROOT, capture_output=True, text=True)
        if show.returncode == 0:
            (into / name).write_text(show.stdout)
    for folder in ("bootstrap_counts", "profiles"):
        show = subprocess.run(["git", "ls-tree", "--name-only", f"{rev}", f"RL/fhe_rl/{folder}/"], cwd=ROOT,
                              capture_output=True, text=True)
        if show.returncode == 0 and show.stdout.strip():
            (into / folder).mkdir(exist_ok=True)
            for path in show.stdout.split():
                blob = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True)
                (into / folder / Path(path).name).write_text(blob.stdout)
    # The cached bootstrap counts of the current tree, so that neither version runs btpcounts.
    if (PKG / "bootstrap_counts").exists():
        shutil.copytree(PKG / "bootstrap_counts", into / "bootstrap_counts", dirs_exist_ok=True)
    return import_from(into)


def import_from(folder: Path):
    for name in ("unified_memory", "heongpu_bootstrap", "lattigo_bootstrap"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    try:
        return importlib.import_module("unified_memory")
    finally:
        sys.path.remove(str(folder))


def run(module, program: dict):
    profile = module.PROFILES[program["backend"]]()
    curve: list = []
    t = time.time()
    peak = module.peak_memory(program, profile, curve)
    return peak, curve, time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="git revision of the earlier estimator")
    p.add_argument("exports", nargs="+", help="globs of program exports (chehab-program/1)")
    args = p.parse_args()

    files = []
    for pattern in args.exports:
        files += glob.glob(pattern, recursive=True)
    files = [f for f in dict.fromkeys(sorted(files))
             if Path(f).is_file() and '"chehab-program/1"' in Path(f).read_text(errors="ignore")[:400]]
    with tempfile.TemporaryDirectory() as tmp:
        old = load_version(args.ref, Path(tmp))
        new = import_from(PKG)
        differ = 0
        times = [0.0, 0.0]
        for f in files:
            program = json.loads(Path(f).read_text())
            po, co, to = run(old, program)
            pn, cn, tn = run(new, program)
            times[0] += to
            times[1] += tn
            same = po.components == pn.components and po.at_term == pn.at_term and co == cn
            if not same:
                differ += 1
                parts = {k: (po.components.get(k), pn.components.get(k))
                         for k in set(po.components) | set(pn.components) if po.components.get(k) != pn.components.get(k)}
                print(f"DIFFERS {f}: total {po.total} -> {pn.total} bytes, at term {po.at_term} -> {pn.at_term}, {parts}")
            else:
                print(f"same    {f}: {pn.total / old.MB:.1f} MB at term {pn.at_term}")
    print(f"{len(files)} programs, {differ} differ (time {args.ref}: {times[0]:.1f} s, current: {times[1]:.1f} s)")
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
