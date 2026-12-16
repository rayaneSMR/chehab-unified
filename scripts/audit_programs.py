"""Audit compiled CHEHAB programs for level and bootstrapping problems, on every backend at once.

Each program (a chehab-program/1 export) is replayed by the levels the code generator of its
backend spends (unified_memory.term_levels, the estimator's own rules: HEonGPU rescales every
product, Lattigo cipher x cipher products and explicit rescales), and checked for:

  underflow      a term below level 0: the library refuses the rescale (HEonGPU "Ciphertext modulus
                 can not be rescaled!") or the program is wrong; the program cannot run
  redundant      a bootstrap of a ciphertext still at the top level: a bootstrap for nothing
  wasted         levels left unused at the input of a bootstrap (sum over the bootstraps)
  spare          without bootstrapping, levels no term ever reaches: primes that only cost memory
  scale          Lattigo: terms whose scale reaches Delta^3 or more before a rescale. Lattigo does not
                 rescale a cipher x plain product, so two in a row leave Delta^3. Lattigo v5.0.7's
                 Rescale divides by one prime, as the replay counts, and leaves Delta^2; Add brings
                 the other operand to that scale. Correct while the values stay below Q_l / Delta^2:
                 a warning, not an error
  boot_scale     Lattigo: bootstraps of a ciphertext above scale Delta (a cipher x plain product
                 before its rescale): Lattigo's bootstrapping refuses it ("initial Q/Scale < 0.5*Q[0]/
                 MessageRatio") and the program stops
  no_compile     the expression does not compile or export

Programs come from exports on disk (--programs) and from expressions compiled here (--dataset), each
followed, with --rewrites, by states a random walk of the environment's actions reaches, as an
agent would. One CSV row per program; a summary per backend and set at the end.

    python3 scripts/audit_programs.py --programs 'RL/fhe_rl/datasets/memory_validation/unified/*/*/*/program.json' \\
        --dataset RL/fhe_rl/datasets/final_llm_dataset.txt --sources 300 --rewrites 20 \\
        --backends lattigo heongpu --out audit.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "fhe_rl"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts")]
from unified_memory import PROFILES, is_cipher_mul, load, term_levels  # noqa: E402


def lattigo_scales(program: dict) -> dict[int, int]:
    """Each ciphertext's scale as a power of Delta, by the Lattigo generator's rules: inputs,
    constants and bootstrap results at Delta; a product multiplies the scales; MulRelin of two
    ciphertexts and an explicit rescale divide by one prime (about Delta); additions keep the
    larger (Lattigo matches the smaller to it)."""
    by_id = {t["id"]: t for t in program["terms"]}
    scale: dict[int, int] = {}
    for t in program["terms"]:
        if t["role"] != "op" or t["type"] != "cipher":
            scale[t["id"]] = 1
            continue
        ops = [scale.get(o, 1) for o in t["operands"]]
        op = t["op"]
        if op == "bootstrap":
            scale[t["id"]] = 1
        elif op == "square":
            scale[t["id"]] = 2 * ops[0] - 1
        elif op == "mul":
            scale[t["id"]] = sum(ops) - (1 if is_cipher_mul(t, by_id) else 0)
        elif op == "rescale":
            scale[t["id"]] = ops[0] - 1
        else:
            scale[t["id"]] = max(ops)
    return scale

FIELDS = ["set", "name", "backend", "log_n", "primes", "top_level", "bootstraps", "min_level",
          "underflow", "first_underflow", "redundant", "wasted", "boot_inputs", "spare", "scale", "boot_scale", "error"]


def audit(program: dict) -> dict:
    profile = PROFILES[program["backend"]]()
    r = profile.ring(program)
    by_id = {t["id"]: t for t in program["terms"]}
    level = term_levels(program, r, profile)
    ops = [t for t in program["terms"] if t["role"] == "op" and t["type"] == "cipher"]
    below = [t for t in ops if level.get(t["id"], 0) < 0]
    boots = [t for t in ops if t["op"] == "bootstrap"]
    inputs = Counter(level[t["operands"][0]] for t in boots)
    min_level = min((level[t["id"]] for t in ops), default=r.max_level)
    scales = lattigo_scales(program) if program["backend"] == "lattigo" else {}
    return {
        "backend": program["backend"], "log_n": r.log_n, "primes": r.q, "top_level": r.max_level,
        "bootstraps": len(boots), "min_level": min_level, "underflow": len(below),
        "first_underflow": f"{below[0]['op']} #{below[0]['id']} at {level[below[0]['id']]}" if below else "",
        "redundant": inputs.get(r.max_level, 0),
        "wasted": sum(max(0, lv) * n for lv, n in inputs.items()),
        "boot_inputs": " ".join(f"{lv}:{n}" for lv, n in sorted(inputs.items())),
        "spare": max(0, min_level) if not boots else "",
        "scale": sum(1 for v in scales.values() if v >= 3) if scales else "",
        "boot_scale": sum(1 for t in boots if scales[t["operands"][0]] > 1) if scales else "",
    }


def from_exports(patterns: list[str], label: str | None = None):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True)):
            p = Path(path)
            # .../unified/<backend>/<set>/<name>/<file>.json, unless --label names the set
            name = p.parent.name
            set_ = label or (p.parts[-3] if len(p.parts) >= 3 else "")
            try:
                yield set_, name, load(p)
            except Exception as e:
                yield set_, name, e


def from_dataset(dataset: str, sources: int, seed: int, rewrites: int, backend: str, label: str):
    import payoff_table
    from measure_expression_memory import read_dataset
    payoff_table._init(backend, 16)
    estimator = payoff_table._worker["estimator"]
    rng = random.Random(seed)
    for _, name, expr in read_dataset(Path(dataset), sources, seed):
        state = expr
        for step in range(rewrites + 1):
            if step:
                nxt = payoff_table.neighbours(state)
                if not nxt:
                    break
                state = rng.choice(nxt)
            try:
                yield f"{label}{'' if step == 0 else '+rw'}", f"{name}+{step}", estimator.program(state)
            except Exception as e:
                yield f"{label}{'' if step == 0 else '+rw'}", f"{name}+{step}", e


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--programs", nargs="*", default=[], help="globs of program exports")
    p.add_argument("--dataset", help="expressions to compile, one per line (name after ':')")
    p.add_argument("--sources", type=int, default=200)
    p.add_argument("--rewrites", type=int, default=0, help="random rewrites after each source")
    p.add_argument("--backends", nargs="+", default=["lattigo", "heongpu"])
    p.add_argument("--label", help="set name of the programs (default: the folder above each export; for --dataset, \"dataset\"; rewrites get +rw)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    streams = [from_exports(args.programs, args.label if not args.dataset else None)]
    if args.dataset:
        streams += [from_dataset(args.dataset, args.sources, args.seed, args.rewrites, b, args.label or "dataset") for b in args.backends]

    summary = defaultdict(Counter)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for stream in streams:
            for set_, name, program in stream:
                if isinstance(program, Exception):
                    row = {"set": set_, "name": name, "error": f"{type(program).__name__}: {program}"[:200]}
                    key = (set_, "?")
                else:
                    try:
                        row = {"set": set_, "name": name, **audit(program)}
                    except Exception as e:
                        row = {"set": set_, "name": name, "backend": program.get("backend"),
                               "error": f"audit {type(e).__name__}: {e}"[:200]}
                    key = (set_, row.get("backend") or "?")
                w.writerow(row)
                s = summary[key]
                s["programs"] += 1
                if row.get("error"):
                    s["no_compile"] += 1
                    continue
                s["underflow"] += row["underflow"] > 0
                s["bootstrapped"] += row["bootstraps"] > 0
                s["bootstraps"] += row["bootstraps"]
                s["redundant"] += row["redundant"]
                s["wasted"] += row["wasted"]
                s["spare>0"] += bool(row["spare"])
                s["spare"] += row["spare"] or 0
                s["scale"] += bool(row["scale"])
                s["boot_scale"] += bool(row["boot_scale"])

    print(f"{'set':<12} {'backend':<8} {'programs':>8} {'no_compile':>10} {'underflow':>9} "
          f"{'bootstr.':>8} {'boots':>6} {'redund.':>7} {'wasted':>6} {'spare>0':>7} {'spare':>6} {'scale':>6} {'b_scale':>7}")
    for (set_, backend), s in sorted(summary.items()):
        print(f"{set_:<12} {backend:<8} {s['programs']:>8} {s['no_compile']:>10} {s['underflow']:>9} "
              f"{s['bootstrapped']:>8} {s['bootstraps']:>6} {s['redundant']:>7} {s['wasted']:>6} "
              f"{s['spare>0']:>7} {s['spare']:>6} {s['scale']:>6} {s['boot_scale']:>7}")
    print(f"rows: {args.out}")


if __name__ == "__main__":
    main()
