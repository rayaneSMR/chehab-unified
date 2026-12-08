"""Fit the setup constants of the unified model's Lattigo profile on RSS probes.

Input: output directories of measure_expression_memory.py --probe (the bench and train sets of
measure_unified_lattigo.sbatch). Each run log has "PROBE <step> <RSS bytes>" lines after every
setup step and before every operation (scripts/add_lattigo_probes.py); the smallest value over
the runs is kept, the least disturbed by the system.

For each setup step, what it adds to the RSS is compared with what the formulas of the model say
it allocates (keys, encrypted inputs, encoded constants, the automorphism tables). The difference
is the part with no formula: the ring tables of the parameters, the work buffers of the key
generator and of the encryptor, the encoder. It is fitted, per step, as
    a + 8 * N * (b*Q + c*P + d)  bytes
by least squares over all programs, and the fit and its worst miss are printed. The circuit part
(highest RSS during the circuit minus the RSS before it) is compared with the model's the same way,
without a fit: the evaluator's work buffers that the first product or rotation writes are there.

    python3 scripts/fit_lattigo_setup.py RL/fhe_rl/datasets/memory_validation/unified/lattigo/{bench,train}
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "RL" / "fhe_rl"))
from unified_memory import MB, WORD, Lattigo, load, peak_memory, ring_of  # noqa: E402

STEPS = ["params", "sk_pk_relin_key", "galois_keys", "encoder", "evaluator", "inputs_encrypted",
         "encrypt_timing_loop", "constants_encoded"]


def rss_by_step(work: Path) -> dict[str, int] | None:
    runs = []
    for log in sorted(work.glob("run_*.log")):
        d = {}
        for line in log.read_text().splitlines():
            if line.startswith("PROBE "):
                tag, value = line[6:].rsplit(" ", 1)
                d[tag] = int(value)
        if "circuit_done" in d:  # a complete run
            runs.append(d)
    if not runs:
        return None
    return {tag: min(r[tag] for r in runs if tag in r) for tag in runs[0]}


def model_steps(program: dict, r) -> dict[str, int]:
    """Bytes each step allocates according to the model's formulas (0: no formula)."""
    s = Lattigo().setup(program, r)
    terms = program["terms"]
    n_in = len({t["object"] for t in terms if t["role"] == "input" and t["type"] == "cipher"})
    n_plain = sum(1 for t in terms if t["role"] == "const") + len(
        {t["label"] for t in terms if t["role"] == "input" and t["type"] == "plain"})
    return {
        "params": 0,
        "sk_pk_relin_key": WORD * (s["secret_public_key"] + s["relin_key"]),
        "galois_keys": WORD * s["galois_keys"],
        "encoder": 0,
        "evaluator": WORD * s["automorphism_index"],  # its work buffers are not written yet
        "inputs_encrypted": WORD * n_in * r.ciphertext(r.max_level),
        "encrypt_timing_loop": 0,
        "constants_encoded": WORD * n_plain * r.plaintext(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--worst", type=int, default=5)
    args = parser.parse_args()

    rows, skipped = [], 0
    for s in args.sets:
        for work in sorted(p for p in Path(s).iterdir() if p.name.isdigit()):
            rss = rss_by_step(work)
            if not rss or not (work / "program.json").exists() or any(t not in rss for t in STEPS):
                continue
            program = load(work / "program.json")
            if any(t.get("op") == "bootstrap" for t in program["terms"]):
                skipped += 1  # the bootstrapper's keys and matrices: a separate part of the model
                continue
            r = ring_of(program)
            model = model_steps(program, r)
            prev, steps = 0, {}
            for t in STEPS:
                steps[t] = (rss[t] - prev, model[t])  # (measured, formula) bytes
                prev = rss[t]
            circuit = max(v for k, v in rss.items() if k.startswith("term ") or k == "circuit_done")
            pk = peak_memory(program, Lattigo())
            rows.append(dict(name=f"{Path(s).name}/{work.name}", n=r.n, q=r.q, p=r.p, steps=steps,
                             circuit=circuit - rss["constants_encoded"], peak=circuit, model_peak=pk.total))
    if not rows:
        raise SystemExit("no complete probed run found")
    params = sorted({(x["n"], x["q"], x["p"]) for x in rows})
    print(f"{len(rows)} programs without bootstrapping ({skipped} with, left out), {len(params)} parameter sets: "
          + ", ".join(f"N=2^{n.bit_length() - 1} Q={q} P={p}" for n, q, p in params))

    # Features of the fit; P only if it varies, else it cannot be told apart from the N term.
    names = ["a", "b", "c", "d"]
    feats = [lambda x: 1.0, lambda x: WORD * x["n"] * x["q"], lambda x: WORD * x["n"] * x["p"], lambda x: WORD * x["n"]]
    if len({x["p"] for x in rows}) == 1:
        names, feats = ["a", "b", "d"], [feats[0], feats[1], feats[3]]
        print(f"\nP is {rows[0]['p']} in every program: the fit cannot separate it from d (d includes c*P)")
    print("\nper setup step: measured - formula = a + 8N(bQ + cP + d) bytes")
    X = np.array([[f(x) for f in feats] for x in rows])
    rank = np.linalg.matrix_rank(X)
    for t in STEPS:
        meas = np.array([x["steps"][t][0] for x in rows], float)
        form = np.array([x["steps"][t][1] for x in rows], float)
        y = meas - form
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        print(f"  {t:20s} measured median {np.median(meas) / MB:7.2f} MB, formula median {np.median(form) / MB:7.2f} MB, "
              f"rest median {np.median(y) / MB:+7.2f} MB -> "
              + ", ".join(f"{n} {c / MB:+.2f} MB" if n == "a" else f"{n} {c:+.3f}" for n, c in zip(names, coef))
              + f"; fit miss max {np.abs(res).max() / MB:.2f} MB")
    if rank < len(names):
        print(f"  (only {rank} independent features over these parameter sets: the fit is not unique)")

    errs = [x["model_peak"] / x["peak"] - 1 for x in rows]
    print(f"\npeak RSS: model / measured - 1: median {100 * statistics.median(errs):+.1f}%, "
          f"min {100 * min(errs):+.1f}%, max {100 * max(errs):+.1f}%  (with the current constants)")
    by = defaultdict(list)
    for x in rows:
        by[(x["n"], x["q"], x["p"])].append(x["circuit"] / MB)
    print("circuit: highest RSS during the circuit minus the RSS before it, per parameter set (MB):")
    for (n, q, p), v in sorted(by.items()):
        print(f"  N=2^{n.bit_length() - 1} Q={q:2d} P={p}: n {len(v):3d}, median {statistics.median(v):7.1f}, max {max(v):7.1f}")
    print("largest peak misses:")
    for x, e in sorted(zip(rows, errs), key=lambda z: -abs(z[1]))[:args.worst]:
        print(f"  {x['name']:16s} N=2^{x['n'].bit_length() - 1} Q={x['q']} P={x['p']}: model {x['model_peak'] / MB:.1f}, "
              f"measured {x['peak'] / MB:.1f} MB ({100 * e:+.1f}%)")


if __name__ == "__main__":
    main()
