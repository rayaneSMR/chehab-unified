"""Per-step comparison of the unified model with the exact GPU-memory probes of HEonGPU programs
(the probe set of measure_unified_heongpu.sbatch: measure_expression_gpu_memory.py --probe_ops).

Setup: what each setup step adds to the pool (GPROBE setup lines) against the model's sizes of
the keys, encrypted inputs and encoded plaintexts.

Circuit: the statements of the generated circuit are grouped per operation of the export: an
operation's statement, with the copies and declarations just before it (the model counts the copy
of the operand into the result's buffer in the operation) and the rescale_inplace or
mod_drop_inplace the generator emits right after it (the export has no term for them). For each
operation:
  measured peak  the highest pool usage during the group (exact, from the pool's counters)
  measured work  that peak minus the usage before the group: what the operation adds while it runs
  model peak, model work  the same from the model's sweep (unified_memory.peak_memory(curve=...))
The differences are summarized per operation kind and parameter set, which points at the formula
to fix; --detail lists every operation of the programs given.

    python3 scripts/analyze_gpu_probes.py RL/fhe_rl/datasets/memory_validation/unified/heongpu/probe
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "RL" / "fhe_rl"))
from unified_memory import MB, WORD, HEonGPU, is_cipher_mul, load, peak_memory  # noqa: E402

COPY = re.compile(r"^(c\d+ = c\d+;|heongpu::Ciphertext<SCHEME> c\d+\(context\);)$")
# A method of HEonGPU, called directly or through the generated x op= y helper (<method>_aligned).
METHOD = re.compile(r"ops\.(\w+)\(|^(\w+_inplace)_aligned\(")
AFTER = {"rescale_inplace", "mod_drop_inplace"}


def expected(term: dict, by_id: dict) -> set[str]:
    """Methods of HEonGPU the generator calls for an operation of the export."""
    op = term["op"]
    plain = any(by_id[o]["type"] != "cipher" for o in term["operands"])
    return {
        "mul": {"multiply_plain_inplace"} if plain or not is_cipher_mul(term, by_id) else {"multiply_inplace"},
        "add": {"add_plain_inplace" if plain else "add_inplace"},
        # a - b into the buffer of b: negate_inplace(b), then add_inplace (gen_func_heongpu).
        "sub": {"sub_plain_inplace"} if plain else {"sub_inplace", "add_inplace"},
        "relin": {"relinearize_inplace"},
        "square": {"square_inplace", "multiply_inplace"},
        "rotate": {"rotate_rows_inplace"},
        "negate": {"negate_inplace"},
        "rescale": {"rescale_inplace"},
        "mod_switch": {"mod_drop_inplace"},
    }.get(op, {op})


def probes(log: str):
    setup, ops, end = [], [], None
    for line in log.splitlines():
        f = line.split(" ", 6)
        if line.startswith("GPROBE setup"):
            setup.append((f[2], int(f[3])))
        elif line.startswith("GPROBE op"):
            ops.append(dict(before=int(f[3]), after=int(f[4]), peak=int(f[5]), text=f[6].strip()))
        elif line.startswith("GPROBE end"):
            end = int(f[3])
    return setup, ops, end


def setup_steps(program: dict, prof: HEonGPU, r) -> dict[str, int]:
    """Words the model gives each setup step of the probes (GPROBE setup), by step name."""
    s = prof.setup(program, r)
    terms = program["terms"]
    n_in = len({t["label"] for t in terms if t["role"] == "input" and t["type"] == "cipher"})
    # Constants are encoded in the circuit function, after this step: only plaintext inputs count.
    n_plain = len({t["label"] for t in terms if t["role"] == "input" and t["type"] == "plain"})
    steps = {"context": s["context"], "secret_key": r.poly(r.q + r.p), "public_key": 2 * r.poly(r.q + r.p),
             "relin_key": s["relin_key"], "galois_keys": s["galois_keys"],
             "encoder_encryptor_ops": s["encoder_encryptor_ops"],
             "inputs": n_in * prof.input_words(r) + n_plain * r.plaintext()}
    if "bootstrap_matrices" in s:  # the steps of a bootstrapped program
        steps |= {"boot_matrices": s["bootstrap_matrices"], "boot_galois_keys": s["bootstrap_galois_keys"],
                  "boot_switch_keys": s["bootstrap_switch_keys"]}
    return steps


def group(statements: list[dict], terms: list[dict], by_id: dict):
    """[(term, [statements])] in export order, or an error string if they do not line up."""
    groups, prefix, j = [], [], 0
    for s in statements:
        text = s["text"]
        if COPY.match(text):
            prefix.append(s)
            continue
        if text.startswith("encryptedOutputs") or text.startswith("encodedOutputs"):
            continue  # outputs: compared with the end of the run
        m = METHOD.search(text)
        method = (m.group(1) or m.group(2)) if m else text
        if method == "negate_inplace" and j < len(terms) and terms[j]["op"] == "sub":
            prefix.append(s)  # the negation of a - b computed as (-b) + a
            continue
        if j < len(terms) and method in expected(terms[j], by_id):
            groups.append((terms[j], prefix + [s]))
            prefix, j = [], j + 1
        elif method in AFTER and groups:
            groups[-1][1].append(s)
        else:
            want = terms[j]["op"] if j < len(terms) else "nothing"
            return f"statement {text!r} where the export has {want} (operation {j})"
    if j != len(terms):
        return f"{len(terms) - j} operations of the export without a statement"
    return groups


def analyze(work: Path, detail: bool, rows: list):
    logs = sorted(work.glob("run_*.log"))
    if not logs or not (work / "program.json").exists():
        return
    setup, statements, end = probes(logs[0].read_text())
    if not statements:
        return
    program = load(work / "program.json")
    prof = HEonGPU()
    r = prof.ring(program)
    terms = program["terms"]
    by_id = {t["id"]: t for t in terms}
    ops = [t for t in terms if t["role"] == "op"]
    params = f"{r.log_n}/{r.q}/{r.p}"

    # Setup steps.
    model_step = setup_steps(program, prof, r)
    prev = 0
    line = []
    for step, value in setup:
        if step in model_step:
            line.append(f"{step} {(value - prev) / MB:+.1f}/{WORD * model_step[step] / MB:+.1f}")
        prev = value
    print(f"== {work.name} ({params}, {len(program['rotation_steps'])} rotation keys) setup measured/model MB: "
          + ", ".join(line))

    groups = group(statements, ops, by_id)
    if isinstance(groups, str):
        print(f"   circuit not compared: {groups}")
        return
    curve = []
    pk = peak_memory(program, prof, curve)
    for (term, sts), (tid, model_total, model_work) in zip(groups, curve):
        assert term["id"] == tid
        peak = max(x["peak"] for x in sts)
        work_ = peak - sts[0]["before"]
        kind = term["op"] + ("_plain" if any(by_id[o]["type"] != "cipher" for o in term["operands"]) else "")
        if any(COPY.match(x["text"]) for x in sts):
            kind += "+copy"
        rows.append(dict(params=params, kind=kind, d_peak=(peak - model_total) / MB, d_work=(work_ - model_work) / MB,
                         work=work_ / MB, model_work=model_work / MB))
        if detail:
            print(f"   {term['id']:>5} {kind:18s} peak {peak / MB:8.1f}/{model_total / MB:8.1f}  "
                  f"work {work_ / MB:7.1f}/{model_work / MB:7.1f} MB   " + " | ".join(x["text"][:60] for x in sts))
    measured_peak = max(x["peak"] for x in statements)
    print(f"   circuit peak measured {measured_peak / MB:.1f} MB, run peak {end / MB if end else float('nan'):.1f} MB, "
          f"model {pk.total / MB:.1f} MB (at term {pk.at_term})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", help="output directory of measure_expression_gpu_memory.py --probe_ops")
    parser.add_argument("--detail", action="store_true", help="every operation, measured/model")
    parser.add_argument("--csv", help="write the per-operation rows here")
    args = parser.parse_args()
    rows: list[dict] = []
    for work in sorted((p for p in Path(args.set).iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        analyze(work, args.detail, rows)
    if not rows:
        return
    print("\nper operation kind and parameters (logN/Q/P): measured - model, MB, median [min, max]")
    by = defaultdict(list)
    for x in rows:
        by[(x["kind"], x["params"])].append(x)
    for (kind, params), v in sorted(by.items()):
        dw, dp = [x["d_work"] for x in v], [x["d_peak"] for x in v]
        print(f"  {kind:18s} {params:8s} n {len(v):4d}  work {statistics.median(dw):+7.2f} [{min(dw):+7.2f}, {max(dw):+7.2f}]"
              f"  peak {statistics.median(dp):+7.2f} [{min(dp):+7.2f}, {max(dp):+7.2f}]"
              f"  (measured work median {statistics.median(x['work'] for x in v):.2f})")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
