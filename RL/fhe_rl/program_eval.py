"""Evaluate an exported program (chehab-program/1, written with --export-values) in float64, slot by
slot, as the encrypted program computes it without its noise.

Inputs fill the first slots of their ciphertext and leave the rest zero. Constants come from
<export>.values. Ops: add, sub, mul, square, negate, rotate (dest[i] = arg[(i + k) mod n],
ClearDataEval::rotate); rescale, relin, mod_switch, bootstrap leave the values unchanged. A bootstrap
listed in `sparse` runs on 2^s slots: its result is the fold of the input (slot i the sum of slots
i + j 2^s) repeated in every block, as Lattigo's sparse bootstrapping returns it.

    python -m fhe_rl.program_eval <export.json> --network <file from orion_export.py>

checks the program's outputs against the network file's "expected" outputs on its "image".
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def evaluate(export: dict, values_path: str, inputs: dict, sparse: dict | None = None, after_bootstrap=None):
    """Values of the output terms. inputs: label -> vector (put from slot 0). sparse: term -> log2 slots of
    its bootstrap. after_bootstrap(term, value) -> value, applied to each bootstrap's result."""
    n = int(export["slot_count"])
    sparse = sparse or {}
    terms = export["terms"]
    last_use = {}
    for k, t in enumerate(terms):
        for o in t.get("operands", []):
            last_use[int(o)] = k
    outputs = {int(t["id"]) for t in terms if "output" in t}
    raw = np.memmap(values_path, dtype=np.float32, mode="r") if values_path else None
    val = {}
    for k, t in enumerate(terms):
        i = int(t["id"])
        if t["role"] == "input":
            x = np.zeros(n)
            v = np.asarray(inputs[t["label"]], dtype=np.float64)
            x[:len(v)] = v
        elif t["role"] == "const":
            x = np.zeros(n)
            at = int(t["values_at"])
            for a, b in t["support"]:
                x[a:b] = raw[at:at + b - a]
                at += b - a
        else:
            op = t["op"]
            args = [val[int(o)] for o in t["operands"]]
            if op == "add":
                x = args[0] + args[1]
            elif op == "sub":
                x = args[0] - args[1]
            elif op == "mul":
                x = args[0] * args[1]
            elif op == "square":
                x = args[0] * args[0]
            elif op == "negate":
                x = -args[0]
            elif op == "rotate":
                x = np.roll(args[0], -int(t["steps"]))
            elif op in ("rescale", "relin", "mod_switch", "nop", "encrypt"):
                x = args[0]
            elif op == "bootstrap":
                x = args[0]
                if i in sparse:
                    b = 1 << sparse[i]
                    x = np.tile(x.reshape(n // b, b).sum(axis=0), n // b)
                if after_bootstrap is not None:
                    x = after_bootstrap(i, x)
            else:
                raise ValueError(f"term {i}: op {op} is not evaluated")
        val[i] = x
        for o in {int(o) for o in t.get("operands", [])}:
            if last_use.get(o) == k and o not in outputs:
                del val[o]
    return {i: val[i] for i in outputs}


def read_network_io(path: str):
    image = expected = None
    with open(path) as f:
        for line in f:
            if line.startswith("image "):
                image = np.array([float(v) for v in line.split()[1:]])
            elif line.startswith("expected "):
                expected = np.array([float(v) for v in line.split()[1:]])
    return image, expected


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    ap.add_argument("--network", required=True)
    args = ap.parse_args(argv)
    with open(args.export) as f:
        export = json.load(f)
    image, expected = read_network_io(args.network)
    labels = [t["label"] for t in export["terms"] if t["role"] == "input"]
    out = evaluate(export, args.export + ".values", {label: image for label in labels})
    for i, x in out.items():
        got = x[:len(expected)]
        print(f"output term {i}: max |program - expected| = {np.abs(got - expected).max():.3g} "
              f"(expected up to {np.abs(expected).max():.3g}); class {int(got.argmax())} vs {int(expected.argmax())}")
        print("  program :", np.array2string(got, precision=4))
        print("  expected:", np.array2string(expected, precision=4))


if __name__ == "__main__":
    main()
