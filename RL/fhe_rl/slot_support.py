"""Which slots of each ciphertext can be non-zero, and on how few slots it can be bootstrapped.

A bootstrap on 2^s of the n slots (Lattigo's sparse bootstrapping, run with Evaluate) first folds the
slots: slot i of the result is the sum of the input's slots i + j 2^s. It returns the input exactly when
no two slots that can be non-zero are congruent modulo 2^s; the least such s is the term's slot need.

The slots that can be non-zero (the support) are propagated over the program of a chehab-program/1
export, each set a Python integer whose bit i is slot i:
- an input: every slot (its layout is not in the export; any first layer limits it by its plaintexts);
- a constant: its non-zero slots ("support"; a vector shorter than n is zero beyond its end);
- add, sub: the union; mul: the intersection (a product is zero where a factor is); negate, rescale,
  relin, mod-switch, bootstrap: unchanged; rotate by k: slot j moves to j - k (dest[i] = arg[i + k],
  ClearDataEval::rotate).
The support over-approximates the non-zero slots (an actual value may still be zero), so a slot need
it gives is always safe.

    python -m fhe_rl.slot_support <export.json>
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter


def rotate(x: int, k: int, n: int, full: int) -> int:
    """Support after dest[i] = arg[(i + k) mod n]: bit j moves to bit j - k."""
    k %= n
    return ((x >> k) | (x << (n - k))) & full if k else x


def slot_need(x: int, n: int) -> int:
    """Least s such that the set bits of x are distinct modulo 2^s (log2 n when x is empty: unused)."""
    size = n
    while size > 1:
        half = size >> 1
        lo, hi = x & ((1 << half) - 1), x >> half
        if lo & hi:
            break
        x, size = lo | hi, half
    return int(math.log2(size))


def supports(export: dict) -> tuple[dict, int]:
    n = int(export["slot_count"])
    full = (1 << n) - 1
    support: dict[int, int] = {}
    for t in export["terms"]:
        i = int(t["id"])
        if t["role"] == "input":
            support[i] = full
        elif t["role"] == "const":
            x = 0
            for a, b in t["support"]:
                x |= ((1 << (b - a)) - 1) << a
            support[i] = x & full
        else:
            op, ops = t["op"], [support[int(o)] for o in t["operands"]]
            if op in ("add", "sub"):
                x = 0
                for y in ops:
                    x |= y
            elif op in ("mul", "square"):
                x = full
                for y in ops:
                    x &= y
            elif op == "rotate":
                x = rotate(ops[0], int(t["steps"]), n, full)
            else:  # negate, rescale, relin, mod_switch, bootstrap
                x = ops[0]
            support[i] = x
    return support, n


def replicate(x: int, s: int, n: int) -> int:
    """Support of a sparse bootstrap's result on 2^s slots: every slot congruent to a set bit."""
    block = (1 << (1 << s)) - 1
    folded = 0
    y = x
    while y:
        folded |= y & block
        y >>= 1 << s
    out = 0
    for j in range(n >> s):
        out |= folded << (j << s)
    return out


def ghosts(export: dict, support: dict, n: int, sparse: dict[int, int]) -> dict:
    """Slots that may differ from the program's when the result of term t is bootstrapped on 2^sparse[t]
    slots (t a bootstrap of the program or any term a placement bootstraps): there the result repeats the
    values in every block, where the program had zeros. They spread like supports, but through a product
    only where the other factor can be non-zero (in the changed program)."""
    full = (1 << n) - 1
    ghost: dict[int, int] = {}
    for t in export["terms"]:
        i = int(t["id"])
        if t["role"] != "op":
            ghost[i] = 0
            continue
        op, operands = t["op"], [int(o) for o in t["operands"]]
        g = [ghost[o] for o in operands]
        if op in ("add", "sub"):
            x = 0
            for y in g:
                x |= y
        elif op in ("mul", "square"):
            x = 0
            for k, o in enumerate(operands):
                others = full
                for m, p in enumerate(operands):
                    if m != k:
                        others &= support[p] | ghost[p]
                x |= g[k] & others
        elif op == "rotate":
            x = rotate(g[0], int(t["steps"]), n, full)
        else:  # negate, rescale, relin, mod_switch, bootstrap
            x = g[0]
        if i in sparse:
            x |= replicate(support[i] | x, sparse[i], n) & ~support[i]
        ghost[i] = x
    return ghost


def sparse_needs(export: dict, support: dict, n: int, bootstrapped) -> dict[int, int]:
    """The slots (log2) each bootstrapped term takes when all are sparse, in program order: each on the
    fewest its value allows once the earlier ones are sparse (their copies may reach it)."""
    position = {int(t["id"]): k for k, t in enumerate(export["terms"])}
    sparse: dict[int, int] = {}
    ghost = ghosts(export, support, n, sparse)
    for t in sorted(bootstrapped, key=position.__getitem__):
        sparse[t] = slot_need(support[t] | ghost[t], n)
        ghost = ghosts(export, support, n, sparse)
    return sparse


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    args = ap.parse_args(argv)
    with open(args.export) as f:
        export = json.load(f)
    support, n = supports(export)
    cipher = {int(t["id"]): t for t in export["terms"] if t["type"] == "cipher"}
    log_n = int(math.log2(n))
    need = {i: slot_need(support[i], n) for i in cipher}
    print(f"{args.export}: {n} slots, {len(cipher)} ciphertext terms")
    print("slot need (log2)\tterms\tlargest support among them")
    for s, count in sorted(Counter(need.values()).items()):
        top = max(bin(support[i]).count("1") for i in cipher if need[i] == s)
        print(f"{s}\t{count}\t{top}")
    boots = [t for t in cipher.values() if t.get("op") == "bootstrap"]
    print(f"bootstraps of the program ({len(boots)}): operand, non-zero slots, slot need, slots saved")
    for t in boots:
        o = int(t["operands"][0])
        print(f"  {o}\t{bin(support[o]).count('1')}\t{need[o]}\t2^{log_n} -> 2^{need[o]}")

    # All the program's bootstraps sparse, in order: each on the fewest slots its operand allows once the
    # earlier ones are sparse (their copies may reach it); then whether any copy reaches an output.
    sparse = sparse_needs(export, support, n, [int(t["id"]) for t in boots])
    ghost = ghosts(export, support, n, sparse)
    print("all sparse: bootstrap, slots (log2)", " ".join(f"{b}:{s}" for b, s in sparse.items()))
    for t in cipher.values():
        if "output" in t:
            i = int(t["id"])
            read = (1 << support[i].bit_length()) - 1  # up to the last slot the program can fill
            hit = ghost[i] & read
            print(f"output {t['output']} (term {i}): {bin(support[i]).count('1')} non-zero slots, "
                  f"{bin(ghost[i]).count('1')} changed, {bin(hit).count('1')} of them where it is read")


if __name__ == "__main__":
    main()
