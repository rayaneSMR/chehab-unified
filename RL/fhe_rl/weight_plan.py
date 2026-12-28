"""The weights of a network under a RAM budget: which stay encoded, which are encoded just before use.

A weight is a plaintext vector the program multiplies or adds. Encoded at level l it takes (l + 1) N words,
and encoding it takes time. The compiler encodes all of them before the circuit, at the top level, and
keeps them until the end. This rewrites a generated Lattigo program so that

  * a weight is encoded at the level of the ciphertext it meets: the primes above it are never read, and
    the ones kept hold the same numbers, so the results are the same bit for bit;
  * within a budget on the peak RAM, some weights stay encoded during the whole circuit, as before, and
    each of the others is encoded into one reused buffer just before each of its uses.

Keeping weight k takes s_k = (l_k + 1) N words, l_k the highest level it is used at, and saves the time
e_k of encoding it at each of its uses. With M the peak of everything else (the peak-memory model, buffer
included), the best choice is the 0/1 knapsack

    maximise sum of e_k over the kept weights, subject to sum of s_k <= budget - M

which dynamic programming solves exactly (Bellman 1957), sizes being multiples of N words and weights of
the same size and saving being interchangeable. The program collects its garbage each time its memory is 1%
above the data it uses (debug.SetGCPercent(1), which the compiler writes), so the plan aims at the budget less
that 1%.

    python -m fhe_rl.weight_plan <export.json> <program.go> <latency.tsv> <out.go> [--budget 32GB]

Without a budget every weight is kept, at its own level. The latency table needs the "encode" rows of
benchmarks/memory_costs/oplatency. For a joint placement, <export.json> and <program.go> are those
joint_program writes (--export).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from collections import defaultdict

import numpy as np

from .unified_memory import MB, PROFILES, WORD, peak_memory, term_levels

GC_GROWTH = 1.01  # SetGCPercent(1) of the generated programs: memory over live data between collections
UNITS = {"KB": 1 / 1024, "MB": 1, "GB": 1024, "TB": 1024 * 1024}

HELPERS = '''
// encodeConstantAt is constant k encoded at this level.
func encodeConstantAt(params hefloat.Parameters, encoder *hefloat.Encoder, k, level int) *rlwe.Plaintext {
	pt := hefloat.NewPlaintext(params, level)
	encodeConstantInto(params, encoder, k, pt)
	return pt
}

// onDemand is constant k encoded at this level for the next operation, in a buffer that the next call reuses.
func onDemand(params hefloat.Parameters, encoder *hefloat.Encoder, k, level int) *rlwe.Plaintext {
	if demandBuffer == nil { demandBuffer = hefloat.NewPlaintext(params, %d) }
	demandBuffer.Resize(0, level)
	encodeConstantInto(params, encoder, k, demandBuffer)
	return demandBuffer
}

var demandBuffer *rlwe.Plaintext
'''


def megabytes(text: str) -> float:
    m = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]B)\s*", text, re.I)
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r}: a budget is a size, such as 32GB")
    return float(m.group(1)) * UNITS[m.group(2).upper()]


def encode_times(path: str, levels: int) -> list[float]:
    """Milliseconds to encode a plaintext at each level."""
    found = {}
    with open(path) as f:
        next(f)
        for line in f:
            op, level, ms = line.split("\t")[:3]
            if op == "encode":
                found[int(level)] = float(ms)
    if not found:
        raise SystemExit(f"{path}: no encode rows; measure it again with benchmarks/memory_costs/oplatency")
    # A plaintext at a level holds the one of any lower level, so it costs at least as much.
    return [max(found[k] for k in range(level + 1)) for level in range(levels + 1)]


def uses(program: dict, levels: dict[int, int]) -> dict[int, list[tuple[int, int]]]:
    """(term, level) of each use of each stored constant."""
    by_id = {t["id"]: t for t in program["terms"]}
    found: dict[int, list] = {t["id"]: [] for t in program["terms"] if t["role"] == "const" and not t["scalar"]}
    for t in program["terms"]:
        if t["role"] != "op":
            continue
        ciphers = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
        for o in t["operands"]:
            if o in found:
                at = t["level"] if "level" in t else min(levels[c] for c in ciphers)
                found[o].append((t["id"], at))
    return found


def knapsack(classes: dict[tuple[int, float], int], capacity: int) -> dict[tuple[int, float], int]:
    """How many items of each class (size, value) to take: greatest total value within the capacity."""
    capacity = min(capacity, sum(size * n for (size, _), n in classes.items()))
    items = []  # 1, 2, 4, ... of a class at once, and the rest: every count up to n is a sum of them
    for (size, value), n in classes.items():
        k = 1
        while n > 0:
            take = min(k, n)
            if size * take <= capacity:
                items.append((size * take, value * take, (size, value), take))
            n -= take
            k *= 2
    best = np.zeros(capacity + 1)
    taken = np.zeros((len(items), capacity + 1), dtype=bool)
    for i, (size, value, _, _) in enumerate(items):
        with_it = best[:capacity + 1 - size] + value
        better = with_it > best[size:]
        taken[i, size:] = better
        best[size:] = np.where(better, with_it, best[size:])
    counts = dict.fromkeys(classes, 0)
    left = capacity
    for i in range(len(items) - 1, -1, -1):
        if taken[i, left]:
            size, _, group, take = items[i]
            counts[group] += take
            left -= size
    return counts


def plan(program: dict, encode: list[float], budget_mb: float | None = None) -> dict:
    """The weights to keep: {"kept": {constant: level}, "buffer": level or None, "uses", "added_ms",
    "peak_mb", "fits", "price"}, the peak being that of the program following the plan and the price the
    milliseconds that room for one more polynomial would save."""
    profile = PROFILES[program["backend"]]()
    ring = profile.ring(program)
    use = uses(program, term_levels(program, ring, profile))
    highest = {k: max(level for _, level in u) for k, u in use.items() if u}
    saved = {k: round(sum(encode[level] for _, level in use[k]), 9) for k in highest}

    def outcome(kept):
        rest = [highest[k] for k in highest if k not in kept]
        weights = {"kept": {k: highest[k] for k in kept}, "buffer": max(rest) if rest else None}
        curve: list = []
        peak = peak_memory(program | {"weights": weights}, profile, curve)
        circuit = max(total for _, total, _ in curve)
        return weights | {"uses": use, "added_ms": sum(saved[k] for k in highest if k not in kept),
                          "peak_mb": peak.total / MB}, circuit

    everything, _ = outcome(set(highest))
    live_mb = None if budget_mb is None else budget_mb / GC_GROWTH
    if live_mb is None or everything["peak_mb"] <= live_mb:
        return everything | {"fits": True, "price": 0.0}
    nothing, circuit = outcome(set())
    room = int((live_mb * MB - circuit) // (WORD * ring.n))  # in polynomials
    if nothing["peak_mb"] > live_mb or room < 0:
        return nothing | {"fits": False, "price": max(saved[k] / (highest[k] + 1) for k in highest)}
    groups = defaultdict(list)
    for k in highest:  # program order within a class
        groups[highest[k] + 1, saved[k]].append(k)
    counts = knapsack({g: len(ks) for g, ks in groups.items()}, room)
    chosen, _ = outcome({k for g, n in counts.items() for k in groups[g][:n]})
    # What one more polynomial of room would save, at the best of the weights left out.
    chosen["price"] = max((value / size for (size, value), n in counts.items() if n < len(groups[size, value])), default=0.0)
    if chosen["peak_mb"] > live_mb:
        raise AssertionError("the plan exceeds its budget")
    return chosen | {"fits": True}


def priced(cost, encode: list[float], price: float):
    """The cost model with the weights in it: a product by a plaintext also pays the cheaper of encoding the
    weight and of the room to keep it, at a price per polynomial."""
    with_weights = copy.copy(cost)
    with_weights.by_level = dict(cost.by_level)
    with_weights.by_level["mul_plain"] = [ms + min(encode[level], price * (level + 1))
                                          for level, ms in enumerate(cost.by_level["mul_plain"])]
    return with_weights


def rewrite(text: str, chosen: dict) -> str:
    """The Go program following the plan."""
    entry = {int(k): int(e) for k, e in re.findall(r"^\tp(\d+) = encodeConstant\(params, encoder, (\d+)\)$", text, re.M)}
    if not entry:
        raise SystemExit("the program does not read its constants from a file (dnn_tensor runner, --network)")
    kept, at = chosen["kept"], {}
    for k, found in chosen["uses"].items():
        for term, level in found:
            if k not in kept:
                at.setdefault(term, {})[k] = level

    def encoded(m):
        k = int(m.group(1))
        return f"\tp{k} = encodeConstantAt(params, encoder, {entry[k]}, {kept[k]})\n" if k in kept else ""

    text = re.sub(r"^\tp(\d+) = encodeConstant\(params, encoder, \d+\)\n", encoded, text, flags=re.M)
    text = re.sub(r"^\tp(\d+) \*rlwe\.Plaintext\n",
                  lambda m: m.group(0) if int(m.group(1)) in kept or int(m.group(1)) not in entry else "", text, flags=re.M)
    start = text.index("\n\t// FHE Operations\n")
    end = text.index("\n}\n", start)
    pieces = re.split(r"(?m)^\t// term (\d+)\n", text[start:end])
    body, missed = [pieces[0]], set((t, k) for t, ks in at.items() for k in ks)
    for term, code in zip(map(int, pieces[1::2]), pieces[2::2]):
        for k, level in at.get(term, {}).items():
            code, n = re.subn(rf"\bp{k}\b", f"onDemand(params, encoder, {entry[k]}, {level})", code)
            if n:
                missed.discard((term, k))
        body.append(f"\t// term {term}\n{code}")
    if missed:
        raise ValueError(f"no code for the use of constants at {sorted(missed)[:5]}")
    function = text.rindex("\nfunc ", 0, start)
    helpers = HELPERS % (chosen["buffer"] if chosen["buffer"] is not None else 0)
    return text[:function] + "\n" + helpers + text[function:start] + "".join(body) + text[end:]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    ap.add_argument("program")
    ap.add_argument("latency")
    ap.add_argument("out")
    ap.add_argument("--budget", type=megabytes, help="peak RAM of the process, such as 32GB (default: none)")
    args = ap.parse_args(argv)
    with open(args.export) as f:
        program = json.load(f)
    before = peak_memory(program).total / MB
    chosen = plan(program, encode_times(args.latency, len(program["params"]["log_q"]) - 1), args.budget)
    if not chosen["fits"]:
        raise SystemExit(f"{args.export}: needs a budget of {GC_GROWTH * chosen['peak_mb']:.0f} MB with no weight kept")
    with open(args.program) as f:
        text = f.read()
    with open(args.out, "w", newline="\n") as f:
        f.write(rewrite(text, chosen))
    total = len([u for u in chosen["uses"].values() if u])
    print(f"{args.out}: {len(chosen['kept'])} of {total} weights kept, peak {chosen['peak_mb']:.0f} MB "
          f"(all kept at the top level: {before:.0f}), {chosen['added_ms'] / 1e3:.1f} s of encoding in the circuit")


if __name__ == "__main__":
    main()
