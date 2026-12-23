"""Orbit's benchmarks for the joint placement, and one price for the plans of both placers.

Orbit (USENIX Security 2026, github.com/cmu-cryptosystems/Orbit) ships its networks as DaCapo-traced MLIR in the
earth dialect (mlirs_input/) and its profiled Lattigo latencies as JSON (cost_models/). This module reads both:

    program    each "earth.*" line of a ciphertext type is a term; plaintext constants are not terms
    trace      the joint placement's Trace: input, add (also negate), rotate, mul_plain, mul, square
    price      what Orbit's own estimator charges (latency_estimator.py, estimate_assign.py):
               an operation runs at its input level and costs <op>_single there when one operand is a
               plaintext, <op>_double when none is; a rotation costs its offset's NAF weight in rotations
               (latency_estimator / mlir2tdag: power-of-two keys); a rescale from level l costs
               rescale_single at level l - 1; a bootstrap costs the mean of the table over the levels it
               accepts, Lattigo having one bootstrap
    levels     Orbit counts 1 .. bootstrapLevelUpperBound, the trace 0 .. that - 1; a bootstrap takes its
               input at bootstrapLevelLowerBound (Orbit's resbts_cost) and returns at the upper bound

Orbit's output MLIR (mlirs_output/orbit/...) writes the level and scale of every value in its types, so its plan
is priced by the same rules (price_compiled) and the two placers are compared on one cost. Two rules apply to
both: running at a level costs at least what any lower level costs (the table is made non-decreasing, as Table
does for the oplatency table), and mod-switches and upscales are charged nothing; Orbit's are reported apart.
Orbit reports the same total without them ("No Modswitch/Upscale Cost", estimate_tdag.py).

The joint placement knows the scales Delta and Delta^2 only, so the comparison holds where the rescaling factor
equals the waterline scale: Orbit's --Sw 51 with these cost models.

    python -m fhe_rl.orbit_input <input.mlir> <cost.json> [--orbit <orbit_output.mlir>] [--steps N]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field

from .joint_dp import Trace, check, place

LINE = re.compile(r'^\s*%(\w+)\s*=\s*"earth\.(\w+)"\(([^)]*)\)(.*)$')
TYPE = re.compile(r'tensor<(\d+)x!earth\.(ci|pl)<(\d+)\s*\*\s*(\d+)>>')
NAME = re.compile(r'%(\w+)')
OFFSET = re.compile(r'offset\s*=\s*array<i64:\s*(-?\d+)>')
RETURN = re.compile(r'"func\.return"\(([^)]*)\)')
ARG = re.compile(r'%(arg\d+)\s*:\s*tensor<\d+x!earth\.ci')


def naf_weight(x: int, slots: int) -> int:
    """Nonzero digits of x in non-adjacent form, digits that are multiples of the slot count left out:
    the rotations by powers of two a rotation by x takes (Orbit's utils/rot_decompose.get_naf_weight)."""
    negative, x, count = x < 0, abs(x), 0
    for i in range(40):
        if x == 0:
            break
        z = (2 - (x & 3)) if x & 1 else 0
        x = (x - z) >> 1
        if z:
            value = -(z << i) if negative else z << i
            if value % slots:
                count += 1
    return count


class Costs:
    """Orbit's latency table (microseconds), by operation and trace level."""

    def __init__(self, path: str):
        data = json.load(open(path))
        self.top = int(data["bootstrapLevelUpperBound"])  # Orbit's level after a bootstrap
        self.entry = int(data["bootstrapLevelLowerBound"])  # Orbit's level a bootstrap takes its input at
        self.slots = int(data["polynomialDegree"]) // 2
        self.levels = self.top - 1  # trace levels 0 .. top - 1
        table = data["latencyTable"]

        def rising(values):
            out, highest = [], 0.0
            for v in values:
                highest = max(highest, float(v))
                out.append(highest)
            return out

        # JSON index i is Orbit's level i + 1, the trace's level i.
        self.op = {k.split(".")[1]: rising(v) for k, v in table.items() if not k.startswith("earth.rescale")
                   and not k.startswith("earth.bootstrap")}
        rescale = rising(table["earth.rescale_single"])  # index i: from Orbit's level i + 2
        self.by_level = {"rescale": [1e30] + rescale[:self.levels]}  # by the trace level it starts at
        accepted = table["earth.bootstrap_single"][self.entry:self.top]  # Orbit's levels entry + 1 .. top
        self.bootstrap = sum(accepted) / len(accepted)

    def of(self, op: str, plain: bool, weight: int = 1) -> list[float]:
        name = f"{op}_single" if plain or op in ("rotate", "negate") else f"{op}_double"
        return [weight * c for c in self.op[name][:self.levels + 1]]


@dataclass
class Op:
    name: str
    op: str
    operands: list[str]  # ciphertext operands
    plain: bool  # one operand is a plaintext
    ciphertexts: int
    offset: int = 0
    level: int | None = None  # Orbit's level of the result, when the types carry it
    operand_levels: list[int] = field(default_factory=list)


def parse(path: str, top: int | None = None) -> tuple[list[str], list[Op], list[str]]:
    """Inputs, ciphertext operations in order, outputs. With top, levels are read from the types: DaCapo
    writes the levels consumed, Orbit's level is top minus that."""
    inputs, ops, outputs, cipher = [], [], [], set()
    with open(path) as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                for a in ARG.findall(line):
                    if a not in cipher:
                        inputs.append(a)
                        cipher.add(a)
                r = RETURN.search(line)
                if r:
                    outputs += NAME.findall(r.group(1))
                continue
            name, op, args, rest = m.groups()
            types = TYPE.findall(line)
            result = types[-1]
            if result[1] != "ci":
                continue  # a plaintext constant
            names = NAME.findall(args)
            operand_types = types[:len(names)]
            operands = [n for n, t in zip(names, operand_types) if t[1] == "ci"]
            o = OFFSET.search(rest)
            ops.append(Op(name, op, operands, any(t[1] == "pl" for t in operand_types), int(result[0]),
                          int(o.group(1)) if o else 0,
                          top - int(result[3]) if top is not None else None,
                          [top - int(t[3]) for t in operand_types if t[1] == "ci"] if top is not None else []))
            cipher.add(name)
    return inputs, ops, outputs


def trace(path: str, costs: Costs) -> tuple[Trace, dict[int, list[float]], dict[int, str]]:
    """The joint placement's trace of an Orbit input program, its terms' costs by level, and term -> name."""
    inputs, ops, outputs = parse(path)
    ids = {n: i for i, n in enumerate(inputs)}
    order, kind, operands, term_cost = list(range(len(inputs))), {}, {}, {}
    zero = [0.0] * (costs.levels + 1)
    for i in order:
        kind[i], operands[i], term_cost[i] = "input", [], zero
    for o in ops:
        if o.ciphertexts != 1:
            raise ValueError(f"%{o.name} spans {o.ciphertexts} ciphertexts: the trace has one per term")
        t = len(ids)
        ids[o.name] = t
        args = [ids[a] for a in o.operands]
        if o.op in ("add", "negate"):
            k = "add"
        elif o.op == "mul":
            k = "mul_plain" if o.plain else "square" if len(set(args)) == 1 else "mul"
        elif o.op == "rotate":
            k = "rotate"
        else:
            raise ValueError(f"%{o.name}: operation {o.op} has no rule (an input program has no placement)")
        order.append(t)
        kind[t], operands[t] = k, list(dict.fromkeys(args))
        if o.op == "rotate":
            term_cost[t] = costs.of("rotate", True, naf_weight(o.offset, costs.slots))
        else:
            term_cost[t] = costs.of(o.op, o.plain)
    names = {t: n for n, t in ids.items()}
    tr = Trace(order, kind, operands, {ids[n] for n in outputs}, costs.levels, costs.entry - 1)
    return tr, term_cost, names


def price_compiled(path: str, costs: Costs) -> dict:
    """Orbit's compiled program priced by the rules above: each operation at the level of its operands as the
    types give it."""
    _, ops, _ = parse(path, costs.top)
    total, counts, apart = 0.0, {"bootstrap": 0, "rescale": 0}, 0.0
    for o in ops:
        at = min(o.operand_levels) - 1 if o.operand_levels else None  # trace level of the operands
        if o.op == "bootstrap":
            total += o.ciphertexts * costs.bootstrap
            counts["bootstrap"] += o.ciphertexts
        elif o.op == "rescale":
            total += o.ciphertexts * costs.by_level["rescale"][at]
            counts["rescale"] += o.ciphertexts
        elif o.op == "modswitch":
            apart += o.ciphertexts * costs.op["modswitch_single"][o.level - 1]
        elif o.op == "upscale":
            apart += o.ciphertexts * costs.op["upscale_single"][at]
        elif o.op == "rotate":
            total += costs.of("rotate", True, o.ciphertexts * naf_weight(o.offset, costs.slots))[at]
        elif o.op in ("add", "mul", "negate"):
            if at is None:
                continue  # constants only
            total += costs.of(o.op, o.plain, o.ciphertexts)[at]
        else:
            raise ValueError(f"%{o.name}: operation {o.op} has no price")
    return dict(total=total, apart=apart, **counts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("program", help="Orbit input MLIR (mlirs_input/)")
    ap.add_argument("costs", help="Orbit cost model JSON (cost_models/)")
    ap.add_argument("--orbit", help="Orbit's compiled MLIR of the same program, priced by the same rules")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--widest", type=int, default=256)
    ap.add_argument("--steps", type=int, default=0, help="subgradient steps that tighten the lower bound")
    args = ap.parse_args(argv)

    costs = Costs(args.costs)
    tr, term_cost, _ = trace(args.program, costs)
    # Seconds; mod-switch and upscale are in "apart", not in "total".
    print("program\tplacer\tterms\tbootstraps\trescales\ttotal_s\tlower_s\tproved\tsolve_s\tapart_s", flush=True)
    if args.orbit:
        p = price_compiled(args.orbit, costs)
        print(f"{args.program}\torbit\t{len(tr.order)}\t{p['bootstrap']}\t{p['rescale']}\t{p['total'] / 1e6:.6g}"
              f"\t\t\t\t{p['apart'] / 1e6:.6g}", flush=True)
    plan = place(tr, costs, math.inf, args.beam, args.widest, term_cost, args.steps)
    if plan is None:
        raise SystemExit(f"{args.program}: no plan within the beam")
    replayed = check(tr, plan, costs, term_cost)
    if not math.isclose(replayed, plan.cost, rel_tol=1e-9):
        raise SystemExit(f"{args.program}: the plan costs {replayed} replayed, {plan.cost} by the search")
    print(f"{args.program}\tjoint\t{len(tr.order)}\t{len(plan.bootstraps)}\t{len(plan.rescales)}\t{plan.cost / 1e6:.6g}"
          f"\t{plan.lower / 1e6:.6g}\t{plan.proved}\t{plan.seconds:.1f}\t0", flush=True)


if __name__ == "__main__":
    main()
