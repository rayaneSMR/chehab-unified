"""Joint placement of bootstraps and rescales for a program's operation order.

The program is processed backwards. The state holds, for every term already read, the lowest level its
readers need it at, as a ciphertext of scale Delta (degree 1) and of scale Delta^2 (degree 2). Dropping
levels is free and no operation is cheaper at a higher level, so a term runs at exactly the level its
readers need and levels are not a decision. What is left to decide, per term, is the degree it is
computed at (one rescale then serves all its degree-1 readers) and whether it is bootstrapped.

A state dominates another when it costs no more and needs no more; needing a term at degree 1 and level
a is also no more than needing it at degree 2 and level a + 1 or above, at the price of one rescale. A
state's bound is its cost, the least work of the terms left, and the bootstraps that the worst single
path from the inputs requires. States beyond the beam are dropped and the least bound among them is
kept: the plan is optimal when it costs no more than that.

    python -m fhe_rl.joint_dp <export.json> ... [--latency latency.tsv]

Without a latency table the objective is lexicographic: bootstraps, then modular multiplications.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

from .bootstrap_dp import Program, depth, feasible, lazy, load, optimal

NONE = -1
PRODUCTS = ("mul", "square", "mul_plain")  # degree-1 operands, degree-2 result
KINDS = ("add", "rotate", "mul_plain", "mul", "square", "rescale")


class Work:
    """Modular multiplications of textbook RNS-CKKS (hybrid key switching), by kind and level."""

    def __init__(self, log_n: int, alpha: int, levels: int, terms: int):
        ntt = log_n / 2  # per coefficient of a limb
        self.by_level = {k: [] for k in KINDS}
        for level in range(levels + 1):
            q = level + 1
            digits, raised = math.ceil(q / alpha), q + alpha
            switch = (q * ntt + digits * (raised * ntt + alpha * raised) + 2 * digits * raised
                      + 2 * (alpha * ntt + alpha * q + q * ntt + q))
            costs = dict(add=0, rotate=switch, mul_plain=2 * q, mul=4 * q + switch, square=3 * q + switch,
                         rescale=2 * (q * ntt + level))
            for k in KINDS:
                self.by_level[k].append(costs[k])
        # More than all the other work of any plan, which makes the objective lexicographic.
        self.bootstrap = 1 + terms * (max(c[-1] for c in self.by_level.values()) + self.by_level["rescale"][-1])


class Table:
    """Measured latencies (benchmarks/memory_costs/oplatency): op, level, ms."""

    def __init__(self, path: str, levels: int):
        rows: dict[str, dict[int, float]] = {}
        with open(path) as f:
            next(f)
            for line in f:
                op, level, ms = line.split("\t")[:3]
                rows.setdefault(op, {})[int(level)] = float(ms)
        self.by_level = {}
        for k in KINDS:
            costs, highest = [], 0.0
            for level in range(levels + 1):
                # Dropping is free, so running at a level costs at least what any lower level does.
                highest = max(highest, rows[k].get(level, 0.0))
                costs.append(highest)
            self.by_level[k] = costs
        self.bootstrap = max(rows["bootstrap"].values())


@dataclass
class Trace:
    """The program without its rescales: what each term computes, not how its scale is managed."""
    order: list[int]
    kind: dict[int, str]
    operands: dict[int, list[int]]
    outputs: set[int]
    levels: int
    floor: int  # lowest level a bootstrap accepts


def trace(prog: Program) -> Trace:
    source: dict[int, int] = {}
    order, kind, operands = [], {}, {}
    for i in prog.order:
        op = prog.op[i]
        ops = [source[o] for o in prog.cipher_operands[i]]
        if op in ("rescale", "relin", "mod_switch"):
            source[i] = ops[0]
            continue
        source[i] = i
        order.append(i)
        kind[i] = kind_of(prog, i)
        operands[i] = list(dict.fromkeys(ops))
    return Trace(order, kind, operands, {source[o] for o in prog.outputs}, prog.l_eff, 0 if prog.heongpu else 1)


def kind_of(prog: Program, i: int) -> str:
    op = prog.op[i]
    if op in ("input", "encrypt"):
        return "input"
    if op == "mul":
        ops = prog.cipher_operands[i]
        return "mul_plain" if len(ops) < 2 else "square" if ops[0] == ops[1] else "mul"
    if op in ("square", "rotate"):
        return op
    if op in ("add", "sub", "negate"):
        return "add"
    raise ValueError(f"operation {op} has no rule")


def choices(kind: str, a: int, b: int, levels: int, floor: int):
    """The ways to serve readers needing degree 1 at level a and degree 2 at level b (NONE: no such
    reader): (bootstrapped, level of the rescale or NONE, degree, level the term runs at)."""
    if kind == "input":
        if b == NONE:
            yield False, NONE, 1, a
        return
    for boot in ((False, True) if a != NONE else (False,)):
        need = floor if boot else a
        if kind not in PRODUCTS and b == NONE:
            yield boot, NONE, 1, need
        if need == NONE:
            yield boot, NONE, 2, b
        elif max(need + 1, b) <= levels:
            yield boot, need + 1, 2, max(need + 1, b)


def operand_degree(kind: str, degree: int) -> int:
    return 1 if kind in PRODUCTS else degree


def dominates(cost_a, a, cost_b, b, rescale) -> bool:
    if cost_a > cost_b:
        return False
    for p, r in zip(a, b):
        if p is r or p == r:
            continue
        (x, y), (u, v) = p, r
        if y > v:
            return False
        if x > u:
            if x + 1 > v:
                return False
            cost_a += rescale[x + 1]
            if cost_a > cost_b:
                return False
    return True


def path_bootstraps(tr: Trace):
    """H[term][degree][level]: the fewest bootstraps on the worst single path from the inputs to the
    term, when it is needed at that degree and level."""
    H: dict[int, list] = {}
    for t in tr.order:
        kind, rows = tr.kind[t], [None]
        for degree in (1, 2):
            row = []
            for level in range(tr.levels + 1):
                a, b = (level, NONE) if degree == 1 else (NONE, level)
                best = math.inf
                for boot, _, d, at in choices(kind, a, b, tr.levels, tr.floor):
                    od = operand_degree(kind, d)
                    best = min(best, boot + max((H[o][od][at] for o in tr.operands[t]), default=0))
                row.append(best)
            rows.append(row + [0])  # index NONE
        H[t] = rows
    return H


@dataclass
class Plan:
    cost: float
    lower: float  # no plan costs less
    bootstraps: list[int]
    rescales: dict[int, int]  # term -> level it is rescaled at
    level: dict[int, int]
    degree: dict[int, int]
    max_states: int
    seconds: float

    @property
    def proved(self) -> bool:
        return self.cost <= self.lower * (1 + 1e-9)


def solve(tr: Trace, cost, bound: float = math.inf, beam: int = 64, H=None) -> Plan | None:
    """The cheapest plan found costing at most `bound`; None when the beam lost them all."""
    start = time.time()
    H = H or path_bootstraps(tr)
    by_level, boot_cost = cost.by_level, cost.bootstrap
    rescale = by_level["rescale"]
    n = len(tr.order)
    rest = [0.0] * (n + 1)  # least work of the terms before position p
    for p, t in enumerate(tr.order):
        kind = tr.kind[t]
        rest[p + 1] = rest[p] + (0 if kind == "input" else by_level[kind][1 if kind in PRODUCTS else 0])
    limit = bound * (1 + 1e-9)

    live: list[int] = sorted(tr.outputs)
    states = [(0.0, tuple((0, NONE) for _ in live))]
    steps, lower, widest = [], math.inf, 1
    for p in range(n - 1, -1, -1):
        t = tr.order[p]
        if t not in live:
            steps.append(None)  # nothing reads it
            continue
        kind, at_t = tr.kind[t], live.index(t)
        live = live[:at_t] + live[at_t + 1:]
        merged = [(live.index(o), o) for o in tr.operands[t] if o in live]
        new = [o for o in tr.operands[t] if o not in live]
        live = live + new
        tables = [H[o] for o in live]
        best: dict[tuple, tuple] = {}
        for parent, (spent, state) in enumerate(states):
            a, b = state[at_t]
            base = state[:at_t] + state[at_t + 1:]
            for choice in choices(kind, a, b, tr.levels, tr.floor):
                boot, rescaled, degree, level = choice
                total = spent
                if kind != "input":
                    total += by_level[kind][level]
                if rescaled != NONE:
                    total += rescale[rescaled]
                if boot:
                    total += boot_cost
                d1 = operand_degree(kind, degree) == 1
                need = (level, NONE) if d1 else (NONE, level)
                child = base
                if merged:
                    values = list(base)
                    for k, _ in merged:
                        x, y = values[k]
                        values[k] = (max(x, need[0]), max(y, need[1]))
                    child = tuple(values)
                child += (need,) * len(new)
                old = best.get(child)
                if old is None or total < old[0]:
                    best[child] = (total, parent, choice)
        ranked = []
        for child, (total, parent, choice) in best.items():
            paths = max((max(h[1][x], h[2][y]) for h, (x, y) in zip(tables, child)), default=0)
            f = total + rest[p] + (paths * boot_cost if paths else 0)
            if f <= limit and f < math.inf:
                ranked.append((f, total, child, parent, choice))
        ranked.sort(key=lambda r: (r[1], r[0]))
        kept = []
        for r in ranked:
            if not any(dominates(k[1], k[2], r[1], r[2], rescale) for k in kept):
                kept.append(r)
        if len(kept) > beam:
            kept.sort(key=lambda r: r[0])
            lower = min(lower, kept[beam][0])
            kept = kept[:beam]
        if not kept:
            return None
        widest = max(widest, len(kept))
        steps.append([(r[3], r[4]) for r in kept])
        states = [(r[1], r[2]) for r in kept]

    index = min(range(len(states)), key=lambda k: states[k][0])
    plan = Plan(states[index][0], min(lower, states[index][0]), [], {}, {}, {}, widest, 0.0)
    for p in range(n):  # the last step is the first term
        step = steps[n - 1 - p]
        if step is None:
            continue
        t = tr.order[p]
        index, (boot, rescaled, degree, level) = step[index]
        plan.level[t], plan.degree[t] = level, degree
        if rescaled != NONE:
            plan.rescales[t] = rescaled
        if boot:
            plan.bootstraps.append(t)
    plan.seconds = time.time() - start
    return plan


def check(tr: Trace, plan: Plan, cost) -> float:
    """Replay a plan forwards, as a program would run; returns its cost or raises."""
    have: dict[int, dict[int, int]] = {}  # term -> degree -> highest level it is available at
    total, boots = 0.0, set(plan.bootstraps)
    for t in tr.order:
        if t not in plan.level:
            continue
        kind, level, degree = tr.kind[t], plan.level[t], plan.degree[t]
        if kind == "input":
            have[t] = {1: tr.levels}
            continue
        for o in tr.operands[t]:
            if have[o].get(operand_degree(kind, degree), NONE) < level:
                raise ValueError(f"term {t} reads {o} at level {level}, degree {operand_degree(kind, degree)}: {have[o]}")
        if level < 0 or (degree == 2 and level < 1) or (kind in PRODUCTS and degree != 2):
            raise ValueError(f"term {t} runs at level {level}, degree {degree}")
        total += cost.by_level[kind][level]
        have[t] = {degree: level}
        if t in plan.rescales:
            r = plan.rescales[t]
            if degree != 2 or not 1 <= r <= level:
                raise ValueError(f"term {t} cannot be rescaled at level {r}")
            total += cost.by_level["rescale"][r]
            have[t][1] = r - 1
        if t in boots:
            if have[t].get(1, NONE) < tr.floor:
                raise ValueError(f"term {t} cannot be bootstrapped: {have[t]}")
            total += cost.bootstrap
            have[t][1] = tr.levels
    for o in tr.outputs:
        if have[o].get(1, NONE) < 0:
            raise ValueError(f"output {o} is not at scale Delta")
    return total


def as_compiled(prog: Program, bootstraps, cost) -> tuple[float, int]:
    """Cost and rescales of the program as the compiler emits it, with the given bootstraps."""
    level, total, rescales, chosen = {}, 0.0, 0, set(bootstraps)
    for i in prog.order:
        op = prog.op[i]
        if op in ("input", "encrypt"):
            level[i] = prog.l_eff
        else:
            at, d = min(level[o] for o in prog.cipher_operands[i]), depth(prog, i)
            if op not in ("rescale", "relin", "mod_switch"):
                total += cost.by_level[kind_of(prog, i)][at]
            if d and op != "mod_switch":
                total += cost.by_level["rescale"][at]
                rescales += 1
            level[i] = at - d
        if i in chosen:
            total += cost.bootstrap
            level[i] = prog.l_eff
    return total, rescales


def place(tr: Trace, cost, bound: float = math.inf, beam: int = 64, widest: int = 4096) -> Plan | None:
    """Widen the beam until the plan is proved optimal or the beam reaches `widest`."""
    H, best, lower = path_bootstraps(tr), None, 0.0
    while beam <= widest:
        plan = solve(tr, cost, best.cost if best else bound, beam, H)
        if plan is not None:
            lower = max(lower, plan.lower)
            if best is None or plan.cost <= best.cost:
                best = plan
            best.lower = max(best.lower, min(lower, best.cost))
            if best.proved:
                break
        beam *= 4
    return best


def main(argv=None):
    import json

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--latency", help="TSV of benchmarks/memory_costs/oplatency")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--widest", type=int, default=4096)
    args = ap.parse_args(argv)
    # work: everything but the bootstraps. total and lower: ms with a latency table, else only their order means something.
    print("program\tplacement\tbootstraps\trescales\twork\ttotal\tlower\tproved\tstates\tsolve_s")
    for path in args.programs:
        prog = load(path)
        with open(path) as f:
            params = json.load(f)["params"]
        tr = trace(prog)
        cost = (Table(args.latency, prog.l_eff) if args.latency
                else Work(params["log_n"], len(params["log_p"]), prog.l_eff, len(prog.order)))

        def row(name, total, boots, rescales, *extra):
            print("\t".join(map(str, (path, name, boots, rescales, f"{total - boots * cost.bootstrap:.6g}", f"{total:.6g}") + extra)), flush=True)

        bound = math.inf
        replay = lazy(prog)
        ok = feasible(prog, replay)
        plans = [("lazy", replay)] if ok else []
        plans.append(("optimal", optimal(prog, len(replay) if ok else None).bootstraps))
        for name, boots in plans:
            total, rescales = as_compiled(prog, boots, cost)
            bound = min(bound, total)
            row(name, total, len(boots), rescales)
        plan = place(tr, cost, bound, args.beam, args.widest)
        if plan is None:
            print(f"{path}\tjoint\tno plan within the bound and beam", flush=True)
            continue
        replayed = check(tr, plan, cost)
        if not math.isclose(replayed, plan.cost, rel_tol=1e-9):
            raise SystemExit(f"{path}: the plan costs {replayed} replayed, {plan.cost} by the search")
        row("joint", plan.cost, len(plan.bootstraps), len(plan.rescales), f"{plan.lower:.6g}", plan.proved,
            plan.max_states, f"{plan.seconds:.1f}")


if __name__ == "__main__":
    main()
