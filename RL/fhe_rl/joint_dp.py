"""Joint placement of bootstraps and rescales for a program's operation order.

The program is processed backwards. The state holds, for every term already read, the lowest level its
readers need it at, as a ciphertext of scale Delta (degree 1) and of scale Delta^2 (degree 2). Dropping
levels is free and no operation is cheaper at a higher level, so a term runs at exactly the level its
readers need and levels are not a decision. What is left to decide, per term, is the degree it is
computed at (one rescale then serves all its degree-1 readers) and whether it is bootstrapped.

A state dominates another when it costs no more and needs no more; needing a term at degree 1 and level
a is also no more than needing it at degree 2 and level a + 1 or above, at the price of one rescale.

A state's bound is its cost plus the cost-to-go of what it needs (CostToGo): the least cost of computing
a term when each of its readers pays a share of it and may have it computed for itself alone. The bound
never overestimates and never decreases along a plan. States beyond the beam are dropped and the least
bound among them is kept: the plan is optimal when it costs no more than that.

    python -m fhe_rl.joint_dp <export.json> ... [--latency latency.tsv]

Without a latency table the objective is lexicographic: bootstraps, then modular multiplications.
"""
from __future__ import annotations

import argparse
import math
import time
from array import array
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .bootstrap_dp import Program, depth, feasible, lazy, load, optimal

NONE = -1
PRODUCTS = ("mul", "square", "mul_plain")  # degree-1 operands, degree-2 result
KINDS = ("add", "rotate", "mul_plain", "mul", "square", "rescale")


class Work:
    """Modular multiplications of textbook RNS-CKKS (hybrid key switching), by kind and level."""

    @staticmethod
    def switch_parts(log_n: int, alpha: int, level: int) -> dict[str, float]:
        """A key switch at this level, part by part: the INTT of the switched polynomial, its
        decomposition (ModUp of each digit to Q+P, NTT), the inner product with the key, and the
        ModDown of the two results."""
        ntt, q = log_n / 2, level + 1  # ntt: per coefficient of a limb
        digits, raised = math.ceil(q / alpha), q + alpha
        return dict(intt=q * ntt, decompose=digits * (raised * ntt + alpha * raised), inner=2 * digits * raised,
                    mod_down=2 * (alpha * ntt + alpha * q + q * ntt + q))

    def __init__(self, log_n: int, alpha: int, levels: int, terms: int):
        ntt = log_n / 2  # per coefficient of a limb
        self.by_level = {k: [] for k in KINDS}
        for level in range(levels + 1):
            q = level + 1
            switch = sum(self.switch_parts(log_n, alpha, level).values())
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
        # Rotations of one source share its decomposition (the generator's hoisting).
        self.hoisted = {k: [rows[k].get(level, 0.0) for level in range(levels + 1)]
                        for k in ("rotate_hoisted", "decompose")}


@dataclass
class Trace:
    """The program without its rescales: what each term computes, not how its scale is managed."""
    order: list[int]
    kind: dict[int, str]
    operands: dict[int, list[int]]
    outputs: set[int]
    levels: int
    floor: int  # lowest level a bootstrap accepts: 0 on both libraries when q0 / scale >= 256 (measured)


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
    return Trace(order, kind, operands, {source[o] for o in prog.outputs}, prog.l_eff, 0)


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


def boot_price(cost, t: int) -> float:
    """What bootstrapping the result of term t costs: the cost model's bootstrap, or the sparse one of
    the slots t needs when the model has them (sparse_prices)."""
    by_term = getattr(cost, "boot_by_term", None)
    return by_term.get(t, cost.bootstrap) if by_term else cost.bootstrap


def sparse_prices(export: dict, cost, measured: str, floor: float | None = None):
    """Bootstrap price of each term when it is bootstrapped on the fewest slots it allows
    (slot_support.slot_need): the cost model's bootstrap times the measured time of a bootstrap on the
    fastest allowed count of at least that many slots, over the measured time on all of them
    (benchmarks/memory_costs/btpprecision, same job and parameters). A count is allowed when its worst
    measured precision (min_prec, bits) is at least `floor`; all the slots are always allowed, being the
    bootstrap the program has without this. Also the price and the precision by slots needed."""
    from .slot_support import slot_need, supports

    ms, bits = {}, {}
    with open(measured) as f:
        header = next(f).rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            if row["variant"] == "default" or row["variant"].startswith("slots"):
                k = int(row["log_slots"])
                ms[k], bits[k] = float(row["ms"]), float(row["min_prec"])
    support, n = supports(export)
    full = int(math.log2(n))
    if full not in ms:
        raise ValueError(f"{measured}: no bootstrap on all the {n} slots")
    if floor is not None and bits[full] < floor:
        print(f"note: the bootstrap on all the slots gives {bits[full]} bits, below the floor of {floor}")
    allowed = [k for k in ms if k == full or floor is None or bits[k] >= floor]
    # A bootstrap on any allowed 2^k >= 2^need slots is exact: the fastest of them prices the need.
    pick = {need: min((k for k in allowed if k >= need), key=lambda k: (ms[k], -k)) for need in range(full + 1)}
    by_need = {need: cost.bootstrap * ms[k] / ms[full] for need, k in pick.items()}
    bits_by_need = {need: bits[k] for need, k in pick.items()}
    return {t: by_need[slot_need(x, n)] for t, x in support.items()}, by_need, bits_by_need


def term_costs(tr: Trace, cost) -> dict[int, list[float]]:
    """Cost of each term at each level. Each of the k > 1 rotations of a source pays 1/k of its one
    decomposition, which is exact when they run at one level and in a row."""
    hoisted = getattr(cost, "hoisted", None)
    rotations = Counter(tr.operands[t][0] for t in tr.order if tr.kind[t] == "rotate")
    costs = {}
    for t in tr.order:
        kind = tr.kind[t]
        if kind == "input":
            costs[t] = [0.0] * (tr.levels + 1)
        elif kind == "rotate" and hoisted and rotations[tr.operands[t][0]] > 1:
            k = rotations[tr.operands[t][0]]
            each = [h + d / k for h, d in zip(hoisted["rotate_hoisted"], hoisted["decompose"])]
            costs[t] = [max(each[:level + 1]) for level in range(tr.levels + 1)]
        else:
            costs[t] = cost.by_level[kind]
    return costs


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


FAR = 1e30  # cost of what cannot be done


class CostToGo:
    """V[t][a, b]: least cost of computing term t, needed at degree 1 and level a - 1 and at degree 2 and
    level b - 1 (0: not needed), when each edge to an operand o carries a share w of o's own V, the
    shares of o's readers summing to 1.

    It never exceeds the true cost: V does not decrease with a need, so the one version of o that serves
    all its readers costs at least each reader's share of the version that reader needs."""

    def __init__(self, tr: Trace, cost, costs, share=None):
        n = tr.levels + 2
        self.n = n
        live = set(tr.outputs)
        for t in reversed(tr.order):
            if t in live:
                live.update(tr.operands[t])
        self.order = [t for t in tr.order if t in live]
        if share is None:
            readers = Counter(o for t in self.order for o in tr.operands[t])
            readers.update(tr.outputs)
            share = {(t, o): 1 / readers[o] for t in self.order for o in tr.operands[t]}
            share.update({(None, o): 1 / readers[o] for o in tr.outputs})
        self.share = share
        rescale = np.array([FAR] + [float(x) for x in cost.by_level["rescale"][1:]] + [FAR])  # by level
        a, b = np.arange(n)[:, None] - 1, np.arange(n)[None, :] - 1
        run = np.minimum(np.maximum(a + 1, b), n - 1)  # n - 1: above the top level
        both = np.where((a >= 0) & (b >= 0), rescale[np.minimum(a + 1, n - 1)], 0.0)
        self.V = {}
        for t in self.order:
            kind = tr.kind[t]
            if kind == "input":
                V = np.full((n, n), FAR)
                V[:, 0] = 0.0
                self.V[t] = V
                continue
            own = np.asarray(costs[t], float)
            one, two = np.full(n, FAR), np.full(n, FAR)  # cost of running at degree 1 and 2, by level
            two[:-1] = own
            if kind not in PRODUCTS:
                one[:-1] = own
            for o in tr.operands[t]:
                w, U = share[t, o], self.V[o]
                if kind in PRODUCTS:
                    two[:-1] += w * U[1:, 0]
                else:
                    one[:-1] += w * U[1:, 0]
                    two[:-1] += w * U[0, 1:]
            V = both + two[run]  # computed at degree 2, rescaled when needed at degree 1 as well
            alone = rescale + two
            alone[:-1] = np.minimum(alone[1:], one[:-1])  # index: level needed at degree 1
            V[1:, 0] = alone[:-1]
            V[0, 1:] = two[:-1]
            V[0, 0] = 0.0
            V[1:, :] = np.minimum(V[1:, :], boot_price(cost, t) + V[tr.floor + 1, :])
            self.V[t] = np.minimum(V, FAR)

    def root(self, tr: Trace) -> float:
        return sum(self.share[None, o] * self.V[o][1, 0] for o in tr.outputs)

    def slopes(self, tr: Trace, cost, costs) -> dict:
        """How the bound grows with each share: the V of the operand at what the reader needs of it in the
        relaxed optimum, averaged over the copies of the reader (their weights sum to 1)."""
        copies = {t: {} for t in self.order}
        slope = {}
        for o in tr.outputs:
            copies[o][1, 0] = self.share[None, o]
            slope[None, o] = float(self.V[o][1, 0])
        rescale = cost.by_level["rescale"]
        for t in reversed(self.order):
            kind, operands = tr.kind[t], tr.operands[t]
            if kind == "input":
                continue
            total = dict.fromkeys(operands, 0.0)
            for (a, b), weight in copies[t].items():
                best, need = math.inf, None
                for boot, rescaled, degree, level in choices(kind, a - 1, b - 1, tr.levels, tr.floor):
                    if degree == 2 and level < 1:
                        continue
                    code = (level + 1, 0) if operand_degree(kind, degree) == 1 else (0, level + 1)
                    price = (costs[t][level] + (rescale[rescaled] if rescaled != NONE else 0.0)
                             + (boot_price(cost, t) if boot else 0.0)
                             + sum(self.share[t, o] * self.V[o][code] for o in operands))
                    if price < best:
                        best, need = price, code
                for o in operands:
                    copies[o][need] = copies[o].get(need, 0.0) + self.share[t, o] * weight
                    total[o] += weight * float(self.V[o][need])
            for o in operands:
                slope[t, o] = total[o]
        return slope

    def ascend(self, tr: Trace, cost, costs, steps: int, first: int = 1) -> "CostToGo":
        """The best bound of subgradient steps first .. first + steps - 1 on the shares: entropic mirror
        ascent on each term's simplex of reader shares (Beck & Teboulle 2003), step sqrt(2 ln m) / (G sqrt(k))
        for m readers whose slopes spread over G (the update ignores a constant added to the slopes)."""
        edges: dict[int, list] = {}
        for reader, o in self.share:
            edges.setdefault(o, []).append((reader, o))
        best = current = self
        for k in range(first, first + steps):
            slope, share = current.slopes(tr, cost, costs), dict(current.share)
            for group in edges.values():
                top, low = max(slope[e] for e in group), min(slope[e] for e in group)
                if len(group) < 2 or top - low <= 1e-12 * top:
                    continue
                eta = math.sqrt(2 * math.log(len(group))) / ((top - low) * math.sqrt(k))
                weights = [max(share[e], 1e-300) * math.exp(eta * (slope[e] - top)) for e in group]
                whole = sum(weights)
                share.update((e, w / whole) for e, w in zip(group, weights))
            current = CostToGo(tr, cost, costs, share)
            if current.root(tr) > best.root(tr):
                best = current
        return best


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


def solve(tr: Trace, cost, bound: float = math.inf, beam: int = 16, go: CostToGo | None = None,
          costs=None) -> Plan | None:
    """The cheapest plan found costing at most `bound`; None when the beam lost them all.

    A need (degree-1 level a, degree-2 level b) is coded a + 1 + (b + 1) n, 0 when there is none; a state
    is the array of the needs of the live terms (two bytes each), each term in its own slot."""
    start = time.time()
    costs = costs or term_costs(tr, cost)
    go = go or CostToGo(tr, cost, costs)
    n, order, share = go.n, go.order, go.share
    rescale = cost.by_level["rescale"]
    value = {t: [float(go.V[t][c % n, c // n]) for c in range(n * n)] for t in order}
    if n * n > 1 << 16:
        raise ValueError(f"{tr.levels} levels: a need must fit in two bytes")
    merge = [[max(x % n, y % n) + max(x // n, y // n) * n for x in range(n * n)] for y in range(n * n)]
    # extra[p][r]: what it costs a state needing p to be no worse than one needing r, None if it is worse.
    extra = [[None] * (n * n) for _ in range(n * n)]
    for p in range(n * n):
        for r in range(n * n):
            (x, y), (u, v) = (p % n - 1, p // n - 1), (r % n - 1, r // n - 1)
            if y <= v and x <= u:
                extra[p][r] = 0.0
            elif y <= v and x + 1 <= v:
                extra[p][r] = rescale[x + 1]
    limit = bound * (1 + 1e-9) if bound < FAR else FAR

    slot = {}  # term -> position in the state
    paid = {}  # term -> share of its cost-to-go already counted
    alive, peak = set(tr.outputs), len(tr.outputs)  # how many slots are needed
    for t in reversed(order):
        alive.discard(t)
        alive.update(tr.operands[t])
        peak = max(peak, len(alive) + 1)
    free = list(range(peak))[::-1]
    root = array("H", bytes(2 * peak))
    for o in sorted(tr.outputs):
        slot[o] = free.pop()
        paid[o] = share[None, o]
        root[slot[o]] = 1
    states = [(go.root(tr), 0.0, root)]  # bound, cost, needs
    steps, lower, widest = [], math.inf, 1
    if states[0][0] > limit:
        return None
    for t in reversed(order):
        kind, own, at, V = tr.kind[t], costs[t], slot.pop(t), value[t]
        boot_cost = boot_price(cost, t)
        before = paid.pop(t)  # 1 but for rounding
        free.append(at)
        operands = []
        for o in tr.operands[t]:
            if o not in slot:
                slot[o] = free.pop()
                paid[o] = 0.0
            operands.append((slot[o], value[o], paid[o], paid[o] + share[t, o]))
            paid[o] += share[t, o]
        best: dict[bytes, tuple] = {}  # needs as bytes -> (bound, cost, needs, parent, choice)
        options: dict[int, list] = {}
        for parent, (f, spent, state) in enumerate(states):
            code = state[at]
            if code not in options:
                options[code] = []
                for choice in choices(kind, code % n - 1, code // n - 1, tr.levels, tr.floor):
                    boot, rescaled, degree, level = choice
                    if degree == 2 and level < 1:
                        continue
                    price = (own[level] + (rescale[rescaled] if rescaled != NONE else 0.0)
                             + (boot_cost if boot else 0.0))
                    need = level + 1 if operand_degree(kind, degree) == 1 else (level + 1) * n
                    options[code].append((price, need, choice))
            base = f - before * V[code]
            for price, need, choice in options[code]:
                g, child = base + price, array("H", state)
                child[at] = 0
                for where, U, old, new in operands:
                    have = child[where]
                    both = merge[need][have]
                    g += new * U[both] - (old * U[have] if old else 0.0)
                    child[where] = both
                if g > limit:
                    continue
                total, key = spent + price, child.tobytes()
                known = best.get(key)
                if known is None or total < known[1]:
                    best[key] = (g, total, child, parent, choice)
        ranked = sorted(best.values(), key=lambda r: r[1])
        if len(ranked) > 1:
            needs = np.frombuffer(b"".join(r[2].tobytes() for r in ranked), np.uint16).reshape(len(ranked), peak)
            varying = np.flatnonzero((needs != needs[0]).any(axis=0))
            needs = needs[:, varying].tolist()
            kept = []
            for k, r in enumerate(ranked):
                for q in kept:
                    total = ranked[q][1]
                    for x, y in zip(needs[q], needs[k]):
                        if x != y:
                            e = extra[x][y]
                            if e is None:
                                break
                            total += e
                            if total > r[1]:
                                break
                    else:
                        break  # q is no worse than k
                else:
                    kept.append(k)
            ranked = [ranked[k] for k in kept]
        if len(ranked) > beam:
            ranked.sort(key=lambda r: r[0])
            lower = min(lower, ranked[beam][0])
            ranked = ranked[:beam]
        if not ranked:
            return None
        widest = max(widest, len(ranked))
        steps.append([(r[3], r[4]) for r in ranked])
        states = [r[:3] for r in ranked]

    index = min(range(len(states)), key=lambda k: states[k][1])
    plan = Plan(states[index][1], min(lower, states[index][1]), [], {}, {}, {}, widest, 0.0)
    for t, step in zip(order, reversed(steps)):
        index, (boot, rescaled, degree, level) = step[index]
        plan.level[t], plan.degree[t] = level, degree
        if rescaled != NONE:
            plan.rescales[t] = rescaled
        if boot:
            plan.bootstraps.append(t)
    plan.seconds = time.time() - start
    return plan


def check(tr: Trace, plan: Plan, cost, costs=None) -> float:
    """Replay a plan forwards, as a program would run; returns its cost or raises."""
    have: dict[int, dict[int, int]] = {}  # term -> degree -> highest level it is available at
    costs = costs or term_costs(tr, cost)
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
        total += costs[t][level]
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
            total += boot_price(cost, t)
            have[t][1] = tr.levels
    for o in tr.outputs:
        if have[o].get(1, NONE) < 0:
            raise ValueError(f"output {o} is not at scale Delta")
    return total


def as_compiled(prog: Program, bootstraps, cost, costs) -> tuple[float, int]:
    """Cost and rescales of the program as the compiler emits it, with the given bootstraps."""
    level, total, rescales, chosen = {}, 0.0, 0, set(bootstraps)
    for i in prog.order:
        op = prog.op[i]
        if op in ("input", "encrypt"):
            level[i] = prog.l_eff
        else:
            at, d = min(level[o] for o in prog.cipher_operands[i]), depth(prog, i)
            if op not in ("rescale", "relin", "mod_switch"):
                total += costs[i][at]
            if d and op != "mod_switch":
                total += cost.by_level["rescale"][at]
                rescales += 1
            level[i] = at - d
        if i in chosen:
            total += boot_price(cost, i)
            level[i] = prog.l_eff
    return total, rescales


def place(tr: Trace, cost, bound: float = math.inf, beam: int = 16, widest: int = 1024, costs=None,
          steps: int = 256) -> Plan | None:
    """Widen the beam until the plan is proved optimal or the beam reaches `widest`. While it is not proved
    and fewer than `steps` steps tighten the bound, double them (1, 2, 4, ...) and search again: the steps
    taken are then less than twice those the proof needed."""
    costs = costs or term_costs(tr, cost)
    start, go, best, done = time.time(), CostToGo(tr, cost, costs), None, 0
    lower = go.root(tr)
    while True:
        lower = max(lower, go.root(tr))  # every bound found holds, whatever shares gave it
        width = beam
        while width <= widest:
            plan = solve(tr, cost, best.cost if best else bound, width, go, costs)
            if plan is not None:
                lower = max(lower, plan.lower)
                if best is None or plan.cost <= best.cost:
                    best = plan
            if best is not None:
                best.lower = max(best.lower, min(lower, best.cost))
                if best.proved:
                    break
            width *= 4
        if (best is not None and best.proved) or done >= steps:
            break
        more = min(max(done, 1), steps - done)
        go = go.ascend(tr, cost, costs, more, done + 1)
        done += more
    if best:
        best.seconds = time.time() - start
    return best


def main(argv=None):
    import json

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--latency", help="TSV of benchmarks/memory_costs/oplatency")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--steps", type=int, default=256, help="at most this many subgradient steps tighten the lower bound")
    ap.add_argument("--widest", type=int, default=1024)
    ap.add_argument("--sparse", help="TSV of benchmarks/memory_costs/btpprecision with slots variants: each "
                    "bootstrap on the fewest slots its term allows (slot_support), priced by them")
    ap.add_argument("--floor", type=float, help="with --sparse: least precision in bits a bootstrap may give "
                    "(the worst one measured on its slots); no floor if left out")
    args = ap.parse_args(argv)
    # work: everything but the bootstraps. total and lower: ms with a latency table, else only their order means
    # something. checked (with --sparse): the total once all the plan's bootstraps are sparse together, each on
    # the slots it then needs (the copies of earlier ones may raise it). bits (with --sparse): the least
    # precision among those bootstraps, the worst measured on their slots.
    print("program\tplacement\tbootstraps\trescales\twork\ttotal\tchecked\tbits\tlower\tproved\tstates\tsolve_s")
    for path in args.programs:
        prog = load(path)
        with open(path) as f:
            export = json.load(f)
        params = export["params"]
        tr = trace(prog)
        cost = (Table(args.latency, prog.l_eff) if args.latency
                else Work(params["log_n"], len(params["log_p"]), prog.l_eff, len(prog.order)))
        if args.sparse:
            from .slot_support import ghosts, sparse_needs, supports

            cost.boot_by_term, by_need, bits_by_need = sparse_prices(export, cost, args.sparse, args.floor)
            support, n = supports(export)

        costs = term_costs(tr, cost)

        def row(name, total, boots, rescales, *extra):
            paid = sum(boot_price(cost, t) for t in boots)
            checked = bits = ""
            if args.sparse:
                needs = sparse_needs(export, support, n, boots)
                checked = f"{total - paid + sum(by_need[needs[t]] for t in boots):.6g}"
                ghost = ghosts(export, support, n, needs)
                for o in prog.outputs:  # a copy where the output is read: the plan is wrong
                    if ghost[o] & ((1 << support[o].bit_length()) - 1):
                        checked += f" (output {o} changed)"
                bits = min((bits_by_need[needs[t]] for t in boots), default="")
            print("\t".join(map(str, (path, name, len(boots), rescales, f"{total - paid:.6g}", f"{total:.6g}", checked, bits)
                                   + extra)), flush=True)

        bound = math.inf
        replay = lazy(prog)
        ok = feasible(prog, replay)
        plans = [("lazy", replay)] if ok else []
        plans.append(("optimal", optimal(prog, len(replay) if ok else None).bootstraps))
        if prog.compiled:  # the placement the program was compiled with
            if feasible(prog, prog.compiled):
                plans.append(("compiled", prog.compiled))
            else:
                print(f"{path}\tcompiled\tits {len(prog.compiled)} bootstraps break the placement rules", flush=True)
        for name, boots in plans:
            total, rescales = as_compiled(prog, boots, cost, costs)
            bound = min(bound, total)
            row(name, total, boots, rescales)
        if args.sparse:  # placed at the all-slot price, then each bootstrap run on the slots it allows
            sparse, cost.boot_by_term = cost.boot_by_term, {}
            dense = place(tr, cost, math.inf, args.beam, args.widest, costs, args.steps)
            cost.boot_by_term = sparse
            if dense is not None:
                row("joint-then-sparse", check(tr, dense, cost, costs), dense.bootstraps, len(dense.rescales))
        plan = place(tr, cost, bound, args.beam, args.widest, costs, args.steps)
        # Sparse: a term whose bootstrap needed more slots once the plan's bootstraps were sparse together
        # is priced at that need from then on, and the plan searched again. Prices only rise, so this
        # ends; then every bootstrap of the plan is priced at the slots it takes.
        while args.sparse and plan is not None:
            needs = sparse_needs(export, support, n, plan.bootstraps)
            dearer = {t: by_need[s] for t, s in needs.items() if by_need[s] > boot_price(cost, t) * (1 + 1e-12)}
            if not dearer:
                break
            print(f"{path}\tjoint\t{len(dearer)} bootstraps priced at the slots they took: searching again", flush=True)
            cost.boot_by_term.update(dearer)
            # The bound is a plan known to fit, at the new prices: the last plan, or lazy if cheaper.
            bound = check(tr, plan, cost, costs)
            if ok:
                bound = min(bound, as_compiled(prog, replay, cost, costs)[0])
            plan = place(tr, cost, bound, args.beam, args.widest, costs, args.steps)
        if plan is None:
            print(f"{path}\tjoint\tno plan within the bound and beam", flush=True)
            continue
        replayed = check(tr, plan, cost, costs)
        if not math.isclose(replayed, plan.cost, rel_tol=1e-9):
            raise SystemExit(f"{path}: the plan costs {replayed} replayed, {plan.cost} by the search")
        row("joint", plan.cost, plan.bootstraps, len(plan.rescales), f"{plan.lower:.6g}", plan.proved,
            plan.max_states, f"{plan.seconds:.1f}")


if __name__ == "__main__":
    main()
