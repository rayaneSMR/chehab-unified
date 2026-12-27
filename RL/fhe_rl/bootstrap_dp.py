"""Least-cost bootstrap placement of a CHEHAB program for its fixed operation order.

The forward dynamic program of "Optimal Bootstrap Placement for CKKS Neural-Network Inference"
(IACR ePrint 2026/3190, Section 4), run on CHEHAB's terms rather than on a network's layers. The
program's cipher terms are processed in their order; the state after a step is the level of every
ciphertext still live (computed, with a reader still to come). Right after a term is computed the
plan may bootstrap it, which costs 1 and puts it back at l_eff; in CHEHAB's IR a bootstrap replaces
every use of the term, so bootstrapping it later, before one of its readers, gives the same levels.
Every state map reached keeps its cheapest plan, as in the paper (Theorem 1).

One addition keeps the frontier small without losing optimality: a state map is dropped when another
one costs no more and leaves every live ciphertext at a level at least as high. The rules below only
ever require a level to be high enough, so whatever plan finishes from the dropped state also
finishes from the other one at no greater cost (Pareto dominance on (cost, levels)).

The levels follow the compiler's own rules (src/fheco/ckks/level_dag.cpp), which the lazy placement
uses and which `lazy()` below replays:
  - a term runs at the lowest level of its cipher operands and consumes its local depth (`depth`);
  - no term may fall below level 0;
  - a product (any level-consuming term but a rescale or mod_switch, and every one in HEonGPU's
    programs, which rescale each product where it is computed) may not end at level 0 while
    level-consuming terms remain;
  - a ciphertext above scale Delta (a Lattigo plaintext product before its rescale) is not
    bootstrapped.

Usage: python -m fhe_rl.bootstrap_dp program.json [...]   (exported with --export-program; the
bootstraps it holds are removed first, and replayed by `lazy()` to check the level model).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field


@dataclass
class Program:
    l_eff: int
    heongpu: bool
    order: list[int]  # cipher terms, in program order
    op: dict[int, str]
    cipher_operands: dict[int, list[int]]
    plain_operand: dict[int, bool]  # an operation with a plaintext operand
    outputs: set[int]
    readers: dict[int, list[int]] = field(default_factory=dict)
    placed: int = 0  # bootstraps of the exported program
    compiled: list = field(default_factory=list)  # the terms the exported program bootstraps, in order


def load(path: str) -> Program:
    return from_export(json.load(open(path)))


def from_export(data: dict) -> Program:
    """The program of a chehab-program/1 export (as CompiledMemoryEstimator.program returns it)."""
    params = data["params"]
    terms = data["terms"]
    cipher = {t["id"] for t in terms if t.get("type") == "cipher"}
    boot = {t["id"]: t["operands"][0] for t in terms if t.get("op") == "bootstrap"}

    def source(i):
        while i in boot:
            i = boot[i]
        return i

    prog = Program(len(params["log_q"]) - 1, data["backend"] == "heongpu", [], {}, {}, {}, set(),
                   placed=len(boot))
    for t in terms:
        i = t["id"]
        if i not in cipher or i in boot:
            continue
        operands = [source(o) for o in t.get("operands", [])]
        prog.order.append(i)
        prog.op[i] = t.get("op", "input") if t.get("role") == "op" else "input"
        prog.cipher_operands[i] = [o for o in operands if o in cipher]
        prog.plain_operand[i] = any(o not in cipher for o in operands)
        if t.get("output"):
            prog.outputs.add(i)
    for i in prog.order:
        for o in prog.cipher_operands[i]:
            prog.readers.setdefault(o, []).append(i)
    bootstrapped = {source(b) for b in boot.values()}
    prog.compiled = [i for i in prog.order if i in bootstrapped]
    return prog


def depth(prog: Program, i: int) -> int:
    """LevelDAG::estimate_term_depth."""
    op = prog.op[i]
    if op in ("input", "encrypt"):
        return 0
    if op == "mul":
        # cipher x cipher (x * x lists x twice) consumes a level; cipher x plain only in HEonGPU
        if len(prog.cipher_operands[i]) == 2:
            return 1
        return 1 if prog.heongpu else 0
    if op == "square":
        return 1
    if op == "rescale":
        if prog.heongpu:
            return 0
        (o,) = prog.cipher_operands[i]
        rescaled_product = prog.op[o] == "square" or (prog.op[o] == "mul" and depth(prog, o) > 0)
        return 0 if rescaled_product else 1
    if op == "mod_switch":
        return 1
    return 0


def scales(prog: Program) -> dict[int, int]:
    """LevelDAG::term_scales: scale of each cipher term as a power of Delta."""
    s: dict[int, int] = {}
    for i in prog.order:
        op = prog.op[i]
        v = 1
        if op not in ("input", "encrypt", "bootstrap"):
            ops = prog.cipher_operands[i]
            if op in ("mul", "square"):
                v = sum(s.get(o, 1) for o in ops) + (1 if prog.plain_operand[i] else 0)
                if op == "square":
                    v *= 2
                v -= depth(prog, i)
            elif op == "rescale":
                v = s.get(ops[0], 1) - depth(prog, i)
            else:
                v = max([1] + [s.get(o, 1) for o in ops])
        s[i] = max(1, v)
    return s


def rules(prog: Program):
    """Per term: depth, the lowest level its result may take, and whether it can be bootstrapped."""
    d = {i: depth(prog, i) for i in prog.order}
    consuming_after = {}
    remaining = sum(1 for i in prog.order if d[i] > 0 and prog.op[i] != "input")
    for i in prog.order:
        if d[i] > 0 and prog.op[i] != "input":
            remaining -= 1
        consuming_after[i] = remaining
    floor = {}
    for i in prog.order:
        product = d[i] > 0 and not (prog.op[i] in ("rescale", "mod_switch") or prog.heongpu)
        floor[i] = 1 if product and consuming_after[i] > 0 else 0
    sc = scales(prog)
    eligible = {i: prog.op[i] != "input" and sc[i] <= 1 and bool(prog.readers.get(i)) for i in prog.order}
    return d, floor, eligible


@dataclass
class Plan:
    bootstraps: list[int]
    cost: int
    max_live: int
    max_frontier: int
    seconds: float


def feasible(prog: Program, bootstraps) -> bool:
    """Whether a placement runs under the rules above."""
    d, floor, eligible = rules(prog)
    chosen = set(bootstraps)
    level = {}
    for i in prog.order:
        if prog.op[i] == "input":
            level[i] = prog.l_eff
        else:
            level[i] = min(level[o] for o in prog.cipher_operands[i]) - d[i]
            if level[i] < floor[i]:
                return False
        if i in chosen:
            if not eligible[i]:
                return False
            level[i] = prog.l_eff
    return True


class TooLarge(Exception):
    """The frontier outgrew the memory the caller allowed: the program is left unsolved."""


def optimal(prog: Program, bound: int | None = None, max_frontier: int | None = None) -> Plan:
    """The forward dynamic program, with Pareto pruning. Exact for the program's order.

    `bound` is the cost of a placement known to run (the lazy one): a state that already costs more
    can only lead to worse plans and is dropped (branch and bound), which keeps the optimum.
    """
    start = time.perf_counter()
    d, floor, eligible = rules(prog)
    L = prog.l_eff
    last_read = {}
    for step, i in enumerate(prog.order):
        for o in prog.cipher_operands[i]:
            last_read[o] = step

    live: list[int] = []  # live terms, the state's coordinates
    # frontier: list of (cost, levels tuple, parent index in previous layer, bootstrapped?)
    frontier = [(0, (), -1, False)]
    history = []
    max_live = peak = 0
    for step, i in enumerate(prog.order):
        pos = {t: k for k, t in enumerate(live)}
        new_live = [t for t in live if last_read.get(t, -1) > step] + \
                   ([i] if last_read.get(i, -1) > step or i in prog.outputs else [])
        keep = [pos[t] for t in new_live if t != i]
        candidates = []
        for parent, (cost, levels, _, _) in enumerate(frontier):
            if prog.op[i] == "input":
                level = L
            else:
                level = min((levels[pos[o]] for o in prog.cipher_operands[i]), default=L) - d[i]
                if level < floor[i]:
                    continue
            base = tuple(levels[k] for k in keep)
            options = [(cost, level, False)]
            if eligible[i] and level < L:
                options.append((cost + 1, L, True))
            for c, lv, b in options:
                if bound is not None and c > bound:
                    continue
                state = base + ((lv,) if i in new_live else ())
                candidates.append((c, state, parent, b))
        if not candidates:
            raise ValueError(f"no feasible placement: term {i} cannot run")
        frontier = pareto(candidates)
        if max_frontier is not None and len(frontier) > max_frontier:
            raise TooLarge(f"{len(frontier)} state maps at step {step} of {len(prog.order)}")
        history.append(frontier)
        live = new_live
        max_live = max(max_live, len(live))
        peak = max(peak, len(frontier))

    best = min(range(len(frontier)), key=lambda k: frontier[k][0])
    cost = frontier[best][0]
    chosen = []
    for step in range(len(prog.order) - 1, -1, -1):
        c, _, parent, b = history[step][best]
        if b:
            chosen.append(prog.order[step])
        best = parent
    return Plan(sorted(chosen), cost, max_live, peak, time.perf_counter() - start)


def pareto(candidates):
    """Drop every state another one dominates: no greater cost and no lower level anywhere."""
    by_state: dict[tuple, tuple] = {}
    for cand in candidates:
        old = by_state.get(cand[1])
        if old is None or cand[0] < old[0]:
            by_state[cand[1]] = cand
    ordered = sorted(by_state.values(), key=lambda c: (c[0], [-x for x in c[1]]))
    kept = []
    for cand in ordered:
        if not any(k[0] <= cand[0] and all(a >= b for a, b in zip(k[1], cand[1])) for k in kept):
            kept.append(cand)
    return kept


def lazy(prog: Program) -> list[int]:
    """LevelDAG::get_bootstrap_locations, replayed: the compiler's lazy placement."""
    d, floor, _ = rules(prog)
    sc = scales(prog)
    L = prog.l_eff
    level: dict[int, int] = {}
    boots: list[int] = []
    done: set[int] = set()
    remaining = sum(1 for i in prog.order if d[i] > 0 and prog.op[i] != "input")
    order = prog.order

    def min_level(t):
        return min([L] + [level[o] for o in prog.cipher_operands[t] if o in level])

    for index, i in enumerate(order):
        if prog.op[i] == "input":
            level[i] = L
            continue
        consuming = d[i] > 0
        if consuming:
            remaining -= 1
        more = remaining > 0
        minimum = 0 if prog.op[i] in ("rescale", "mod_switch") or prog.heongpu else 1
        out = min_level(i) - d[i]
        while consuming and (out < 0 or (out < minimum and more)):
            operands = [o for o in prog.cipher_operands[i] if o in level]
            low = min(operands, key=lambda o: level[o], default=None)
            if low is None or level[low] >= L:
                break
            target = low
            while prog.op[target] != "input":
                src = None
                if sc[target] > 1:
                    ops = prog.cipher_operands[target]
                    src = min(ops, key=lambda o: level.get(o, L)) if ops else None
                elif prog.op[target] in ("rotate", "negate"):
                    src = prog.cipher_operands[target][0]
                    if level.get(src) != level[target]:
                        src = None
                if src is None:
                    break
                target = src
            if target in done:
                break
            boots.append(target)
            done.add(target)
            level[target] = L
            for t in order[:index]:
                if prog.op[t] == "input" or t in done:
                    continue
                level[t] = max(0, min_level(t) - d[t])
            out = min_level(i) - d[i]
        level[i] = max(0, out)
    return boots


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--max-frontier", type=int, default=10**6,
                    help="leave a program unsolved when more state maps than this are kept")
    args = ap.parse_args(argv)
    print("program\tterms\tl_eff\texported\tlazy_replay\tlazy_feasible\toptimal\tmax_live\tmax_frontier\tsolve_s")
    for path in args.programs:
        prog = load(path)
        replay = lazy(prog)
        bound = len(replay) if feasible(prog, replay) else None
        try:
            plan = optimal(prog, bound, args.max_frontier)
            row = (plan.cost, plan.max_live, plan.max_frontier, f"{plan.seconds:.2f}")
        except ValueError as error:
            row = (f"infeasible: {error}", "", "", "")
        except TooLarge as error:
            row = (f"unsolved: {error}", "", "", "")
        print("\t".join(map(str, (path, len(prog.order), prog.l_eff, prog.placed, len(replay), bound is not None) + row)))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
