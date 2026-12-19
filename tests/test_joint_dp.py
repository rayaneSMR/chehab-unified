"""The joint placement against an exhaustive forward search on random programs."""
import itertools
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RL"))

from fhe_rl.joint_dp import KINDS, PRODUCTS, CostToGo, Trace, check, solve, term_costs


def random_program(rng):
    """Half of the programs lean to sums of plaintext products, the shape of a convolution, where a
    rescale may be put off until after the sum."""
    sums = rng.random() < 0.5
    levels = rng.choice((1, 2, 3))
    inputs = rng.choice((1, 2))
    count = inputs + rng.randint(2, 5)
    kind, operands = {}, {}
    for t in range(count):
        if t < inputs:
            kind[t], operands[t] = "input", []
            continue
        read = {o for ops in operands.values() for o in ops}
        unread = [o for o in range(inputs, t) if o not in read]
        if sums:
            kind[t] = "add" if len(unread) >= 2 else rng.choice(("mul_plain", "mul_plain", "rotate", "square"))
        else:
            kind[t] = rng.choice(("add", "add", "rotate", "mul_plain", "mul", "square"))
        arity = 2 if kind[t] in ("add", "mul") else 1
        operands[t] = rng.sample(unread if sums and kind[t] == "add" else range(t), min(arity, t))
    read = {o for ops in operands.values() for o in ops}
    outputs = {t for t in range(count) if t not in read or rng.random() < 0.1}
    return Trace(list(range(count)), kind, operands, outputs, levels, rng.choice((0, 1)))


def random_cost(rng, levels):
    by_level = {k: list(itertools.accumulate(rng.randint(0, 3) for _ in range(levels + 1))) for k in KINDS}
    return SimpleNamespace(by_level=by_level, bootstrap=rng.choice((1, 4, 20)))


def exhaustive(tr, cost):
    """Every degree, level, rescale level and bootstrap of every term, forwards and without dominance.
    A state is the highest level each term is available at, at degree 1 and at degree 2."""
    states = {(): 0}
    for t in tr.order:
        kind, after = tr.kind[t], {}

        def keep(state, total):
            if total < after.get(state, math.inf):
                after[state] = total

        for state, spent in states.items():
            if kind == "input":
                keep(state + ((tr.levels, -1),), spent)
                continue
            for degree in ((2,) if kind in PRODUCTS else (1, 2)):
                read = 0 if kind in PRODUCTS or degree == 1 else 1
                top = min(state[o][read] for o in tr.operands[t])
                for level in range(degree - 1, top + 1):
                    total = spent + cost.by_level[kind][level]
                    if degree == 1:
                        versions = [(level, -1, total)]
                    else:
                        versions = [(-1, level, total)] + [
                            (r - 1, level, total + cost.by_level["rescale"][r]) for r in range(1, level + 1)]
                    for one, two, price in versions:
                        keep(state + ((one, two),), price)
                        if one >= tr.floor:
                            keep(state + ((tr.levels, two),), price + cost.bootstrap)
        states = after
    return min((c for s, c in states.items() if all(s[o][0] >= 0 for o in tr.outputs)), default=math.inf)


def test_joint_placement_is_optimal():
    rng = random.Random(0)
    feasible = bootstrapped = deferred = narrow = tight = raised = 0
    for case in range(1500):
        tr = random_program(rng)
        cost = random_cost(rng, tr.levels)
        best = exhaustive(tr, cost)
        plan = solve(tr, cost, beam=10**9)
        if best == math.inf:
            assert plan is None, case
            continue
        feasible += 1
        assert plan is not None and plan.proved and plan.cost == best, (case, plan, best)
        # The cost-to-go never exceeds the true cost.
        costs = term_costs(tr, cost)
        equal = CostToGo(tr, cost, costs)
        go = equal.ascend(tr, cost, costs, 10)
        root = go.root(tr)
        raised += root > equal.root(tr) * (1 + 1e-9)
        assert solve(tr, cost, beam=10**9, go=go).cost == best, case
        assert root <= best * (1 + 1e-9), (case, root, best)
        tight += root >= best * (1 - 1e-9)
        assert check(tr, plan, cost) == best, case
        bootstrapped += bool(plan.bootstraps)
        deferred += any(tr.kind[t] not in PRODUCTS for t in plan.rescales)
        # The optimum is still found when it is itself the bound.
        assert solve(tr, cost, best, 10**9).cost == best, case
        # A beam of one state: never below the optimum, never a false lower bound.
        one = solve(tr, cost, beam=1)
        if one is not None:
            assert one.lower <= best * (1 + 1e-9) and best <= one.cost == check(tr, one, cost), case
            narrow += one.cost > best
    # The cases exercise what they are meant to.
    print(f"feasible {feasible}, bootstrapped {bootstrapped}, deferred rescale {deferred}, beam of 1 missed {narrow}, "
          f"cost-to-go exact {tight}, raised by ascent {raised}")
    assert feasible > 700 and bootstrapped > 100 and deferred > 100


if __name__ == "__main__":
    test_joint_placement_is_optimal()
