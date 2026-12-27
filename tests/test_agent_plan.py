"""The plan of the single agent (RL/fhe_rl/agent_plan.py), on programs compiled earlier for both libraries.
Run: python -m pytest tests/test_agent_plan.py. No compiler or GPU needed."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RL"))
from fhe_rl.agent_plan import CompiledProgram, Plan, UnsupportedProgram  # noqa: E402

FILES = sorted((ROOT / "RL/fhe_rl/datasets/memory_validation/unified").glob("*/probe/*/program.json")) \
    + sorted(Path(__file__).with_name("memory_planner_programs").glob("*.json"))      # two Lattigo networks


def label(f):
    return f"{f.parents[2].name}-{f.parent.name}" if f.name == "program.json" else f.stem


@pytest.fixture(scope="module", params=[(f, r) for f in FILES for r in (True, False)],
                ids=lambda c: f"{label(c[0])}-{'repeated' if c[1] else 'once'}")
def case(request):
    export = json.loads(request.param[0].read_text())
    try:
        return export, CompiledProgram(export, repeated=request.param[1])
    except UnsupportedProgram as e:
        pytest.skip(str(e))


def random_plans(program, seed, steps=25):
    """Plans met by random actions, from the compiler's order with everything in, then with everything out."""
    rng = np.random.default_rng(seed)
    for default_out in (False, True):
        plan = Plan(program, program.first_order, {}, default_out)
        yield plan
        for _ in range(steps):
            i = int(rng.integers(len(plan.order)))
            first, last = plan.places(i)
            if rng.random() < 0.4 and first < last:
                plan = plan.move(i, int(rng.integers(first, last + 1)))
            elif plan.intervals:
                i = int(rng.integers(len(plan.intervals)))
                plan = plan.decide(i, not plan.out[i])
            yield plan


def replay(plan, runs):
    """Follows the plan operation by operation, holding a set of data: (memory at each operation, bytes moved)
    of the last run. Written without the intervals' arithmetic: it only asks, after each use, whether the data
    leaves."""
    layout, n = plan.layout, len(plan.order)
    leaves = {(x.data, x.start) for x, out in zip(plan.intervals, plan.out) if out}
    uses = {}
    for k, at in enumerate(layout.at):
        for d in at:
            uses.setdefault(d, []).append(k)
    held = {}
    for _ in range(runs):
        copied, memory, moved = set(), [], 0
        for k, at in enumerate(layout.at):
            for d, s in at.items():
                if d not in held:
                    assert d[0] != "res" or d in copied, "a result is used but it is nowhere"
                    held[d] = s
                    moved += s
            memory.append(layout.base[k] + sum(held.values()))
            touched = dict(at)
            if layout.made[k]:
                d, s = layout.made[k]
                held[d] = touched[d] = s
            for d, s in touched.items():
                again = any(u > k for u in uses[d]) or (plan.program.repeated and d[0] in ("key", "pt"))
                if (d, k) in leaves and again and d[0] == "res" and d not in copied:
                    copied.add(d)
                    moved += s
                if (d, k) in leaves or not again:
                    del held[d]
    return memory, moved


def test_programs_of_both_libraries():
    assert {json.loads(f.read_text())["backend"] for f in FILES} == {"heongpu", "lattigo"}


def test_memory_and_transfers_are_those_of_a_run(case):
    _, program = case
    for plan in random_plans(program, 0):
        memory, moved = replay(plan, 3 if program.repeated else 1)
        np.testing.assert_allclose(plan.memory, memory, rtol=1e-12)
        assert plan.moved == pytest.approx(moved)
        assert plan.time_ms == pytest.approx(program.compute_ms + moved / program.bytes_per_ms)
        assert plan.peak >= max(memory) * (1 - 1e-12)


def test_offload_and_keep_are_opposite(case):
    _, program = case
    for plan in list(random_plans(program, 1, 10))[::5]:
        for i, out in enumerate(plan.out):
            other = plan.decide(i, not out)
            assert other.order == plan.order and other.out[i] != out
            less, more = (plan, other) if out else (other, plan)
            assert less.peak <= more.peak and (less.memory <= more.memory).all()    # offloading frees memory
            assert less.moved > more.moved                                          # and costs transfers
            back = other.decide(i, out)
            assert back.out == plan.out and back.peak == plan.peak and back.time_ms == plan.time_ms


def test_reorder_keeps_the_dependencies(case):
    _, program = case
    rng = np.random.default_rng(2)
    for plan in list(random_plans(program, 2, 10))[::5]:
        for i in rng.permutation(len(plan.order))[:10]:
            first, last = plan.places(int(i))
            assert first <= i <= last
            for place in range(len(plan.order)):
                order = list(plan.order)
                order.insert(place, order.pop(i))
                assert program.valid(order) == (first <= place <= last)     # every legal place is offered
            for place in {first, last}:
                moved = plan.move(int(i), place)
                assert moved.move(place, int(i)).order == plan.order
                known = plan.decisions
                assert all(out == known.get(name, plan.default_out) for name, out in moved.decisions.items())


def test_starting_plan(case):
    _, program = case
    inside = Plan(program, program.first_order, {}, False)
    outside = Plan(program, program.first_order, {}, True)
    assert outside.peak <= inside.peak and inside.peak_all_in() == inside.peak
    assert outside.peak_all_in() == pytest.approx(inside.peak)
    for limit in (outside.peak * 0.99, outside.peak, (outside.peak + inside.peak) / 2, inside.peak, inside.peak * 2):
        plan = Plan.start(program, limit)
        assert plan.fits(limit) == (limit >= outside.peak)
        assert plan.default_out == (limit < inside.peak and inside.peak > limit * (1 + 1e-9))


def test_plan_carried_to_the_same_program(case):
    """The same program with other term ids: the plan does not change."""
    export, program = case
    renamed = copy.deepcopy(export)
    for t in renamed["terms"]:
        t["id"] += 100_000
        if "object" in t:
            t["object"] += 100_000
        if "operands" in t:
            t["operands"] = [o + 100_000 for o in t["operands"]]
    again = CompiledProgram(renamed, program.repeated)
    for plan in random_plans(program, 3, 10):
        new = plan.carry(again)
        assert [i - 100_000 for i in new.order] == list(plan.order)
        assert new.out == plan.out and new.peak == plan.peak and new.time_ms == pytest.approx(plan.time_ms)


def test_plan_carried_to_another_program(case):
    """Whatever the program, the plan is complete, valid, and unknown intervals take the default."""
    _, program = case
    others = []
    for f in FILES[::7]:
        try:
            others.append(CompiledProgram(json.loads(f.read_text()), program.repeated))
        except UnsupportedProgram:
            pass
    plan = list(random_plans(program, 4, 10))[-1]
    for other in others:
        new = plan.carry(other)
        assert other.valid(new.order)
        known = plan.decisions
        assert all(out == known.get(name, plan.default_out) for name, out in new.decisions.items())
