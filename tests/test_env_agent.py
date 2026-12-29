"""The environment of the single agent (RL/fhe_rl/env_agent.py): its six actions, on real programs.
Run: python -m pytest tests/test_env_agent.py. Needs the compiler: build/RL/veclang_runner/veclang_runner."""
import os
from pathlib import Path
import random
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
os.environ.pop("FHE_RL_PLANNER", None)
os.environ["FHE_RL_EXTRA_RULES"] = "rules_depth.txt"

import pytrs.config  # noqa: E402
from fhe_rl.config import set_framework  # noqa: E402
pytrs.config.framework = "unified"
set_framework("unified")
from fhe_rl.compiled_memory import MB, RUNNER  # noqa: E402
from fhe_rl.env_agent import (ACTIONS, DECOMPOSE_KEY, END, KEEP, OFFLOAD, REORDER, REWRITE, fheEnvAgent,  # noqa: E402
                              rotations)
from fhe_rl.env_unified import EstimateError  # noqa: E402
from fhe_rl.utils import create_rules  # noqa: E402
from pytrs import Const, Op, Var, parse_sexpr  # noqa: E402

pytestmark = pytest.mark.skipif(not RUNNER.exists(), reason=f"{RUNNER} is not built")

V = "(Vec a b c d e f g h)"
ROTATIONS = f"(VecAdd (VecMul {V} (<< {V} 1)) (VecAdd (<< {V} 2) (<< (VecMul {V} {V}) 3)))"
BENCHMARKS = sorted((x.strip() for x in (ROOT / "RL/fhe_rl/datasets/benchmarks.txt").read_text().splitlines() if x.strip()),
                    key=len)
PROGRAMS = [ROTATIONS] + BENCHMARKS[:24:3]


@pytest.fixture(scope="module", params=["heongpu", "lattigo"])
def env(request):
    rules = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt"))
    env = fheEnvAgent(rules, PROGRAMS, memory_backend=request.param, verbose=False, max_steps=40)
    yield env
    env.close()


def values(expr, inputs):
    """What an expression computes, on integers."""
    def go(e):
        if isinstance(e, Const):
            return e.value
        if isinstance(e, Var):
            return inputs[e.name]
        a = [go(x) for x in e.args] if e.op != "<<" else [go(e.args[0]), e.args[1].value]
        if e.op == "Vec":
            return a
        if e.op == "<<":
            s = a[1] % len(a[0])
            return a[0][s:] + a[0][:s]
        if e.op == "VecNeg":
            return [-x for x in a[0]]
        if e.op in ("+", "-", "*") and not isinstance(a[0], list):
            if len(a) == 1:
                return -a[0]
            out = a[0]
            for x in a[1:]:
                out = out + x if e.op == "+" else out - x if e.op == "-" else out * x
            return out
        f = {"VecAdd": lambda x, y: x + y, "VecMinus": lambda x, y: x - y, "VecMul": lambda x, y: x * y}[e.op]
        assert len(a[0]) == len(a[1])
        return [f(x, y) for x, y in zip(*a)]
    return go(parse_sexpr(expr))


def names(e):
    return {e.name} if isinstance(e, Var) else set().union(*map(names, e.args)) if isinstance(e, Op) else set()


def assert_same_result(first, expr):
    """Some rules make the vector longer: the results are its first slots."""
    rng = random.Random(0)
    for _ in range(3):
        inputs = {n: rng.randrange(-9, 10) for n in sorted(names(parse_sexpr(first)))}
        want = values(first, inputs)
        assert values(expr, inputs)[:len(want)] == want


def state(env):
    return env.expression, env.plan.order, env.plan.out, env.plan.peak, env.plan.time_ms


def test_observation_and_masks_agree_with_the_actions(env):
    rng = np.random.default_rng(0)
    for expr in PROGRAMS:
        obs, _ = env.reset(seed=0, options=dict(expression=expr, budget_ratio=0.7))
        for _ in range(6):
            assert env.observation_space.contains(obs)
            n = len(env.plan.order)
            for i in range(n):              # REORDER: the places offered are the legal ones
                legal = [p for p in range(n) if env.is_legal((REORDER, i, p))]
                first, last = obs["places"][i]
                assert legal == ([p for p in range(first, last + 1) if p != i] if first >= 0 else [])
            for k, kind in enumerate((OFFLOAD, KEEP)):
                assert [env.is_legal((kind, i, 0)) for i in range(env.max_intervals)] == list(obs["interval_mask"][k] == 1)
            assert obs["type_mask"][END] == 1
            action = env.random_action(rng, end=0)
            assert env.action_space.contains(np.array(action)) and env.is_legal(action)
            obs = env.step(action)[0]


def test_every_action_happens_and_every_program_keeps_its_result(env):
    rng, done, failed = np.random.default_rng(1), np.zeros(6, int), np.zeros(6, int)
    for expr in PROGRAMS:
        for ratio in (0.4, 0.8, None):
            env.reset(seed=0, options=dict(expression=expr, budget_ratio=ratio))
            finished = False
            while not finished:
                before, action = state(env), env.random_action(rng, end=0)
                _, reward, finished, _, info = env.step(action)
                done[action[0]] += 1
                changed = state(env) != before
                if action[0] in (OFFLOAD, KEEP, REORDER):
                    assert changed and env.expression == before[0]
                elif not changed and not finished and reward == -1:
                    failed[action[0]] += 1
                assert env.plan.program.valid(env.plan.order)
                assert env.plan.peak == max(env.plan.memory.max(), env.plan.program.floor, env.plan.layout.m_min)
            assert info["best"] is None or info["best"]["peak_mb"] <= env.budget * (1 + 1e-6)
            assert_same_result(expr, env.expression)
            if info["best"]:
                assert_same_result(expr, info["best"]["expression"])
    print("\nactions done:", dict(zip(ACTIONS, done.tolist())), "| undone:", dict(zip(ACTIONS, failed.tolist())))
    assert (done[:END] > 0).all()


def test_decompose_key_removes_the_key_and_adds_none(env):
    obs, _ = env.reset(options=dict(expression=ROTATIONS, budget_ratio=None))
    steps = env.key_steps()
    assert steps == [1, 2, 3] and env.plan.program.rotation_steps == {1, 2, 3}
    assert sorted(map(tuple, np.argwhere(obs["key_mask"]))) == [(1, 0), (2, 0)]     # 2 = 1 + 1, 3 = 1 + 2
    env.step((DECOMPOSE_KEY, 2, 0))
    assert env.plan.program.rotation_steps == {1, 2} and set(rotations(parse_sexpr(env.expression))) == {1, 2}
    assert_same_result(ROTATIONS, env.expression)
    env.step((DECOMPOSE_KEY, 1, 0))
    assert env.plan.program.rotation_steps == {1}
    assert_same_result(ROTATIONS, env.expression)
    assert not env.key_mask().any()


def test_illegal_actions_change_nothing(env):
    env.reset(options=dict(expression=ROTATIONS, budget_ratio=0.7))
    before = state(env)
    illegal = [(REWRITE, len(env.rule_names), 0), (REWRITE, 0, env.max_positions), (DECOMPOSE_KEY, 0, 0),
               (OFFLOAD, len(env.plan.out), 0), (KEEP, len(env.plan.out), 0), (REORDER, 0, 0),
               (REORDER, len(env.plan.order), 0), (REORDER, 0, len(env.plan.order))]
    illegal += [(KEEP if not out else OFFLOAD, i, 0) for i, out in enumerate(env.plan.out)]
    for action in illegal:
        if not env.is_legal(action):
            env.steps = 0                   # more illegal actions than an episode has steps
            _, reward, finished, _, _ = env.step(action)
            assert reward == -1 and not finished and state(env) == before
    assert not any(env.is_legal(a) for a in illegal)


@pytest.mark.parametrize("reward", ["lagrangian", "best_so_far"])
def test_rewards(env, reward):
    env.reward = reward
    try:
        rng = np.random.default_rng(3)
        for expr in PROGRAMS[:5]:
            env.reset(options=dict(expression=expr, budget_ratio=0.6))
            start, total, best = env.initial_ops, 0.0, env.score()
            first = best
            for _ in range(12):
                old, action = env.plan.time_ms, env.random_action(rng, end=0)
                if action[0] == END:            # nothing else is legal
                    break
                _, r, _, _, _ = env.step(action)
                best = max(best, env.score())
                total += r
                if reward == "lagrangian" and r != -1:
                    assert r == pytest.approx((old - env.plan.time_ms) / old, abs=1e-5)
            _, r, finished, _, info = env.step((END, 0, 0))
            assert finished and "best" in info
            if reward == "lagrangian":      # the delivered program is judged; the last one only if nothing fits
                judged = env.best[1] if env.best else env.plan
                assert r == pytest.approx(100 * (start - judged.time_ms) / start, abs=1e-3)
                assert info["judged_mb"] == pytest.approx(judged.peak / MB)
            else:                       # the whole reward is the improvement of the best state (minus 1 per failure)
                missing = 100 * (best - first) - (total + r)
                assert missing == pytest.approx(round(missing), abs=1e-6) and missing > -1e-6
    finally:
        env.reward = "lagrangian"


def test_starting_plan_and_budget(env):
    for expr in PROGRAMS:
        for ratio in (0.05, 0.5, 1.0, None):
            _, info = env.reset(options=dict(expression=expr, budget_ratio=ratio))
            assert env.plan.fits(env.limit) == (env.best is not None)
            if ratio is None:
                assert env.plan.fits(env.limit) and not any(env.plan.out)
            else:
                assert info["budget"] == pytest.approx(ratio * env.initial_constraint)
            assert info["constraint_value"] == pytest.approx(env.plan.peak / MB)
    for expr in PROGRAMS:               # budget_share: a plan always fits, and everything only with the largest ones
        for share in (0, 0.5, 1):
            env.reset(options=dict(expression=expr, budget_share=share))
            assert env.plan.fits(env.limit) and env.best is not None
            assert all(env.plan.out) == (env.plan.peak_all_in() > env.limit * (1 + 1e-9)) or not env.plan.out
            assert share < 1 or env.limit == pytest.approx(2 * env.plan.peak)
    env.useful_budgets, drawn, below = True, [], []
    try:
        for i in range(60):
            env.reset(seed=i)
            assert env.plan.fits(env.limit)
            drawn.append(env.budget_ratio is None)
            assert drawn[-1] or env.limit <= 2 * env.plan.peak_all_in() * (1 + 1e-9)
            if not drawn[-1]:
                below.append(all(env.plan.out))
    finally:
        env.useful_budgets = False
    assert 0 < sum(drawn) < 40          # a quarter without a limit
    assert 0.25 < np.mean(below) < 0.75 # of the others, half below the memory with everything in
    with pytest.raises(EstimateError):
        env.reset(options=dict(expression="(Vec (+ a"))


def test_baselines_without_learning(env):
    """They respect the limit, never do worse than the starting plan, and keep the result of the program."""
    from fhe_rl.agent_baselines import keep_rule, rewrite_then_keep
    from fhe_rl.agent_plan import Plan
    rng = np.random.default_rng(0)
    for expr in PROGRAMS[:4]:
        program = env._compile(expr)
        for share in (0, 0.5):
            mb = env.useful_budget(program, share)
            start = Plan.start(program, mb * MB)
            rule = keep_rule(start, mb * MB)
            assert rule.fits(mb * MB) and rule.order == start.order and rule.time_ms <= start.time_ms
            for i, out in enumerate(rule.out):          # nothing more can be kept
                assert not out or not rule.decide(i, False).fits(mb * MB)
            best, plan = rewrite_then_keep(env, expr, mb, 8, rng)
            assert plan.fits(mb * MB) and plan.time_ms <= rule.time_ms
            assert_same_result(expr, best)


def test_keep_only_what_fits_no_return_and_offload_only_if_short(env):
    rng, kept, blocked, useless = np.random.default_rng(5), 0, 0, 0
    for expr in PROGRAMS:
        for share in (0.05, 0.3, 0.9):
            env.reset(options=dict(expression=expr, budget_share=share))
            seen = {(env.expression, env.plan.order, env.plan.out)}
            for _ in range(25):
                others = [env.plan.decide(i, not out) for i, out in enumerate(env.plan.out)]     # the mask is what the plans say
                rooms = [not out or (other.memory <= np.maximum(env.plan.memory, env.limit * (1 + 1e-9))).all()
                         for other, out in zip(others, env.plan.out)]
                short = not env.plan.fits(env.limit) or not all(rooms)
                for i, (out, other, room) in enumerate(zip(env.plan.out, others, rooms)):
                    new = (env.expression, env.plan.order, other.out) not in seen
                    assert env.is_legal((KEEP if out else OFFLOAD, i, 0)) == (room and new and (out or short))
                    blocked += not room
                    useless += not out and not short
                action, fitted = env.random_action(rng, end=0), env.plan.fits(env.limit)
                if action[0] == END:
                    break
                env.step(action)
                if action[0] == KEEP:
                    kept += 1
                    assert env.plan.fits(env.limit) or not fitted
                if action[0] in (OFFLOAD, KEEP):
                    assert (env.expression, env.plan.order, env.plan.out) not in seen
                seen.add((env.expression, env.plan.order, env.plan.out))
    assert kept > 20 and blocked > 20 and useless > 20


def test_a_failed_rewrite_is_not_offered_again(env, monkeypatch):
    env.reset(options=dict(expression=ROTATIONS, budget_share=0.3))
    for kind, mask in ((REWRITE, env.rewrite_mask), (DECOMPOSE_KEY, env.key_mask)):
        first, second = map(int, np.argwhere(mask())[0])
        before, count = state(env), mask().sum()
        with monkeypatch.context() as m:
            m.setattr(env, "_compile", lambda expr: (_ for _ in ()).throw(EstimateError("no")))
            obs, _, _, _, info = env.step((kind, first, second))
        assert info["undone"] and state(env) == before
        assert not env.is_legal((kind, first, second)) and mask().sum() == count - 1
        assert obs["rewrite_mask" if kind == REWRITE else "key_mask"][first, second] == 0
    env.reset(options=dict(expression=ROTATIONS, budget_share=0.3))
    assert env.rewrite_mask()[tuple(np.argwhere(env.rewrite_mask())[0])] and not env.failed


def test_fast_search_of_the_rules(env):
    """The same matches as env_unified, for all the rules, the idle ones included."""
    from fhe_rl.env_unified import fheEnvUnified
    rules, rng = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt")), np.random.default_rng(6)
    found = 0
    network = (ROOT / "RL/fhe_rl/datasets/agent_networks.txt").read_text().splitlines()[0].rpartition(":")[0]
    for expr in (*PROGRAMS, network):
        env.reset(options=dict(expression=expr, budget_ratio=None))
        for _ in range(4):
            tree = parse_sexpr(env.expression)
            for name, rule in rules.items():
                if name != "END":
                    fast, slow = env._find_matches(rule, tree), fheEnvUnified._find_matches(env, rule, tree)
                    assert [list(p) for p, _ in fast][:16] == [list(p) for p, _ in slow][:16], name
                    found += len(fast)
            env.step(env.random_action(rng, end=0))
    assert found > 100


def test_fast_rotation_rules(env):
    """Rules on rotations: applied in one pass, they give the expression of the original search, step by step."""
    from fhe_rl.env_agent import derotate
    from fhe_rl.env_unified import fheEnvUnified
    rules = {k: r for k, r in create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt")).items()
             if getattr(r, "rule_type", "") == "de-rotate"}
    assert len(rules) >= 7
    network = (ROOT / "RL/fhe_rl/datasets/agent_networks.txt").read_text().splitlines()[0].rpartition(":")[0]
    nested = "(VecAdd (<< (VecMul (<< (Vec a b c d) 3) (<< (Vec a b c d) 2)) 3) (<< (<< (Vec a b c d) 2) 2))"
    malformed = "(VecAdd (<< (VecAdd (Vec a b c d) (Vec a b)) 2) (<< (Vec a b c d) 3))"
    small = f"(VecAdd (VecMul {V} (<< {V} 4)) (VecAdd (<< {V} 8) (<< (VecMul (<< {V} 9) {V}) 16)))"
    applied = 0
    for expr in (ROTATIONS, nested, malformed, small, *PROGRAMS[1:3], network):
        for name, rule in rules.items():
            tree = parse_sexpr(expr)
            fast, slow = env._find_matches(rule, tree), fheEnvUnified._find_matches(env, rule, tree)
            assert [list(p) for p, _ in fast] == [list(p) for p, _ in slow], (name, expr[:80])
            if fast and env._derotate_steps(tree) is not None:
                assert derotate(tree, rule) == rule.apply_rule(tree, path=[]), name
                applied += 1
    assert applied > 10


def test_reorder_only_if_it_can_help_and_caches_are_limited(env):
    env.reset(options=dict(expression=ROTATIONS, budget_share=1))
    assert not any(env.plan.out) and (env.places() == -1).all() and not env.masks()["type_mask"][REORDER]
    n, time_ms = len(env.plan.order), env.plan.time_ms
    moves = [(i, p) for i in range(n) for p in range(env.plan.places(i)[0], env.plan.places(i)[1] + 1) if p != i]
    assert moves and not any(env.is_legal((REORDER, i, p)) for i, p in moves)
    assert all(env.plan.move(i, p).time_ms >= time_ms * (1 - 1e-9) for i, p in moves)      # nothing is lost
    env.reset(options=dict(expression=ROTATIONS, budget_share=0))
    assert all(env.plan.out) and env.masks()["type_mask"][REORDER]
    assert env.estimator._cache_size == 300 and env._MASK_CACHE_MAX == 2_000 and env._EMB_CACHE_MAX == 5_000


def test_phases(env):
    """The comparison agents: the same environment, only the masks differ."""
    from fhe_rl.env_agent import PHASES
    program, plan = {REWRITE, DECOMPOSE_KEY}, {OFFLOAD, KEEP, REORDER}
    rng, met = np.random.default_rng(8), {p: set() for p in PHASES}
    try:
        for env.phases in PHASES:
            for expr in (ROTATIONS, *PROGRAMS[1:4]) * 4:
                env.reset(options=dict(expression=expr, budget_share=0.3)); kinds = []
                for _ in range(20):
                    action = env.random_action(rng, end=0)
                    if action[0] == END:
                        break
                    env.step(action); kinds.append(action[0])
                met[env.phases] |= set(kinds)
                if env.phases == "two_phase" and plan & set(kinds):         # nothing on the program after the first plan action
                    first = min(kinds.index(k) for k in plan if k in kinds)
                    assert not program & set(kinds[first:])
                    assert not env.rewrite_mask().any() and not env.key_mask().any()
        assert met["plan_only"] <= plan and met["rewrite_only"] <= program
        assert all(met[p] & program and met[p] & plan for p in ("interleaved", "two_phase"))
    finally:
        env.phases = "interleaved"


def test_guided_baseline(env):
    from fhe_rl.agent_baselines import best_first, keep_rule
    from fhe_rl.agent_plan import Plan
    for expr in (ROTATIONS, *PROGRAMS[1:3]):
        program = env._compile(expr)
        for share in (0.2, 0.6):
            mb = env.useful_budget(program, share)
            best, plan = best_first(env, expr, mb, 25, np.random.default_rng(0))
            assert plan.fits(mb * MB) and plan.time_ms <= keep_rule(Plan.start(program, mb * MB), mb * MB).time_ms * (1 + 1e-9)
            assert_same_result(expr, best)


def test_limits_where_the_decisions_interact(env):
    env.useful_budgets, env.low_share, share = True, 0.75, env.unconstrained_share
    env.unconstrained_share = 0.0
    try:
        low = []
        for i in range(60):
            env.reset(seed=i)
            low.append(env.budget < env.useful_budget(env.start_plan.program, 0.5))
        assert 0.6 < np.mean(low) < 0.9
    finally:
        env.useful_budgets, env.low_share, env.unconstrained_share = False, None, share


def test_effort_is_counted(env):
    env.forget()
    env.estimator.compilations = 0
    env.reset(options=dict(expression=ROTATIONS, budget_share=0))
    env.limit *= 1.3                                    # room for some data, whatever the library
    env.budget *= 1.3
    env._intervals_mask = None
    assert env.estimator.compilations == 1
    plan_action = next((k, i, 0) for k in (KEEP, OFFLOAD) for i in range(len(env.plan.out)) if env.is_legal((k, i, 0)))
    env.step(plan_action)
    assert env.estimator.compilations == 1              # a decision on the plan compiles nothing
    env.step((DECOMPOSE_KEY, *map(int, np.argwhere(env.key_mask())[0])))
    assert env.estimator.compilations == 2
    env.forget()
    env.reset(options=dict(expression=ROTATIONS, budget_share=0.3))
    assert env.estimator.compilations == 3


def test_reward_a_judges_the_delivered_program(env):
    """Leaving a good program loses nothing at the end; with judge="last", it does."""
    def episode(judge):
        env.judge = judge
        env.reset(options=dict(expression=ROTATIONS, budget_share=0))
        env.limit *= 1.3
        env.budget *= 1.3
        env._intervals_mask = None
        keep = next(i for i in range(len(env.plan.out)) if env.is_legal((KEEP, i, 0)))
        name = env.plan.intervals[keep].name
        env.step((KEEP, keep, 0))
        good = env.plan.time_ms
        assert good < env.initial_ops and env.best[1].time_ms == good
        env._set_state(env.expression, env.plan.decide(keep, True))         # back to the slower plan
        assert env.plan.intervals[keep].name == name and env.plan.time_ms > good
        _, reward, finished, _, info = env.step((END, 0, 0))
        assert finished and info["best"]["time_ms"] == good
        return reward, 100 * (env.initial_ops - good) / env.initial_ops
    try:
        reward, gain = episode("delivered")
        assert reward == pytest.approx(gain, abs=1e-3) and gain > 0
        assert episode("last")[0] == pytest.approx(0, abs=1e-3)
    finally:
        env.judge = "delivered"


def test_a_program_that_grows_without_end_is_refused(env):
    """Each limit makes the action fail: the program stays, and the episode goes on."""
    env.reset(options=dict(expression=ROTATIONS, budget_share=0.9))
    before, action = state(env), (REWRITE, *map(int, np.argwhere(env.rewrite_mask())[0]))
    chars, operations = env.max_chars, env.estimator.max_ops
    try:
        for limits in ((10, operations), (chars, 2)):
            env.max_chars, env.estimator.max_ops = limits
            env.forget()
            env.failed = {}
            _, reward, finished, _, info = env.step(action)
            assert info["undone"] and reward == -1 and not finished and state(env) == before
    finally:
        env.max_chars, env.estimator.max_ops = chars, operations
        env.forget()
    env.failed = {}
    assert not env.step(action)[4]["undone"]


def test_a_compiler_that_does_not_answer_is_stopped(env, monkeypatch):
    import threading
    from fhe_rl.compiled_memory import CompileError
    killed = threading.Event()

    class Process:
        def kill(self):
            killed.set()

        def poll(self):
            return None

    class Server:                       # as CompilerServer when its process dies
        proc = Process()

        def compile(self, run_dir, export):
            assert killed.wait(20), "the compiler was not stopped"
            raise CompileError("the compiler server stopped")
    with monkeypatch.context() as m:
        m.setattr(env.estimator, "server", Server())
        m.setattr(env.estimator, "max_seconds", 0.3)
        env.forget()
        with pytest.raises(EstimateError):
            env._compile(ROTATIONS)
    env.forget()
    env._compile(ROTATIONS)             # the next program compiles


def test_offload_only_where_the_memory_overflows(env):
    """Over the limit, each offered OFFLOAD contains an operation over the limit, and it is never a dead end: the plan can
    still go back under the limit whenever the starting rule can (everything out)."""
    rng, checked, back = np.random.default_rng(3), 0, 0
    env.offload_where_over = True
    try:
        for expr in PROGRAMS[1:] * 4:
            env.reset(options=dict(expression=expr, budget_share=0.35))
            for _ in range(25):
                if not env.plan.fits(env.limit):
                    over, n = env.plan.memory > env.limit * (1 + 1e-9), len(env.plan.order)
                    offered = np.flatnonzero(env.interval_mask()[0])
                    env.offload_where_over = False
                    env._intervals_mask = None; every = np.flatnonzero(env.interval_mask()[0])
                    env.offload_where_over, env._intervals_mask = True, None
                    helps = [i for i in every if any(over[p].any() for p in env.plan.intervals[i].covered(n))]
                    assert list(offered) == (helps or list(every))
                    checked += 1
                    plan = env.plan                                     # only offered choices, always the first one
                    while not plan.fits(env.limit):
                        over = plan.memory > env.limit * (1 + 1e-9)
                        i = next((i for i, x in enumerate(plan.intervals) if not plan.out[i] and any(over[p].any() for p in x.covered(n))), None)
                        if i is None:
                            break
                        plan = plan.decide(i, True)
                    out = type(plan)(plan.program, plan.order, {}, True, plan.layout)
                    assert plan.fits(env.limit) or not out.fits(env.limit)
                    back += plan.fits(env.limit)
                action = env.random_action(rng, end=0)
                if action[0] == END or env.step(action)[2]:
                    break
        assert checked > 20 and back > 5
    finally:
        env.offload_where_over = False


@pytest.mark.parametrize("reward", ["best_so_far", "lagrangian"])
def test_several_attempts(env, reward):
    """END goes back to the first program and plan, rewriting is open again, the best program stays, and the episode ends
    at its last step only. Paid at each improvement: the sum is still that of the delivered program."""
    rng, first, phases = np.random.default_rng(5), env.reward, env.phases
    env.attempts, env.patience, env.reward, env.phases = True, 0, reward, "two_phase"
    try:
        restarts = 0
        for expr in (ROTATIONS, *PROGRAMS[4:7]):
            obs, _ = env.reset(options=dict(expression=expr, budget_share=0.4))
            start, total, open_, done = env.plan, 0.0, env.rewrite_mask().any(), False
            assert not obs["type_mask"][END] and len(obs["globals"]) == 15 and not obs["globals"][-2:].any()
            while not done:
                action = env.random_action(rng, end=0.0) if env._at_start() else env.random_action(rng, end=0.15)
                best, moved = env.best, not env._at_start()
                obs, reward_, done, _, info = env.step(action)
                total += reward_
                assert done == (env.steps >= env.max_steps) or not moved
                if action[0] == END and moved and not done:
                    restarts += 1
                    assert env.expression == expr and env.plan is start and env.best is best and env.rewrite_mask().any() == open_
                    assert reward_ == 0 and not obs["type_mask"][END]
            if reward == "best_so_far" and not env.failed:
                assert total == pytest.approx(100 * (np.exp(1 - env.best[1].time_ms / start.time_ms) - np.e ** 0), abs=1e-3)
        assert restarts > 5
    finally:
        env.attempts, env.patience, env.reward, env.phases = False, 15, first, phases


def test_an_attempt_ends_after_the_patience(env):
    """Without a better program for ``patience`` actions once planning has started, the next state is the first one; the best
    program stays."""
    rng, first, seen = np.random.default_rng(9), env.reward, 0
    env.attempts, env.patience, env.reward = True, 4, "best_so_far"
    try:
        for expr in (ROTATIONS, *PROGRAMS[4:7]):
            env.reset(options=dict(expression=expr, budget_share=0.4))
            start, idle, done = env.plan, 0, False
            while not done:
                known = env.best_score
                obs, _, done, _, info = env.step(env.random_action(rng, end=0))
                idle = 0 if env.best_score > known or not (env.planned or info["again"]) else idle + 1
                assert idle <= 4 and env.best[1].time_ms <= start.time_ms
                if info["again"] and not done:
                    seen, idle = seen + 1, 0
                    assert env.expression == expr and env.plan is start and obs["globals"][-1] == 0
                elif not done:
                    assert obs["globals"][-1] == pytest.approx(idle / 4) or env.plan is start
        assert seen > 8
    finally:
        env.attempts, env.patience, env.reward = False, 15, first


def test_remove_keys_baselines(env):
    """Each step removes one key and keeps the result; the two baselines never deliver worse than the first program."""
    from fhe_rl.agent_baselines import keep_rule, keys_then_guided, remove_keys
    from fhe_rl.agent_plan import Plan
    four = f"(VecAdd (VecAdd (<< {V} 1) (<< {V} 2)) (VecAdd (<< {V} 3) (<< {V} 4)))"
    for expr in (ROTATIONS, four):
        program = env._compile(expr)
        mb = env.useful_budget(program, 0.3)
        met = remove_keys(env, expr, mb)
        keys = [len(p.program.rotation_steps) for _, p in met]
        assert len(met) > 1 and keys == list(range(keys[0], keys[0] - len(met), -1))
        for e, _ in met[1:]:
            assert_same_result(expr, e)
        first = keep_rule(Plan.start(program, mb * MB), mb * MB)
        env.estimator.compilations = 0
        env.forget()
        found = keys_then_guided(env, expr, mb, 8, np.random.default_rng(0))[1]
        assert found.fits(mb * MB) and found.time_ms <= min(p.time_ms for _, p in met if p.fits(mb * MB)) + 1e-9 <= first.time_ms + 2e-9
        assert env.estimator.compilations <= 10         # the first program, then 8 steps


def test_program_signal_changes_no_sum(env):
    """The signal pays a new program at once, and the sum of an episode is the one without it: the best policy is the same."""
    rng, first = np.random.default_rng(6), env.reward
    env.program_signal, env.reward, paid = True, "best_so_far", 0
    try:
        for expr in (ROTATIONS, *PROGRAMS[1:8]):
            obs, _ = env.reset(options=dict(expression=expr, budget_share=0.3))
            start, total, failed, done = env.plan.time_ms, 0.0, 0, False
            assert obs["globals"][-1] == pytest.approx(env.first_program, abs=1e-5)
            while not done:
                action, best = env.random_action(rng, end=0.03), env.best_program
                _, reward, done, _, info = env.step(action)
                total, failed = total + reward, failed + info["undone"]
                assert env.best_program >= best and (env.best_program == best or action[0] in (REWRITE, DECOMPOSE_KEY))
                paid += env.best_program > best and not done and reward > 0
            assert total + failed == pytest.approx(100 * (np.exp(1 - env.best[1].time_ms / start) - 1), abs=1e-3)
        assert paid > 3
    finally:
        env.program_signal, env.reward = False, first


def test_rule_plans_every_program(env):
    """The reference: the plan is always that of the simple rule, for the first program and after each change."""
    from fhe_rl.agent_baselines import keep_rule
    from fhe_rl.agent_plan import Plan
    rng, phases, reward = np.random.default_rng(7), env.phases, env.reward
    env.rule_plans, env.phases, env.reward = True, "rewrite_only", "best_so_far"
    try:
        for expr in (ROTATIONS, *PROGRAMS[1:4]):
            env.reset(options=dict(expression=expr, budget_share=0.3))
            assert env.initial_ops == Plan.start(env.plan.program, env.limit).time_ms >= env.plan.time_ms
            for _ in range(15):
                ruled = keep_rule(Plan.start(env.plan.program, env.limit), env.limit)
                assert (env.plan.time_ms, env.plan.peak) == (ruled.time_ms, ruled.peak)
                action = env.random_action(rng, end=0)
                assert action[0] in (REWRITE, DECOMPOSE_KEY, END)
                if env.step(action)[2]:
                    break
    finally:
        env.rule_plans, env.phases, env.reward = False, phases, reward


def test_the_order_is_the_compiler_s_until_planning_starts(env):
    """A rewrite before any planning action starts from the order of the compiler, as the first program; after one, it keeps the plan."""
    rng, phases = np.random.default_rng(13), env.phases
    before = after = 0
    env.phases = "interleaved"
    try:
        for expr in (ROTATIONS, *PROGRAMS[2:6]):
            env.reset(options=dict(expression=expr, budget_share=0.2))
            for _ in range(30):
                action = env.random_action(rng, end=0)
                default, planned = env.plan.default_out, env.planned
                info = env.step(action)[4]
                if action[0] in (REWRITE, DECOMPOSE_KEY) and not info["undone"]:
                    before, after = before + (not planned), after + planned
                    if not planned:
                        assert env.plan.order == env.plan.program.first_order and set(env.plan.out) <= {default}
        assert before and after
    finally:
        env.phases = phases


def test_all_the_simple_methods_together(env):
    """Never worse than its parts that do not depend on chance, and its plan fits."""
    from fhe_rl.agent_baselines import remove_keys, together
    for expr in (ROTATIONS, PROGRAMS[4]):
        env.reset(options=dict(expression=expr, budget_share=0.4))
        mb = env.limit / 2**20
        found = together(env, expr, mb, 6, np.random.default_rng(0))[1]
        assert found.fits(env.limit)
        for largest in (False, True):
            assert found.time_ms <= min(p.time_ms for _, p in remove_keys(env, expr, mb, largest=largest) if p.fits(env.limit))
