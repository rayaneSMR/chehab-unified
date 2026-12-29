"""What the single agent (env_agent.py) must beat. No learning here, and only for comparison.

    keep_rule(plan, limit)      the simple rule: from the starting plan, keep in memory the interval that saves
                                the most, as long as it fits; the order does not change, nothing is rewritten
    rewrite_then_keep(...)      rewrite first, plan after: a search over the rewrites, where each program met is
                                planned by the simple rule. With as many rewrites as the agent has steps
    best_first(...)             the same, but guided: always a new rewrite of the best program that has one left.
                                Rewriting and planning are separate decisions, yet each program is judged with its plan
    remove_keys(...)            only DECOMPOSE_KEY, until no key can be removed: a few programs, no search
    keys_then_guided(...)       the same, then the guided search from the best program met. The one to beat on programs
                                with many rotations (28 December): the guided search alone rarely removes many keys
    together(...)               the best of all of them, with random walks of rewrites: the strongest one
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .agent_plan import EPS, Plan
from .env_agent import DECOMPOSE_KEY, REWRITE, rotations


def keep_rule(plan: Plan, limit: float) -> Plan:
    """``limit`` in bytes. The faster of two ways to choose the next interval to keep: the most time saved, or
    the most time saved per byte and operation. The same plan if it does not fit."""
    if not plan.fits(limit):
        return plan
    n, found = len(plan.order), [plan]
    for per_room in (False, True):
        memory, out = plan.memory.copy(), list(plan.out)
        copies = Counter(x.data for x, o in zip(plan.intervals, out) if o and x.data[0] == "res")
        while True:
            best = None
            for i, x in enumerate(plan.intervals):
                parts = x.covered(n)
                if not out[i] or any(memory[p].max(initial=0) + x.bytes > limit * (1 + EPS) for p in parts):
                    continue
                saved = x.bytes * (2 if copies.get(x.data) == 1 else 1)     # its copy out is not needed any more
                if per_room:
                    saved /= x.bytes * sum(max(0, p.stop - p.start) for p in parts)
                if best is None or saved > best[0]:
                    best = saved, i
            if best is None:
                break
            x = plan.intervals[best[1]]
            out[best[1]] = False
            copies[x.data] -= 1
            for p in x.covered(n):
                memory[p] += x.bytes
        found.append(Plan(plan.program, plan.order, {x.name: o for x, o in zip(plan.intervals, out)}, plan.default_out, plan.layout))
    return min(found, key=lambda p: p.time_ms)


def rewrite_then_keep(env, expr: str, budget_mb: float, steps: int, rng, climb: bool = False) -> tuple:
    """(expression, plan) of the fastest program found under the limit. ``climb``: go on from a new program only
    if it is not slower than the current one; else a random walk, which did better on the first 8 programs. Uses the environment only for its rules."""
    plan_of = lambda e: keep_rule(Plan.start(env._compile(e), env.limit), env.limit)
    env.reset(options=dict(expression=expr, budget=budget_mb))
    here = best = (expr, plan_of(expr))
    for _ in range(steps):
        env._set_state(*here)
        rewrites, keys = env.rewrite_mask(), np.argwhere(env.key_mask())
        rules = np.flatnonzero(rewrites.any(1))
        if not len(rules) + len(keys):
            break
        if len(keys) and (not len(rules) or rng.random() < 0.2):
            action = (DECOMPOSE_KEY, *keys[rng.integers(len(keys))])
        else:                           # a rule, then one of its matches: rare rules are tried as often as the others
            rule = rng.choice(rules)
            action = (REWRITE, rule, rng.choice(np.flatnonzero(rewrites[rule])))
        try:
            new = env._apply(*map(int, action))[0]
            new = (new, plan_of(new))
        except Exception:               # the program does not compile, or the rule failed: a lost step, as for the agent
            continue
        fits, time = new[1].fits(env.limit), new[1].time_ms
        if fits and time < best[1].time_ms:
            best = new
        if not climb or (fits and time <= here[1].time_ms * (1 + 1e-9)):
            here = new
    return best


def best_first(env, expr: str, budget_mb: float, steps: int, rng) -> tuple:
    """(expression, plan) of the fastest program found under the limit with ``steps`` rewrites. A program is as good as
    its time once planned by the simple rule; half of the rewrites start from the best program that still has an untried
    one, the others from the least rewritten one: the best rewrites are often slower at first."""
    plan_of = lambda e: keep_rule(Plan.start(env._compile(e), env.limit), env.limit)
    env.reset(options=dict(expression=expr, budget=budget_mb))
    left, plans, depth = {}, {expr: plan_of(expr)}, {expr: 0}
    value = lambda e: plans[e].time_ms if plans[e].fits(env.limit) else 1e9 + plans[e].peak

    def open_(e):
        env._set_state(e, plans[e])
        actions = [(REWRITE, *map(int, x)) for x in np.argwhere(env.rewrite_mask())] + [(DECOMPOSE_KEY, *map(int, x)) for x in np.argwhere(env.key_mask())]
        left[e] = [actions[i] for i in rng.permutation(len(actions))]

    open_(expr)
    for step in range(steps):
        ready = [e for e in left if left[e]]
        if not ready:
            break
        here = min(ready, key=(lambda e: (value(e), depth[e])) if step % 2 == 0 else (lambda e: (depth[e], value(e))))
        env._set_state(here, plans[here])
        try:
            new = env._apply(*left[here].pop())[0]
            if new in plans:
                continue
            plans[new] = plan_of(new)
        except Exception:               # as above: a lost step
            continue
        depth[new] = depth[here] + 1
        open_(new)
    best = min((e for e in plans if plans[e].fits(env.limit)), key=lambda e: (plans[e].time_ms, depth[e]), default=expr)
    return best, plans[best]


def remove_keys(env, expr: str, budget_mb: float, steps: int = 32, rng=None, largest: bool = False) -> list:
    """[(expression, plan)] of the programs met by removing one rotation key after the other, each planned by the simple
    rule. Always the rotation with the fewest uses (it adds the fewest rotations), then the largest, split near its middle.
    ``largest``: the largest rotation first, r = 1 + (r - 1) if it is legal: on the networks, one key is left instead of 3 or 4."""
    rule = lambda: keep_rule(Plan.start(env.plan.program, env.limit), env.limit)
    env.reset(options=dict(expression=expr, budget=budget_mb))
    met = [(expr, rule())]
    while len(met) <= steps and len(legal := np.argwhere(env.key_mask())):
        keys, count = env.key_steps(), rotations(env._tree())
        a, b = min(legal, key=(lambda x: (-keys[x[0]], keys[x[1]])) if largest else
                   (lambda x: (count[keys[x[0]]], -keys[x[0]], abs(keys[x[0]] - 2 * keys[x[1]]))))
        try:
            env._set_state(*env._apply(DECOMPOSE_KEY, int(a), int(b)))
        except Exception:                       # the program does not compile: the chain stops there
            break
        met.append((env.expression, rule()))
    return met


def keys_then_guided(env, expr: str, budget_mb: float, steps: int, rng) -> tuple:
    """(expression, plan). ``steps`` in all, as best_first: those left after remove_keys go to the guided search."""
    met = remove_keys(env, expr, budget_mb, steps)
    fits = [x for x in met if x[1].fits(env.limit)] or met[:1]
    best = min(fits, key=lambda x: x[1].time_ms)
    if steps >= len(met):
        found = best_first(env, best[0], budget_mb, steps - len(met) + 1, rng)
        best = min((best, found), key=lambda x: x[1].time_ms if x[1].fits(env.limit) else 1e9)
    return best


def random_walks(env, expr: str, budget_mb: float, steps: int, rng, length: int = 15) -> tuple:
    """(expression, plan). Random rewrites from the first program, ``length`` in a row, then again from the start, each program
    planned by the simple rule. It finds what needs several rewrites that are slower at first, which best_first often misses."""
    rule = lambda: keep_rule(Plan.start(env.plan.program, env.limit), env.limit)
    env.reset(options=dict(expression=expr, budget=budget_mb))
    start = env.plan
    best = (expr, rule())
    for step in range(steps):
        if step % length == 0:
            env._set_state(expr, start)
        legal = {k: m for k, m in ((REWRITE, np.argwhere(env.rewrite_mask())), (DECOMPOSE_KEY, np.argwhere(env.key_mask()))) if len(m)}
        if not legal:
            env._set_state(expr, start)
            continue
        kind = int(rng.choice(list(legal)))
        of_first = legal[kind][legal[kind][:, 0] == rng.choice(np.unique(legal[kind][:, 0]))]       # the rule, then its place
        try:
            env._set_state(*env._apply(kind, *map(int, rng.choice(of_first))))
        except Exception:                       # as above: a lost step
            continue
        plan = rule()
        if plan.fits(env.limit) and (not best[1].fits(env.limit) or plan.time_ms < best[1].time_ms):
            best = env.expression, plan
    return best


def together(env, expr: str, budget_mb: float, steps: int, rng) -> tuple:
    """(expression, plan): the best of all the methods without learning. The keys removed in both orders, then ``steps`` rewrites:
    half guided, half random walks. The strongest opponent of the agent (29 December)."""
    found = [x for largest in (False, True) for x in remove_keys(env, expr, budget_mb, largest=largest)]
    found += [best_first(env, expr, budget_mb, steps - steps // 2, rng), random_walks(env, expr, budget_mb, steps // 2, rng)]
    return min(found, key=lambda x: x[1].time_ms if x[1].fits(env.limit) else 1e9 + x[1].peak)
