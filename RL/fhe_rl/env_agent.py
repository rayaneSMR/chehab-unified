"""The environment of the single agent that rewrites the program AND plans its memory, in one episode.

Six actions, chosen as (type, first, second):

    type             first                     second
    0 REWRITE        rule                      which match of the rule
    1 DECOMPOSE_KEY  rotation step r           step a: every rotation by r becomes one by a, then one by r - a
    2 OFFLOAD        interval                  -            the data leaves the fast memory during it
    3 KEEP           interval                  -            the data stays in the fast memory during it
    4 REORDER        operation (its position)  its new position
    5 END            -                         -

The state is the expression, the program the compiler makes of it, and a complete plan (agent_plan.py: an
order and a decision per interval). No planner: only the actions change the plan. The aim is the lowest
time, transfers included, with the peak memory of the plan within the budget of the episode.

DECOMPOSE_KEY needs a key for r, a and r - a: it removes the key r and adds none.

Everything the policy needs to mask illegal actions is in the observation: type_mask, rewrite_mask,
key_mask, interval_mask (OFFLOAD, KEEP) and places (REORDER: first and last legal position, per operation).

Options tested one by one (off: the agent of the first trainings):
    offload_where_over  over the limit, OFFLOAD only the intervals that contain an operation over the limit
    attempts            END starts again from the first program, until the last step; the best program is delivered. An
                        attempt also ends after ``patience`` actions without a better program (0: never)
    program_signal      a new program is paid at once for what it is worth: 100 x the improvement of the best score that the
                        simple rule reaches with a program of the episode. All of it is taken back at the end, so that the
                        sum over an episode, and the best policy, stay the same (potential-based shaping, no discount).
                        The rule gives a signal during the training only: every decision stays the agent's
    rule_plans          NOT the single agent, a reference to measure what it adds: the simple rule plans every program,
                        the agent only rewrites. To use with phases="rewrite_only"

Reward ($FHE_RL_AGENT_REWARD or ``reward``):
    lagrangian   (default) the reward of the current agent, on the time of the plan: the relative gain at
                 each step and 100 x the total gain at the end. The memory comes from the multiplier of
                 algos/lagrangian_pid.py, or of lagrangian_violation.py, which read constraint_value and budget
                 in the infos. ``judge``: the program that the end of the episode judges, for the gain and the memory.
                     delivered  (default) the fastest state met that fits, the one delivered: moving away from a good
                                program loses nothing. The last state only if none fits
                     last       the last state, as in the current agent
    best_so_far  100 x the improvement of the best score seen in the episode: exp(relative gain) if the
                 plan fits, minus the relative excess of memory if not. No multiplier.
An action that is illegal, or whose program does not compile, changes nothing and costs 1.

Budgets are those of the current agent: relative to the memory of the compiler's program, without a plan. With
``useful_budgets``, they are drawn where they matter: from the smallest memory of the first program (everything
out), so that a plan always fits at the start, to twice the memory it takes with everything in, because the
fastest programs need more memory than the first one, for their rotation keys. Half of the budgets drawn are below
the memory with everything in: above it, the first program has nothing to plan, only rewriting can help. With
``low_share``, this part is drawn in the lower half of the range instead (shares 0 to 0.5), where rewriting and planning
interact (Claude outputs/Research_iteration_5/04_Optimization_opportunity.md), and the rest in the upper half.

Five restrictions, from the study of the first trainings (Claude outputs/Agent_training_analysis.md), each with
an option to remove it:
    keep_fits    KEEP only if the data fits. No plan is lost: from a plan that fits to another one, offload first,
                 then keep; offloading never adds memory. The other actions can still go over the budget.
    no_return    OFFLOAD and KEEP never go back to a plan already seen in the episode for the same program.
    hide_idle    the rules of IDLE_RULES, which never changed a compiled program (a -> a + 0...), are not offered.
    short_only   OFFLOAD only if memory is short: the plan is over the budget, or some data that is out cannot be
                 kept. Else everything can still be kept, one after the other until memory is short. And REORDER
                 only if some data is out or the plan is over the budget: else no order can be faster.
    hide_failed  a rewrite that failed (does not compile, over max_ops, max_chars or max_seconds) is not offered again for this
                 program in the episode.

``phases``: which kinds of decisions can follow each other, for the comparisons. Only the masks differ.
    interleaved  (default) the agent: any action at any time
    two_phase    rewriting first: after the first OFFLOAD, KEEP or REORDER, no REWRITE and no DECOMPOSE_KEY
    plan_only    no REWRITE, no DECOMPOSE_KEY;  rewrite_only: only them
Tests: tests/test_agent_plan.py, tests/test_env_agent.py. The current agent (env_unified.py) is unchanged.
"""
from __future__ import annotations

import os
import threading
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pytrs import Const, Op, expr_to_str, parse_sexpr
from pytrs.cost import keys_cost
from pytrs.rewrite_rule import ROTATION_RULE_TYPES, vector_lengths_consistent

from .agent_plan import EPS, KINDS, CompiledProgram, Plan, UnsupportedProgram
from .compiled_memory import MB, CompiledMemoryEstimator
from .env_unified import _APPLY_RULE_TIMEOUT_S, EstimateError, _apply_rule_with_timeout, fheEnvUnified

ACTIONS = ("REWRITE", "DECOMPOSE_KEY", "OFFLOAD", "KEEP", "REORDER", "END")
REWRITE, DECOMPOSE_KEY, OFFLOAD, KEEP, REORDER, END = range(6)
REWARDS = ("lagrangian", "best_so_far")
JUDGES = ("delivered", "last")
PHASES = ("interleaved", "two_phase", "plan_only", "rewrite_only")
DATA = ("key", "in", "pt", "res")

# 24,408 of the 26,926 rewrites of a first training, none of which changed the program the compiler makes. To check
# again with other programs: such a rule could prepare another one.
IDLE_RULES = frozenset("""add--a-0+-a add-0 add-0-0+0 add-0-2 add-a*b-0+a*b add-a-a+0 add-a-b-0+a-b comm-factor-1 comm-factor-2
    comm-factor-3 comm-factor-4 mul-0 mul-0-0*0 mul-0-2 mul-1 mul-1-2 mul-a+b-1-a+b mul-a-a*1 mul-a-b-1-a-b neg-0-0+0
    sub--a-0--a sub-0 sub-0-0-0 sub-0-2 sub-a*b-0-a*b sub-a+b-0-a+b sub-a-a-0""".split())

# Columns of the observation's tables. Sizes and memory are relative to the budget (without a limit: to
# the peak of the starting plan). Positions of operations are those of the current order.
GLOBALS = ("log2 budget / largest need", "log2 budget / memory with everything in", "peak / budget - 1", "fits",
           "time / starting time", "share of transfers in the time", "log2 time of the largest key / mean operation",
           "steps left", "best score so far", "default is out", "no limit", "operations / max", "rotation steps / max")
EXTRA = {"attempts": "planning has started, share of the patience used", "program_signal": "best score of the simple rule so far"}      # with these options
OPS = (*KINDS, "position", "level", "share of the computation", "need", "memory - 1", "over the budget")
INTERVALS = (*DATA, "out", "wraps", "start", "end", "bytes", "smallest free memory inside")
KEYS = ("step / largest step", "has a key", "log2 number of rotations")


# ------------------------------------------------------------------------------- rotations of an expression

def rotations(tree) -> dict:
    """{step: number of rotations by it} in an expression."""
    found, stack = {}, [tree]
    while stack:
        e = stack.pop()
        if isinstance(e, Op):
            if e.op == "<<":
                step = int(e.args[1].value)
                found[step] = found.get(step, 0) + 1
                stack.append(e.args[0])
            else:
                stack.extend(e.args)
    return found


def split_rotations(tree, step: int, part: int):
    """The expression with every rotation by ``step`` made of one by ``part``, then one by the rest."""
    if not isinstance(tree, Op):
        return tree
    if tree.op == "<<":
        inner, by = split_rotations(tree.args[0], step, part), int(tree.args[1].value)
        if by != step:
            return Op("<<", [inner, tree.args[1]])
        return Op("<<", [Op("<<", [inner, Const(part)]), Const(step - part)])
    return Op(tree.op, [split_rotations(a, step, part) for a in tree.args])


def derotate(tree, rule):
    """What a de-rotate rule (<< x k -> smaller steps) makes of the whole expression, in one pass. The rule itself
    changes one rotation, searches the whole expression again, and so on until none is left: seconds for a network."""
    if not isinstance(tree, Op):
        return tree
    new = Op(tree.op, [derotate(a, rule) for a in tree.args])
    return (rule.apply(new) or new) if tree.op == "<<" else new


# ------------------------------------------------------------------------------------------ the environment

class AgentEstimator(CompiledMemoryEstimator):
    """The memory estimator as it is, which also gives the compiled program of each expression. The compiler is stopped
    after ``max_seconds``: the program then counts as one that does not compile."""

    def __init__(self, *args, repeated: bool = True, cache_size: int = 4_000, max_ops: int = 512, max_seconds: float = 60, **kwargs):
        super().__init__(*args, cache_size=cache_size, **kwargs)
        self.repeated, self.max_ops, self.max_seconds, self.compilations = repeated, max_ops, max_seconds, 0

    def _stop(self):
        process = self.server.proc
        if process is not None:
            process.kill()              # its reader gets an end of file: CompileError, and a new process for the next program

    def program(self, expr):
        self.compilations += 1          # the effort of a method
        timer = threading.Timer(self.max_seconds, self._stop)
        timer.daemon = True
        timer.start()
        try:
            self._last = super().program(expr)
        finally:
            timer.cancel()
        return self._last

    def details(self, expr) -> dict:
        found = super().details(expr)       # raises CompileError; compiles only if not cached
        if "agent" not in found:
            try:
                operations = sum(t["role"] == "op" for t in self._last["terms"])
                if operations > self.max_ops:       # before the rest, which would take long
                    raise UnsupportedProgram(f"too large: {operations} operations")
                found["agent"] = CompiledProgram(self._last, self.repeated)
            except Exception as e:          # kept: self._last is only this program's now
                found["agent"] = e
        return found

    def compiled(self, expr: str) -> CompiledProgram:
        program = self.details(expr)["agent"]
        if isinstance(program, Exception):
            raise program
        return program


class FastSearch(fheEnvUnified):
    """The same matches of the rules as env_unified, in the same order, found faster."""

    def _find_matches(self, rule, tree):
        """The matches of env_unified, in the same order. For the ordinary rules, the program is walked once for
        all of them, and only the nodes with the operator of the rule are compared with it."""
        if rule.rule_type == "de-rotate":
            steps = self._derotate_steps(tree)
            if steps is None:
                return super()._find_matches(rule, tree)
            return [([], tree)] if rule.lhs.expr.args[1].value in steps else []
        if rule.rule_type.startswith("vectorize"):      # in the original order: the paths, sorted
            found = [(list(path), node) for path, node in sorted(self._by_operator(rule, tree).get("Vec", ()), key=lambda x: x[0])
                     if rule.apply(node) is not None]
            if rule.rule_type in ROTATION_RULE_TYPES:
                found = [(path, node) for path, node in found if vector_lengths_consistent(rule._apply_via_path(tree, path))]
            return found
        pattern = rule.lhs.expr if rule.rule_type not in self._NON_REGULAR_RULE_TYPES else None
        if not isinstance(pattern, Op):
            return super()._find_matches(rule, tree)
        found = []
        for path, node in self._by_operator(rule, tree).get(pattern.op, ()):
            if rule.lhs.match(node) is not None:
                found.append((list(path), node))
                if len(found) >= self.max_positions:
                    break
        return found

    def _by_operator(self, rule, tree) -> dict:
        """{operator: [(path, node)]}, walked once per expression, whatever the rule."""
        if getattr(self, "_nodes", (None,))[0] is not tree:
            by_op, queue = {}, deque([((), tree)])
            while queue:
                path, node = queue.popleft()
                if isinstance(node, Op):
                    by_op.setdefault(node.op, []).append((path, node))
                    # as env_unified: never into the step of a rotation, nor into the rotated copy of x op (x << k)
                    if node.op == "<<" or (node.op in ("VecAdd", "VecMul", "VecMinus") and any(r.lhs.match(node) is not None for r in rule.rotation_rules)):
                        queue.append((path + (0,), node.args[0]))
                    else:
                        queue.extend((path + (i,), child) for i, child in enumerate(node.args))
            self._nodes = tree, by_op
        return self._nodes[1]

    def _derotate_steps(self, tree):
        """The steps of the rotations: a de-rotate rule applies, once and to the whole expression, if its step is one
        of them. None for an expression where this could be wrong, left to the original search: malformed, or with an
        operation of more than two vectors."""
        if getattr(self, "_steps", (None,))[0] is not tree:
            steps, stack = set(), [(tree, False)]
            while stack and steps is not None:
                e, inside = stack.pop()
                if not isinstance(e, Op):
                    continue
                if e.op == "<<":
                    if not isinstance(e.args[0], Op) or not (inside or e.validate_expression()):
                        steps = None
                        break
                    steps.add(e.args[1].value)
                    inside = True
                elif e.op in ("VecAdd", "VecMul", "VecMinus") and len(e.args) != 2:
                    steps = None
                    break
                stack.extend((a, inside) for a in e.args)
            self._steps = tree, steps
        return self._steps[1]


class fheEnvAgent(FastSearch):
    def __init__(self, rules_list, expressions, *args, reward=None, repeated=True, max_steps=150, max_ops=512,
                 max_intervals=512, max_keys=32, memory_backend=None, record_states=False,
                 useful_budgets=False, keep_fits=True, no_return=True, hide_idle=True, short_only=True, hide_failed=True, max_embedded=10_000,
                 max_cached=300, max_chars=200_000, max_seconds=60, phases="interleaved", low_share=None, judge="delivered",
                 offload_where_over=False, attempts=False, patience=15, program_signal=False, rule_plans=False, **kwargs):
        if os.environ.get("FHE_RL_PLANNER", "off") != "off":
            raise ValueError("this environment has no planner: unset FHE_RL_PLANNER")
        self.reward = reward or os.environ.get("FHE_RL_AGENT_REWARD", "lagrangian")
        if self.reward not in REWARDS:
            raise ValueError(f"the reward must be one of {REWARDS}, not {self.reward!r}")
        if phases not in PHASES:
            raise ValueError(f"phases must be one of {PHASES}, not {phases!r}")
        if judge not in JUDGES:
            raise ValueError(f"judge must be one of {JUDGES}, not {judge!r}")
        self.phases, self.planned, self.low_share, self.judge = phases, False, low_share, judge
        self.offload_where_over, self.attempts, self.program_signal, self.rule_plans = offload_where_over, attempts, program_signal, rule_plans
        self.patience, self.idle = patience, 0
        if program_signal and reward not in (None, "best_so_far"):
            raise ValueError("program_signal is defined for the reward best_so_far")
        if kwargs.setdefault("constraint_metric", "mem") != "mem":
            raise ValueError("this environment plans the memory: constraint_metric must be 'mem'")
        kwargs.setdefault("pref_list", [[1.0, 0.0]])        # time only: the keys count through the memory
        self.keep_fits, self.no_return, self.max_embedded = keep_fits, no_return, max_embedded
        self.short_only, self.hide_failed, self.failed = short_only, hide_failed, {}
        super().__init__({k: r for k, r in rules_list.items() if k != "END" and not (hide_idle and k in IDLE_RULES)}, expressions, *args,
                         memory_backend=memory_backend, **kwargs)
        self.estimator.close()
        self.estimator = self.noise_estimator = AgentEstimator(
            backend=memory_backend or os.environ.get("FHE_RL_MEMORY_BACKEND", "lattigo"), repeated=repeated, cache_size=max_cached,
            max_ops=max_ops, max_seconds=max_seconds)
        self.max_chars = max_chars
        # What is kept to go faster, per environment. The sizes of env_unified filled 6 GB with the networks.
        self._MASK_CACHE_MAX, self._EMB_CACHE_MAX = 2_000, 5_000
        self.max_steps, self.max_ops, self.max_intervals, self.max_keys = max_steps, max_ops, max_intervals, max_keys
        self.useful_budgets = useful_budgets
        self.record_states = record_states      # the whole state in the infos, for agent_log.py
        self.rule_names = list(self.rules)
        first = max(len(self.rule_names), max_ops, max_intervals, max_keys)
        second = max(self.max_positions, max_ops, max_keys)
        self.action_space = spaces.MultiDiscrete([len(ACTIONS), first, second])
        table = lambda *shape: spaces.Box(-20.0, 20.0, shape, np.float32)
        mask = lambda *shape: spaces.Box(0, 1, shape, np.int8)
        index = lambda *shape: spaces.Box(-1, first, shape, np.int32)       # -1: none
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, (self.embedding_dim,), np.float32),
            "globals": table(len(GLOBALS) + 2 * self.attempts + self.program_signal),        # + EXTRA
            "ops": table(max_ops, len(OPS)),                      # in the current order
            "op_operands": index(max_ops, 2),                     # positions of the results it uses
            "intervals": table(max_intervals, len(INTERVALS)),
            "interval_ops": index(max_intervals, 2),              # positions of the operations at its two ends
            "interval_key": index(max_intervals),                 # row in keys, if its data is a rotation key
            "keys": table(max_keys, len(KEYS)),                   # one row per rotation step of the expression
            "type_mask": mask(len(ACTIONS)),
            "rewrite_mask": mask(len(self.rule_names), self.max_positions),
            "key_mask": mask(max_keys, max_keys),
            "interval_mask": mask(2, max_intervals),              # OFFLOAD, KEEP
            "places": index(max_ops, 2),
        })

    # ------------------------------------------------------------------------------------------- episode

    def forget(self):
        """Empty what is kept from the programs already met, to measure the effort of a method alone."""
        self.estimator._cache.clear()
        self._mask_cache.clear()
        self._emb_cache.clear()

    def _compile(self, expr: str) -> CompiledProgram:
        """Raises EstimateError if the program does not compile, has no time model, or is too large."""
        try:
            program = self.estimator.compiled(expr)
            if len(program.first_order) > self.max_ops or program.max_intervals > self.max_intervals:
                raise UnsupportedProgram(f"too large: {len(program.first_order)} operations, "
                                         f"up to {program.max_intervals} intervals")
            return program
        except Exception as e:
            self.estimate_failures += 1
            raise EstimateError(f"{type(e).__name__}: {e}"[:300]) from e

    def reset(self, seed=None, options=None):
        """options: expression, budget (MB, None for no limit) or budget_ratio, as in env_unified, or
        budget_share: 0 for the smallest memory of the program, 1 for twice that of the plan with everything in."""
        gym.Env.reset(self, seed=seed)
        options = options if isinstance(options, dict) else {}
        self.current_index = getattr(self, "current_index", 0)
        explicit = "expression" in options
        for _ in range(1 if explicit else len(self.expressions)):
            if explicit:
                expr = options["expression"]
            else:
                expr = self.expressions[self.current_index]
                self.current_index = (self.current_index + 1) % len(self.expressions)
            try:
                program = self._compile(expr)
                break
            except EstimateError as e:
                if explicit:
                    raise EstimateError(f"cannot plan {expr[:200]}: {e}") from e
                self.skipped_expressions += 1
        else:
            raise EstimateError(f"none of the {len(self.expressions)} expressions can be planned")
        self.initial_constraint = self.estimator.estimate(expr)     # the reference of the relative budgets
        share = options.get("budget_share")
        if self.useful_budgets and not options.keys() & {"budget", "budget_ratio", "budget_share"}:
            if self.np_random.random() < self.unconstrained_share:
                options = {"budget": None}
            else:
                # Half below the memory with everything in, half above; uniform on the logarithmic scale in each.
                limit, part = (self.full_share(program), 0.5) if self.low_share is None else (0.5, self.low_share)
                low, high = (0.0, limit) if self.np_random.random() < part else (limit, 1.0)
                share = low + (high - low) * self.np_random.random()
        self._set_relative_budget(options if share is None else {"budget": self.useful_budget(program, share)})
        self.limit = self.budget * MB
        self.steps, self.idle, self.episode_count = 0, 0, self.episode_count + 1
        self.current_w, self.current_mode_name = self.pref_list[0], "TIME"
        self._last_r_vec = np.zeros(2, dtype=np.float32)
        self.initial_expression, self.seen, self.failed, self.planned = expr, {}, {}, False
        self._set_state(expr, Plan.start(program, self.limit))
        self.initial_ops = self.initial_cost = self.plan.time_ms
        if self.rule_plans:
            self._set_state(expr, self._ruled(program))
        self.start_plan = self.plan
        self.initial_keys = self.curr_keys
        self.scale = self.plan.peak if self._unconstrained() else self.limit    # of the observation's sizes
        self.best = None                    # the fastest state of the episode that fits: what is delivered
        self.best_score = self.score()
        self.top = (self.expression, self.plan)     # the state with the best score: the delivered one, or the least over the limit
        self._remember()
        if self.program_signal:
            self.first_program = self.best_program = self._program_score()
        return self._get_obs(), self._step_info(0.0)

    def _ruled(self, program: CompiledProgram) -> Plan:
        """The plan of the simple rule (agent_baselines.py) for a program, in the compiler's order."""
        from .agent_baselines import keep_rule
        return keep_rule(Plan.start(program, self.limit), self.limit)

    def _program_score(self) -> float:
        """The score of the current program once planned by the simple rule."""
        return self.score(self._ruled(self.plan.program))

    @staticmethod
    def useful_budget(program: CompiledProgram, share: float) -> float:
        """MB. On a logarithmic scale, as the other budgets."""
        least, most = fheEnvAgent._extremes(program)
        return least * (2 * most / least) ** share

    @staticmethod
    def full_share(program: CompiledProgram) -> float:
        """The share of useful_budget from which the first program fits with everything in."""
        least, most = fheEnvAgent._extremes(program)
        return float(np.log(most / least) / np.log(2 * most / least))

    @staticmethod
    def _extremes(program: CompiledProgram) -> tuple:
        """MB: the peaks of the compiler's order with everything out, then with everything in."""
        return tuple(Plan(program, program.first_order, {}, out).peak / MB for out in (True, False))

    def _set_state(self, expr: str, plan: Plan):
        self.expression, self.plan = expr, plan
        self._out = sum(1 << i for i, out in enumerate(plan.out) if out)        # what is out, as one number
        self.seen.setdefault((expr, plan.order), set()).add(self._out)
        self._intervals_mask = None
        self.curr_constraint = plan.peak / MB
        self.curr_ops = self.current_cost = plan.time_ms            # C_exec: ms, transfers included
        self.curr_keys = keys_cost(self._tree())

    def _tree(self):
        if getattr(self, "_parsed", (None,))[0] != self.expression:
            self._parsed = (self.expression, parse_sexpr(self.expression))
        return self._parsed[1]

    def _remember(self):
        if self.plan.fits(self.limit) and (self.best is None or self.plan.time_ms < self.best[1].time_ms):
            self.best = (self.expression, self.plan)

    def score(self, plan=None) -> float:
        plan = plan or self.plan
        if plan.fits(self.limit):
            return float(np.exp((self.initial_ops - plan.time_ms) / self.initial_ops))
        return -(plan.peak - self.limit) / self.limit

    # ------------------------------------------------------------------------------------------- actions

    def _embed_expression(self, expr: str) -> np.ndarray:
        """Zeros for a very long expression: the embedding takes seconds, and the tables describe the program."""
        return super()._embed_expression(expr) if len(expr) <= self.max_embedded else np.zeros(self.embedding_dim, np.float32)

    def rewrite_mask(self) -> np.ndarray:
        """[rule, match]: 1 if the rule has this match in the expression."""
        found = self._mask_cache.get(self.expression)
        if found is None:
            found = np.zeros((len(self.rule_names), self.max_positions), np.int8)
            for i, name in enumerate(self.rule_names):
                try:
                    found[i, :len(self._find_matches(self.rules[name], self._tree()))] = 1
                except Exception:           # as in env_unified: the rule is not offered
                    continue
            if len(self._mask_cache) >= self._MASK_CACHE_MAX:
                self._mask_cache.clear()
            self._mask_cache[self.expression] = found
        return self._without_failed(REWRITE, found.copy())

    def _can(self, planning: bool) -> bool:
        """Whether the phases allow a decision on the plan, or on the program, now."""
        return self.phases == "interleaved" or (self.phases != "rewrite_only" if planning else
                                                self.phases == "rewrite_only" or (self.phases == "two_phase" and not self.planned))

    def _without_failed(self, kind: int, mask: np.ndarray) -> np.ndarray:
        if not self._can(planning=False):
            return np.zeros_like(mask)
        for k, a, b in self.failed.get(self.expression, ()):
            if k == kind:
                mask[a, b] = 0
        return mask

    def key_steps(self) -> list:
        """The rotation steps of the expression (positive), the rows of DECOMPOSE_KEY."""
        return sorted(s for s in rotations(self._tree()) if s > 0)[:self.max_keys]

    def key_mask(self) -> np.ndarray:
        """[r, a]: 1 if r, a and r - a have a key. a <= r - a: the other order is the same."""
        steps, mask = self.key_steps(), np.zeros((self.max_keys, self.max_keys), np.int8)
        have = self.plan.program.rotation_steps & set(steps)
        for i, r in enumerate(steps):
            for j, a in enumerate(steps):
                mask[i, j] = r in have and a in have and 0 < a <= r - a and r - a in have
        return self._without_failed(DECOMPOSE_KEY, mask)

    def interval_mask(self) -> np.ndarray:
        """[OFFLOAD or KEEP, interval]."""
        if self._intervals_mask is None:
            mask, plan, room = np.zeros((2, self.max_intervals), np.int8), self.plan, self.limit * (1 + EPS)
            seen = self.seen[self.expression, plan.order] if self.no_return else ()
            short = not self.short_only or not plan.fits(self.limit)
            for i, (x, out) in enumerate(zip(plan.intervals, plan.out)):
                fits = not out or all(plan.memory[p].max(initial=0.0) + x.bytes <= room for p in x.covered(len(plan.order)))
                short = short or not fits
                mask[int(out), i] = (fits or not self.keep_fits) and self._out ^ (1 << i) not in seen
            if self.offload_where_over and not plan.fits(self.limit):
                over, n = plan.memory > room, len(plan.order)
                helps = np.array([any(over[p].any() for p in x.covered(n)) for x in plan.intervals], bool)
                if (mask[0, :len(helps)] * helps).any():        # else every choice stays: never a dead end
                    mask[0, :len(helps)] *= helps
            if not short:
                mask[0] = 0
            if not self._can(planning=True):
                mask[:] = 0
            self._intervals_mask = mask
        return self._intervals_mask.copy()

    def _order_matters(self) -> bool:
        return self._can(planning=True) and (not self.short_only or any(self.plan.out) or not self.plan.fits(self.limit))

    def places(self) -> np.ndarray:
        """[operation]: its first and last legal positions; (-1, -1) if it cannot move."""
        places = np.full((self.max_ops, 2), -1, np.int32)
        for i in range(len(self.plan.order) if self._order_matters() else 0):
            first, last = self.plan.places(i)
            if first < last:
                places[i] = first, last
        return places

    def masks(self) -> dict:
        m = dict(rewrite_mask=self.rewrite_mask(), key_mask=self.key_mask(), interval_mask=self.interval_mask(),
                 places=self.places())
        m["type_mask"] = np.array([m["rewrite_mask"].any(), m["key_mask"].any(), *m["interval_mask"].any(1),
                                   (m["places"][:, 0] >= 0).any(), True], np.int8)
        if self.attempts and self._at_start() and m["type_mask"][:END].any():
            m["type_mask"][END] = 0             # nothing to start again
        return m

    def _at_start(self) -> bool:
        return self.expression == self.initial_expression and self.plan is self.start_plan

    def is_legal(self, action) -> bool:
        kind, a, b = (int(x) for x in action)
        if kind == END:
            return True
        if kind == REORDER:
            if not 0 <= a < len(self.plan.order) or b == a or not self._order_matters():
                return False
            first, last = self.plan.places(a)
            return first <= b <= last
        if kind in (OFFLOAD, KEEP):
            return 0 <= a < len(self.plan.out) and bool(self.interval_mask()[kind - OFFLOAD, a])
        mask = {REWRITE: self.rewrite_mask, DECOMPOSE_KEY: self.key_mask}.get(kind)
        mask = mask() if mask else np.zeros((0, 0))
        return 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and bool(mask[a, b])

    def random_action(self, rng, end: float = 0.02) -> tuple:
        """A legal action: its type first, uniformly (END with probability ``end``), then its parameters."""
        m = self.masks()
        types = [k for k in range(END) if m["type_mask"][k]]
        if not types or rng.random() < end:
            return END, 0, 0
        kind = int(rng.choice(types))
        if kind == REORDER:
            a = int(rng.choice(np.flatnonzero(m["places"][:, 0] >= 0)))
            first, last = m["places"][a]
            return kind, a, int(rng.choice([p for p in range(first, last + 1) if p != a]))
        if kind in (OFFLOAD, KEEP):
            return kind, int(rng.choice(np.flatnonzero(m["interval_mask"][kind - OFFLOAD]))), 0
        a, b = rng.choice(np.argwhere(m["rewrite_mask" if kind == REWRITE else "key_mask"]))
        return kind, int(a), int(b)

    def _data(self, data: tuple) -> str:
        what = {"key": "key", "in": "input", "pt": "plaintext", "res": "result of operation"}[data[0]]
        return f"{what} {self.plan.position[data[1]] if data[0] == 'res' else data[1]}"

    def state(self) -> dict:
        """The whole state, in words and numbers. Operations are in the order of the plan, numbered from 0."""
        plan, operations = self.plan, []
        for k, i in enumerate(plan.order):
            step = next((d[1] for d in plan.layout.at[k] if d[0] == "key"), "") if plan.program.kind[i] == "rotate" else ""
            operations.append([f"{plan.program.kind[i]} {step}".strip(), [plan.position[d] for d in plan.program.deps[i]]])
        return dict(expression=self.expression, time_ms=round(plan.time_ms, 4), compute_ms=round(plan.program.compute_ms, 4),
                    moved_mb=round(plan.moved / MB, 3), peak_mb=round(plan.peak / MB, 3), fits=bool(plan.fits(self.limit)),
                    operations=operations, memory_mb=[round(float(m) / MB, 2) for m in plan.memory],
                    intervals=[[self._data(x.data), x.start, x.end, x.wraps, round(x.bytes / MB, 2), "out" if out else "in"]
                               for x, out in zip(plan.intervals, plan.out)])

    def describe(self, action) -> str:
        """An action in words, in the current state (positions of operations are those of the current order)."""
        kind, a, b = (int(x) for x in action)
        if not self.is_legal((kind, a, b)):
            return f"{ACTIONS[kind]} {a} {b} (illegal)"
        if kind == REWRITE:
            return f"REWRITE {self.rule_names[a]}, match {b + 1}"
        if kind == DECOMPOSE_KEY:
            steps = self.key_steps()
            return f"DECOMPOSE_KEY rotation {steps[a]} = {steps[b]} + {steps[a] - steps[b]}"
        if kind in (OFFLOAD, KEEP):
            x = self.plan.intervals[a]
            return (f"{ACTIONS[kind]} {self._data(x.data)} ({x.bytes / MB:.1f} MB) between operations {x.start} and {x.end}"
                    f"{' of the next run' if x.wraps else ''}")
        if kind == REORDER:
            return f"REORDER {self.plan.program.kind[self.plan.order[a]]} from {a} to {b}"
        return ACTIONS[kind]

    def _apply(self, kind: int, a: int, b: int) -> tuple:
        """(expression, plan) after a legal action. Raises if the new program cannot be compiled."""
        if kind in (OFFLOAD, KEEP):
            return self.expression, self.plan.decide(a, kind == OFFLOAD)
        if kind == REORDER:
            return self.expression, self.plan.move(a, b)
        if kind == REWRITE:
            rule = self.rules[self.rule_names[a]]
            tree = parse_sexpr(self.expression)     # its own copy: a rule could modify it
            path, _ = self._find_matches(rule, tree)[b]
            if rule.rule_type == "de-rotate" and self._derotate_steps(tree) is not None:
                tree = derotate(tree, rule)
            else:
                tree = _apply_rule_with_timeout(rule, tree, path, _APPLY_RULE_TIMEOUT_S)
        else:
            steps = self.key_steps()
            tree = split_rotations(self._tree(), steps[a], steps[b])
        expr = expr_to_str(tree)
        if len(expr) > self.max_chars:      # a rule that copies its operands can double the expression, again and again
            raise UnsupportedProgram(f"too long: {len(expr):,} characters")
        program = self._compile(expr)
        # Before the first planning action there is no plan to keep: the compiler's order, as at the start. The order carried
        # from the program before could cost 10% to 18% of the time at small limits, after the removal of the keys.
        return expr, self.plan.carry(program) if self.planned else Plan(program, program.first_order, {}, self.plan.default_out)

    def step(self, action):
        kind, a, b = (int(x) for x in action)
        self.steps += 1
        before = self.state() if self.record_states and self.steps == 1 else None
        invalid, action = not self.is_legal((kind, a, b)), self.describe((kind, a, b))
        old_time, old_best = self.curr_ops, self.best_score
        again = self.attempts and kind == END and not self._at_start() and self.steps < self.max_steps
        if again:
            self._start_again()
        elif not invalid and kind != END:
            try:
                new = self._apply(kind, a, b)
                self.planned |= kind in (OFFLOAD, KEEP, REORDER)
                if self.rule_plans and kind in (REWRITE, DECOMPOSE_KEY):
                    new = new[0], self._ruled(new[1].program)
                self._set_state(*new)
            except Exception as e:          # does not compile, too large, or the rule failed or timed out
                invalid = True
                if self.hide_failed:
                    self.failed.setdefault(self.expression, set()).add((kind, a, b))
                if self.verbose:
                    print(f"[env] {ACTIONS[kind]} {a} {b} undone: {type(e).__name__}: {e}", flush=True)
        self._remember()
        if self.score() > self.best_score:
            self.best_score, self.top = self.score(), (self.expression, self.plan)
        terminated = (kind == END and not again) or self.steps >= self.max_steps
        if self.reward == "best_so_far":
            reward = 100.0 * (self.best_score - old_best) - float(invalid)
            if self.program_signal:
                known = self.best_program
                if kind in (REWRITE, DECOMPOSE_KEY) and not invalid:
                    self.best_program = max(known, self._program_score())
                reward += 100.0 * (self.best_program - known) - (100.0 * (self.best_program - self.first_program) if terminated else 0.0)
        elif terminated:
            reward = self.calculate_final_reward()
        elif invalid:
            reward = -1.0
        elif again:
            reward = 0.0
        else:
            self._last_r_vec = np.array([(old_time - self.curr_ops) / old_time, 0.0], np.float32)
            reward = float(self._last_r_vec[0])
        if not again:
            # Only once planning has started: removing the keys of a network takes up to 30 actions without any gain.
            self.idle = 0 if self.best_score > old_best or not self.planned else self.idle + 1
        if self.attempts and not terminated and 0 < self.patience <= self.idle:
            again = not self._at_start()
            self._start_again()
        info = self._step_info(reward, terminated, False)
        info["again"] = again               # the state after the action is then the first one of the episode
        info.update(action=action, choice=(kind, a, b), undone=invalid, program=self.initial_expression, env_reward=float(reward))
        if self.record_states:
            info.update(state=self.state(), **({"start_state": before} if before else {}))
        return self._get_obs(), float(reward), terminated, False, info

    def _start_again(self):
        """Another attempt from the first program and plan. The best program stays, and what failed is still known."""
        self.planned, self.seen, self.idle = False, {}, 0
        self._set_state(self.initial_expression, self.start_plan)

    def judged(self) -> Plan:
        """The plan that the end of an episode judges with reward A."""
        return self.best[1] if self.judge == "delivered" and self.best is not None else self.plan

    def calculate_final_reward(self) -> float:
        self._last_r_vec = np.array([(self.initial_ops - self.judged().time_ms) / self.initial_ops, 0.0], np.float32)
        return 100.0 * float(self._last_r_vec[0])

    def _step_info(self, reward, terminated=False, truncated=False):
        info = super()._step_info(reward, terminated, truncated)
        info.update(moved_mb=self.plan.moved / MB, best_time_ms=self.best[1].time_ms if self.best else None,
                    start_time_ms=self.initial_ops, reward_mode=self.reward)
        if terminated:                      # what the compiler would receive
            info["judged_mb"] = self.judged().peak / MB
            info["best"] = None if self.best is None else dict(
                expression=self.best[0], order=self.best[1].order, time_ms=self.best[1].time_ms,
                peak_mb=self.best[1].peak / MB,
                out=[x[:4] for x, out in zip(self.best[1].intervals, self.best[1].out) if out])
        return info

    # --------------------------------------------------------------------------------------- observation

    def _get_obs(self, constraint_val=None) -> dict:
        plan, program, n = self.plan, self.plan.program, len(self.plan.order)
        size, log2 = self.scale, lambda x: float(np.log2(max(x, 1e-6)))
        compute = max(program.compute_ms, 1e-9)      # 0 if the program only adds
        key = max((x.bytes for x in plan.intervals if x.data[0] == "key"), default=0) / program.bytes_per_ms
        steps, counts = self.key_steps(), rotations(self._tree())

        ops = np.zeros((self.max_ops, len(OPS)), np.float32)
        operands = np.full((self.max_ops, 2), -1, np.int32)
        for k, i in enumerate(plan.order):
            ops[k, KINDS.index(program.kind[i])] = 1.0
            ops[k, len(KINDS):len(KINDS) + 3] = k / n, program.level[i], program.op_ms[i] / compute
            for j, d in enumerate(program.deps[i][:2]):
                operands[k, j] = plan.position[d]
        ops[:n, len(KINDS) + 3] = plan.need / size
        ops[:n, len(KINDS) + 4] = plan.memory / size - 1
        ops[:n, len(KINDS) + 5] = plan.memory > self.limit

        intervals = np.zeros((self.max_intervals, len(INTERVALS)), np.float32)
        ends = np.full((self.max_intervals, 2), -1, np.int32)
        of_key = np.full(self.max_intervals, -1, np.int32)
        for k, (x, out) in enumerate(zip(plan.intervals, plan.out)):
            free = size - max(plan.memory[part].max() for part in x.covered(n) if part.start < part.stop)
            intervals[k, DATA.index(x.data[0])] = 1.0
            intervals[k, len(DATA):] = out, x.wraps, x.start / n, x.end / n, x.bytes / size, free / size
            ends[k] = x.start, x.end
            if x.data[0] == "key" and x.data[1] in steps:
                of_key[k] = steps.index(x.data[1])

        keys = np.zeros((self.max_keys, len(KEYS)), np.float32)
        for k, step in enumerate(steps):
            keys[k] = step / max(1, steps[-1]), step in program.rotation_steps, log2(counts[step])

        glob = np.array([log2(size / plan.need.max()), log2(size / plan.peak_all_in()), plan.peak / size - 1,
                         plan.fits(self.limit), plan.time_ms / self.initial_ops, 1 - program.compute_ms / plan.time_ms,
                         log2(key * n / compute), 1 - self.steps / self.max_steps, self.best_score,
                         plan.default_out, self._unconstrained(), n / self.max_ops, len(steps) / self.max_keys,
                         *([self.planned, self.idle / max(1, self.patience)] if self.attempts else []), *([self.best_program] if self.program_signal else [])], np.float32)
        clip = lambda x: np.clip(x, -20.0, 20.0)
        embedding = self._embed_expression(self.expression)
        return {"observation": embedding, "globals": clip(glob), "ops": clip(ops), "op_operands": operands,
                "intervals": clip(intervals), "interval_ops": ends, "interval_key": of_key, "keys": clip(keys),
                **self.masks()}
