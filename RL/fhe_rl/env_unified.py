import os
import signal
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pytrs import parse_sexpr, expr_to_str
from pytrs.cost import split_cost_mo, exec_cost_mo, keys_cost
import torch

from .config import get_tokenizer_type
from .compiled_memory import rotation_steps
from pytrs import NoiseEstimator, Op

if get_tokenizer_type() == "bpe":
    from .TRAE_bpe import get_expression_cls_embedding
else:
    from .TRAE import get_expression_cls_embedding

RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RED     = "\033[31m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
BLUE    = "\033[34m"
MAGENTA = "\033[35m"
CYAN    = "\033[36m"

UNCONSTRAINED_BUDGET_THRESHOLD = 100_000

# Memory budgets are relative to the program's own starting peak M0: B = r * M0 (the budget of a memory
# limit given in MB, e.g. a device's RAM, is converted to r = B / M0 at reset). In training, r is
# sampled per episode, log-uniformly in [r_min, r_max] (halving and doubling the budget are equally
# likely), and a share of the episodes is unconstrained, as in constraint-conditioned safe RL (one
# policy for every threshold, Yao et al., NeurIPS 2023). The range covers the memory rewrites reach
# (RL/MEMORY_BUDGETS.md section 9): r_min is the 10th percentile of M_min / M0 and r_max the 90th of
# M_fast / M0, over the 2061 programs of the payoff table (scripts/payoff_table.py), M_min and M_fast
# the smallest and the fastest program found from each.
DEFAULT_MEM_BUDGET_RATIOS = (0.751, 1.116)
DEFAULT_UNCONSTRAINED_SHARE = 0.25
UNCONSTRAINED_MEM_BUDGET = 1_000_000   # MB; internal stand-in for self.budget in unconstrained episodes
                                       # (read by the reward wrappers); never an input: no limit is budget None
BUDGET_LOG2_CLIP = 4.0                 # the policy sees log2(r) in [-4, 4]: budgets from M0/16 to 16 M0

# ── Watchdog around RewriteRule.apply_rule ──────────────────────────────────
# A de-rotate rule (or any pathological match) can grind for minutes inside
# _apply_rule_everywhere -> deep validate_expression on huge expressions,
# freezing the whole SubprocVecEnv (all 8 workers are synchronous). This
# watchdog converts such a stall into a soft invalid-action instead.
# FHE_APPLY_RULE_TIMEOUT_S: seconds (default 20; <=0 disables the watchdog).
_APPLY_RULE_TIMEOUT_S = float(os.environ.get("FHE_APPLY_RULE_TIMEOUT_S", "20"))


class EstimateError(RuntimeError):
    """The constraint of a program could not be estimated (for memory: the compiler rejected it)."""


class _ApplyRuleTimeout(Exception):
    """Raised by the SIGALRM watchdog when apply_rule exceeds its budget."""


def _apply_rule_timeout_handler(signum, frame):
    raise _ApplyRuleTimeout("apply_rule exceeded watchdog timeout")


def _apply_rule_with_timeout(rule_obj, parsed, path, timeout_s):
    """Run rule_obj.apply_rule(parsed, path=path) under a SIGALRM watchdog.

    The alarm is always cancelled in finally. Falls back to a plain call when
    SIGALRM is unavailable (Windows) or we are not on the main thread (signal
    handlers can only be installed there). SubprocVecEnv workers each run the
    env on their own process' main thread, so the watchdog is active on HPC.
    """
    if timeout_s <= 0 or not hasattr(signal, "SIGALRM"):
        return rule_obj.apply_rule(parsed, path=path)
    try:
        old_handler = signal.signal(signal.SIGALRM, _apply_rule_timeout_handler)
    except ValueError:
        # Not main thread: cannot install handlers; run unprotected.
        return rule_obj.apply_rule(parsed, path=path)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        return rule_obj.apply_rule(parsed, path=path)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)      # always cancel the alarm
        signal.signal(signal.SIGALRM, old_handler)   # always restore handler


class fheEnvUnified(gym.Env):
    """
    Unified FHE Optimization Environment:
    - Multi-Objective RL: Balances compute latency (ops) and rotation keys
    - Preference Conditioning: Biased cycling across preference vectors
    - Configurable Constraint: Supports 'mem' (Process Peak RAM in MB via calibrated model)
                               or 'noise' (Multiplicative depth / noise bits)
    - Full Constraint Integration: Compatible with NATO-SC quadratic penalty,
                                   margin barrier, and PID Lagrangian dual updates.
    """

    DEFAULT_MEM_BUDGETS = [1500, 2000, 2600, 1_000_000]
    DEFAULT_NOISE_BUDGETS = [230, 236, 369, 9_000_000]

    def __init__(
        self,
        rules_list,
        expressions,
        max_positions=16,
        embeddings_model=None,
        budget_options=None,
        constraint_method="lagrangian_pid",
        constraint_metric="mem",
        verbose=True,
        pref_list=None,
        lambda_env=0.0,
        lambda_kl=0.0,
        n_cycle=1,
        n_budget=5,
        env_idx=0,
        memory_backend=None,
        budget_ratios=None,
        unconstrained_share=DEFAULT_UNCONSTRAINED_SHARE,
        program_order="file",
    ):
        super().__init__()

        self.rules = rules_list
        self.expressions = expressions
        self.max_positions = max_positions
        self.embeddings_model = embeddings_model
        self.constraint_method = constraint_method
        self.constraint_metric = str(constraint_metric).lower().strip()
        self.verbose = verbose
        self.max_steps = 75
        self.max_expression_size = 10000
        self.embedding_dim = 256
        self.env_idx = env_idx
        # Which program each episode starts from: "file", the programs in their order, the same in every
        # environment; "random", a new random order for every pass over them, drawn from this
        # environment's own generator, so that a rollout mixes the whole dataset and the parallel
        # environments do not all see the same part of it at the same time.
        if program_order not in ("file", "random"):
            raise ValueError(f"program_order must be file or random, not {program_order!r}")
        self.program_order = program_order
        self.embed_fallback_count = 0
        self._worker_logged = False

        # ── Deterministic memoization (bit-identical to recomputation) ──────
        # GNN embeddings and action masks are pure functions of the expression
        # string (budget additionally only for noise_masking) and never depend
        # on policy weights, so caching them is exactly equivalent to
        # recomputing. The GNN forward was ~85% of env.step wall time; caches
        # mainly make repeated evaluations (deterministic eval trajectories)
        # and recurrent expressions nearly free. Sized for 64 GB nodes:
        # ~50 MB embeddings + ~140 MB masks per worker process.
        self._EMB_CACHE_MAX = 50_000
        self._MASK_CACHE_MAX = 20_000
        self._emb_cache = {}
        self._mask_cache = {}
        # No return to a state already visited in the episode ($FHE_RL_NO_REVISIT=1): an action whose
        # result is an expression of the episode so far is invalid (state unchanged, -1, no compilation)
        # and masked for the rest of the episode in that state. It removes no optimal policy: the
        # final reward and the constraint depend only on the final program, and around a cycle the step
        # rewards sum to at most 0 ((x - y) / x <= ln(x / y) for the speed part, whose logarithms sum to
        # 0; the key part sums to exactly 0). It removes the loops of identity rewrites that cancel each
        # other (e.g. add-a-a+0 then add-0-2), on which trained policies spent their 75 actions.
        # RL/MEMORY_BUDGETS.md section 8.6.2. Off by default: earlier runs are unchanged.
        self.no_revisit = os.environ.get("FHE_RL_NO_REVISIT", "0") == "1"
        self.visited = set()
        self._blocked = {}   # expression -> actions found to lead back to a visited state

        # Clamping threads inside each worker environment to prevent thread contention
        torch.set_num_threads(1)

        # Construction-time assertion on embedding dimension for ANY embedder
        if self.embeddings_model is not None:
            if hasattr(self.embeddings_model, "get_embedding"):
                probe_raw = self.embeddings_model.get_embedding("(+ 1 1)")
                if probe_raw is None:
                    raise AssertionError(
                        f"Construction probe failed: Embedder {type(self.embeddings_model).__name__} returned None for '(+ 1 1)'"
                    )
                probe_arr = np.asarray(probe_raw, dtype=np.float32).reshape(-1)
            else:
                expr_tree = parse_sexpr("(+ 1 1)")
                with torch.no_grad():
                    probe_emb = get_expression_cls_embedding(expr_tree, self.embeddings_model)
                if probe_emb is None:
                    raise AssertionError(
                        f"Construction probe failed: Embedder {type(self.embeddings_model).__name__} returned None for '(+ 1 1)'"
                    )
                probe_arr = probe_emb.squeeze(0).cpu().numpy().astype(np.float32).reshape(-1)

            assert probe_arr.shape == (self.embedding_dim,), (
                f"Construction assertion failed: Embedder {type(self.embeddings_model).__name__} "
                f"output shape {probe_arr.shape} != ({self.embedding_dim},)"
            )
            assert np.all(np.isfinite(probe_arr)), (
                f"Construction assertion failed: Embedder {type(self.embeddings_model).__name__} produced non-finite values"
            )

        # Initialize constraint estimator & default budgets
        if self.constraint_metric == "mem":
            # By default the peak memory of the program the compiler generates for the state, by the
            # unified model, on Lattigo ($FHE_RL_MEMORY_BACKEND to change; see
            # compiled_memory.make_memory_estimator).
            from .compiled_memory import make_memory_estimator
            self.estimator = make_memory_estimator(memory_backend)
            default_budgets = self.DEFAULT_MEM_BUDGETS
            self.metric_name = "Peak RAM"
            self.metric_unit = "MB"
        elif self.constraint_metric == "noise":
            self.estimator = NoiseEstimator()
            default_budgets = self.DEFAULT_NOISE_BUDGETS
            self.metric_name = "Noise"
            self.metric_unit = "bits"
        else:
            raise ValueError(f"Unknown constraint_metric: {constraint_metric}. Must be 'mem' or 'noise'.")

        self.noise_estimator = self.estimator  # Compatibility alias

        # C_exec ($FHE_RL_EXEC_COST): "tree" (default) counts the operations of the expression
        # (pytrs.cost.exec_cost_mo), ignoring levels and bootstrapping; "compiled" counts the modular
        # multiplications of the program the compiler generates, each operation at its level, the
        # bootstraps included (exec_cost.py; RL/MEMORY_BUDGETS.md section 8.6.4). Memory metric only:
        # it reads the program the memory estimator compiles anyway.
        self.exec_cost = os.environ.get("FHE_RL_EXEC_COST", "tree")
        if self.exec_cost not in ("tree", "compiled"):
            raise ValueError(f"FHE_RL_EXEC_COST must be tree or compiled, not {self.exec_cost!r}")
        if self.exec_cost == "compiled":
            if self.constraint_metric != "mem":
                raise ValueError("FHE_RL_EXEC_COST=compiled needs the memory metric")
            self.estimator.with_exec = True

        if budget_options is not None:
            self.budget_options = list(budget_options)
        else:
            self.budget_options = list(default_budgets)

        self.budget_dim = len(self.budget_options)
        self.active_budgets = list(self.budget_options)

        # Memory: budgets relative to the program's starting peak (see DEFAULT_MEM_BUDGET_RATIOS);
        # budget_options is then unused. Noise keeps its absolute budgets and their one-hot.
        self.relative_budget = self.constraint_metric == "mem"
        if self.relative_budget:
            lo, hi = budget_ratios if budget_ratios is not None else DEFAULT_MEM_BUDGET_RATIOS
            self.set_budget_ratios(lo, hi)
            if not 0.0 <= unconstrained_share <= 1.0:
                raise ValueError(f"unconstrained_share must be in [0, 1], not {unconstrained_share}")
            self.unconstrained_share = float(unconstrained_share)
        self.budget_ratio = None
        self.budget = None
        self.budget_condition = np.array([BUDGET_LOG2_CLIP, 1.0], dtype=np.float32)

        # MORL & Preference configuration
        self.n_cycle = n_cycle
        self.episode_count = 0
        if pref_list is None:
            pref_list = [[1.0, 0.0], [0.8, 0.2]]
        self.pref_list = [np.array(p, dtype=np.float32) for p in pref_list]
        self.current_pref_idx = env_idx % len(self.pref_list)
        self.current_w = self.pref_list[self.current_pref_idx]
        self.n_budget = n_budget
        self.lambda_kl = lambda_kl
        self.lambda_env = lambda_env
        self.pref_locked = False

        # State tracking
        self.initial_cost = 0
        self.current_cost = 0
        self.initial_ops = 0
        self.initial_keys = 0
        self.curr_ops = 0
        self.curr_keys = 0
        self.initial_constraint = 0.0
        self.curr_constraint = 0.0
        self.estimate_failures = 0      # estimates that failed (rewrites undone, expressions skipped)
        self.skipped_expressions = 0    # training expressions skipped at reset

        self.action_space = spaces.Discrete(len(self.rules.keys()) * self.max_positions)

        # Unified Observation Space
        obs_dict = {
            "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(self.embedding_dim,), dtype=np.float32),
            "action_mask": spaces.Box(low=0, high=1, shape=(len(self.rules.keys()) * self.max_positions,), dtype=np.float32),
            "preference_vector": spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32),
            "noise_ratio": spaces.Box(low=0, high=20, shape=(1,), dtype=np.float32),
        }
        if self.relative_budget:
            # [log2(B / M0), unconstrained]: the policy is conditioned on any budget, not on a list.
            obs_dict["budget_condition"] = spaces.Box(low=np.array([-BUDGET_LOG2_CLIP, 0.0], dtype=np.float32),
                                                      high=np.array([BUDGET_LOG2_CLIP, 1.0], dtype=np.float32),
                                                      dtype=np.float32)
        else:
            obs_dict["budget_one_hot_encoding"] = spaces.Box(low=0, high=1, shape=(self.budget_dim,), dtype=np.float32)
        if self.constraint_method == "margin_barrier":
            obs_dict["budget_margin"] = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        self.observation_space = spaces.Dict(obs_dict)

    def set_preference_vector(self, w):
        self.current_w = np.array(w, dtype=np.float32)
        self.pref_locked = True

    def unlock_preferences(self):
        self.pref_locked = False

    def get_split_costs(self, expr_str):
        # (C_exec, C_keys): C_exec = C_ops + rotations_cost + D_circ + D_mult, or that of the compiled
        # program ($FHE_RL_EXEC_COST=compiled); C_keys = unique rotation keys
        if self.exec_cost == "compiled":
            return self.get_cost(expr_str), keys_cost(parse_sexpr(expr_str))
        return split_cost_mo(parse_sexpr(expr_str))

    def _sample_preference(self) -> tuple[np.ndarray, str]:
        if self.n_cycle > 0 and (self.episode_count % (self.n_cycle + 1)) < self.n_cycle:
            w = self.pref_list[0]
            mode_name = "SPEED FOCUS"
        else:
            idx = int(self.np_random.integers(0, len(self.pref_list)))
            w = self.pref_list[idx]
            mode_name = "BALANCED EXPLORATION"

        self.episode_count += 1
        return w, mode_name

    def close(self):
        # The compiled estimator runs a compiler server process: stop it with the environment.
        estimator = getattr(self, "estimator", None)
        if estimator is not None and hasattr(estimator, "close"):
            estimator.close()
        super().close()

    def _estimate(self, expr_str):
        """The constraint of a program; raises EstimateError if it cannot be estimated.

        It used to return the previous value on failure, so a program the compiler rejects silently
        got another program's memory (and, with relative budgets, another program's budget).
        """
        try:
            return float(self.estimator.estimate(expr_str))
        except Exception as e:
            self.estimate_failures += 1
            raise EstimateError(f"{type(e).__name__}: {e}"[:300]) from e

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if not hasattr(self, "current_index"):
            self.current_index = 0

        # A program whose constraint cannot be estimated cannot get a budget. One asked for explicitly
        # (evaluation, deployment) is an error; in training it is skipped for the next one, and counted.
        explicit = isinstance(options, dict) and "expression" in options
        for _ in range(1 if explicit else len(self.expressions)):
            if explicit:
                self.expression = options["expression"]
            else:
                if self.program_order == "random":
                    if self.current_index == 0:
                        self._order = self.np_random.permutation(len(self.expressions))
                    self.expression = self.expressions[self._order[self.current_index]]
                else:
                    self.expression = self.expressions[self.current_index]
                self.current_index = (self.current_index + 1) % len(self.expressions)
            try:
                self.initial_constraint = self.curr_constraint = self._estimate(self.expression)
                break
            except EstimateError as e:
                if explicit:
                    raise EstimateError(f"cannot estimate the {self.metric_name} of {self.expression[:200]}: {e}") from e
                self.skipped_expressions += 1
                if self.verbose:
                    print(f"[env] skipping an expression whose {self.metric_name} cannot be estimated: {e}")
        else:
            raise EstimateError(f"the {self.metric_name} of none of the {len(self.expressions)} expressions can be estimated")
        self.initial_expression = self.expression
        self.visited = {self.expression}
        self._blocked = {}
        self.steps = 0

        # Base costs
        self.initial_cost = self.current_cost = self.get_cost(self.expression)
        self.initial_ops, self.initial_keys = self.get_split_costs(self.expression)
        self.curr_ops, self.curr_keys = self.initial_ops, self.initial_keys

        # Budget sampling (a relative budget needs the starting peak, estimated just above)
        if self.relative_budget:
            self._set_relative_budget(options if isinstance(options, dict) else {})
        else:
            budget = int(self.np_random.choice(self.active_budgets))
            if isinstance(options, dict):
                budget = options.get("budget", budget)
            self.set_noise_budget(budget)

        # Preference sampling
        if isinstance(options, dict) and "preference_vector" in options:
            self.current_w = np.array(options["preference_vector"], dtype=np.float32)
            mode_name = f"EXPLICIT (w=[ops={self.current_w[0]:.2f}, keys={self.current_w[1]:.2f}])"
        elif self.pref_locked:
            mode_name = "LOCKED (EVALUATION)"
        else:
            self.current_w, mode_name = self._sample_preference()
        self.current_mode_name = mode_name
        self._last_r_vec = np.array([0.0, 0.0], dtype=np.float32)
        self._phi = self.feasibility_score()  # the start's score (feasibility_first)

        if self.verbose:
            print(f"\n{BLUE}{'='*40} EPISODE START {'='*40}{RESET}")
            print(f"{BOLD}{MAGENTA}Optimization Mode    {RESET}: {CYAN}{mode_name}{RESET} (w=[ops={self.current_w[0]:.2f}, keys={self.current_w[1]:.2f}])")
            print(f"{BOLD}{MAGENTA}Initial Total Cost   {RESET}: {YELLOW}{self.initial_cost}{RESET}")
            print(f"{BOLD}{MAGENTA}Initial Exec Cost    {RESET}: {YELLOW}{self.initial_ops}{RESET}")
            print(f"{BOLD}{MAGENTA}Initial Keys Cost    {RESET}: {YELLOW}{self.initial_keys}{RESET}")
            print(f"{BOLD}{MAGENTA}{self.metric_name} Budget     {RESET}: {CYAN}{self.budget} {self.metric_unit}{RESET}")
            print(f"{BOLD}{MAGENTA}Initial {self.metric_name:<13}{RESET}: {YELLOW}{self.initial_constraint:.1f} {self.metric_unit}{RESET}")

        obs = self._get_obs(self.curr_constraint)
        return obs, {
            "expression": self.expression,
            "budget": self.budget,
            "constraint_value": self.curr_constraint,
            "noise": self.curr_constraint,
            "cost": self.current_cost,
            "initial_cost": self.initial_cost,
            "c_exec": self.curr_ops,
            "initial_ops": self.initial_ops,
            "c_keys": self.curr_keys,
            "initial_keys": self.initial_keys,
            "rotation_keys": rotation_steps(self.expression, getattr(self, "estimator", None)),
            "preference_vector": self.current_w,
            "mode_name": self.current_mode_name,
        }

    def _get_obs(self, constraint_val: float):
        embedding = self._embed_expression(self.expression)
        if embedding is None:
            embedding = np.zeros(self.embedding_dim, dtype=np.float32)

        w = np.atleast_1d(self.current_w).astype(np.float32)
        ratio = float(np.clip(constraint_val / max(self.budget, 1), 0.0, 20.0))

        obs = {
            "observation": embedding,
            "action_mask": self.get_action_mask(),
            "preference_vector": w,
            "noise_ratio": np.array([ratio], dtype=np.float32),
        }

        if self.relative_budget:
            obs["budget_condition"] = self.budget_condition
        else:
            obs["budget_one_hot_encoding"] = self.budget_one_hot_encoding

        if self.constraint_method == "margin_barrier":
            margin = np.clip((self.budget - constraint_val) / max(self.budget, 1), -1.0, 1.0)
            obs["budget_margin"] = np.array([margin], dtype=np.float32)

        return obs

    def step(self, action: int):
        # Rate-limited worker logging on first step from inside each worker
        if not getattr(self, "_worker_logged", False):
            self._worker_logged = True
            emb_cls = type(self.embeddings_model).__name__ if self.embeddings_model is not None else "None"
            print(
                f"[Worker {getattr(self, 'env_idx', 0)}] Embedder: {emb_cls} | "
                f"Dim: {self.embedding_dim} | Threads: {torch.get_num_threads()}",
                flush=True,
            )

        if self.current_w[0] == 0.0 and self.current_w[1] == 1.0:
            action = list(self.rules.keys()).index("END") * self.max_positions

        self.steps += 1
        rule_idx = action // self.max_positions
        pos_idx = action % self.max_positions
        rule_name = list(self.rules.keys())[rule_idx]
        terminated = False
        truncated = False
        invalid = False
        reward = 0

        old_cost = self.current_cost
        old_ops = self.curr_ops
        old_keys = self.curr_keys
        old_constraint = self.curr_constraint
        old_expr = self.expression

        if self.verbose:
            print(f"\n{CYAN}{'-'*100}{RESET}")
            print(f"{BOLD}{MAGENTA}Old expression       {RESET}: {YELLOW}{old_expr}{RESET}")
            print(f"{BOLD}{MAGENTA}Old total cost       {RESET}: {RED}{old_cost}{RESET}")
            print(f"{BOLD}{MAGENTA}Old exec cost        {RESET}: {RED}{old_ops}{RESET}")
            print(f"{BOLD}{MAGENTA}Old keys cost        {RESET}: {RED}{old_keys}{RESET}")
            print(f"{BOLD}{MAGENTA}Old {self.metric_name:<17}{RESET}: {RED}{old_constraint:.1f} {self.metric_unit}{RESET}")

        if rule_name == "END":
            terminated = True
            truncated = False
            reward = self.calculate_final_reward()
            # self.curr_constraint is already the current program's (every state kept was estimated)
        else:
            try:
                parsed = parse_sexpr(self.expression)
                rule_obj = self.rules[rule_name]
                matches = self._find_matches(rule_obj, parsed)
            except Exception as e:
                # Never kill a SubprocVecEnv worker on a bad expression/rule:
                # fall back to a safe no-op terminal transition.
                if self.verbose:
                    print(f"[env] step fallback (parse/match failed for {rule_name}): {type(e).__name__}: {e}")
                terminated = True
                reward = self.calculate_final_reward()
                obs = self._get_obs(self.curr_constraint)
                return obs, reward, terminated, True, self._step_info(reward, terminated, True)
            # An invalid action (no match, a rewrite that times out, or one whose program the compiler
            # rejects) leaves the state unchanged and is penalized -1. It still counts as one of the
            # episode's max_steps actions (checked below, for every action): with an unchanged state,
            # a deterministic policy repeats the same invalid action, and the episode never ended.
            invalid = False
            temp = None
            if not matches:
                # Mask should have excluded this; treat as invalid action with a
                # small penalty instead of raising (which would stall the worker).
                if self.verbose:
                    print(f"[env] invalid action: rule {rule_name} has no matches at pos {pos_idx}; penalizing")
                invalid = True
            else:
                try:
                    k, _ = matches[min(pos_idx, len(matches) - 1)]
                    new_expr_tree = _apply_rule_with_timeout(
                        rule_obj, parsed, k, _APPLY_RULE_TIMEOUT_S)
                    temp = expr_to_str(new_expr_tree)
                except _ApplyRuleTimeout:
                    # Watchdog fired: treat the action as invalid, do NOT terminate
                    # the episode (other rules remain usable next step).
                    print(
                        f"[env] apply_rule timeout (>{_APPLY_RULE_TIMEOUT_S}s): "
                        f"rule={rule_name} expr_size={len(self.expression)}",
                        flush=True,
                    )
                    invalid = True
                except Exception as e:
                    if self.verbose:
                        print(f"[env] step fallback (apply_rule failed for {rule_name}): {type(e).__name__}: {e}")
                    terminated = True
                    reward = self.calculate_final_reward()
                    obs = self._get_obs(self.curr_constraint)
                    return obs, reward, terminated, True, self._step_info(reward, terminated, True)
            if not invalid and self.no_revisit and temp in self.visited:
                # Back to a state of this episode (or no change): invalid, and masked from now on here.
                if self.verbose:
                    print(f"[env] {rule_name} returns to a visited state: invalid")
                self._blocked.setdefault(self.expression, set()).add(int(action))
                invalid = True
            if not invalid:
                try:
                    new_constraint = self._estimate(temp)
                except EstimateError as e:
                    # The rewrite gives a program whose constraint cannot be estimated (the compiler
                    # rejects it): undo it and penalize it like any invalid action.
                    if self.verbose:
                        print(f"[env] rewrite {rule_name} undone: {e}")
                    invalid = True
        if rule_name != "END" and invalid:
            reward = -1.0
        elif rule_name != "END":
            self.expression = temp
            self.visited.add(temp)
            self.curr_constraint = new_constraint

            try:
                new_cost = self.get_cost(self.expression)
                new_ops, new_keys = self.get_split_costs(self.expression)
            except Exception:
                new_cost, new_ops, new_keys = self.current_cost, self.curr_ops, self.curr_keys

            reward = self.calculate_intermediate_reward(new_ops, new_keys)

            self.curr_ops = new_ops
            self.curr_keys = new_keys
            self.current_cost = new_cost

        # The episode's last action, valid or not, ends it with the final reward.
        if rule_name != "END" and self.steps >= self.max_steps:
            terminated = True
            reward = self.calculate_final_reward()

        if self.verbose:
            reward_color = GREEN if reward >= 0 else RED
            val_color = GREEN if self.curr_constraint <= self.budget else RED
            print(f"Episode: {self.episode_count} | Step: {self.steps}")
            print(f"{BOLD}{MAGENTA}New expression       {RESET}: {YELLOW}{self.expression}{RESET}")
            print(f"{BOLD}{MAGENTA}New total cost       {RESET}: {RED}{self.current_cost}{RESET}")
            print(f"{BOLD}{MAGENTA}New exec cost        {RESET}: {RED}{self.curr_ops}{RESET}")
            print(f"{BOLD}{MAGENTA}New keys cost        {RESET}: {RED}{self.curr_keys}{RESET}")
            print(f"{BOLD}{MAGENTA}New {self.metric_name:<17}{RESET}: {val_color}{self.curr_constraint:.1f} {self.metric_unit}{RESET} (Budget: {self.budget} {self.metric_unit})")
            print(f"{BOLD}{MAGENTA}Reward (scalar)      {RESET}: {reward_color}{reward:.4f}{RESET}")
            print(f"{BOLD}{MAGENTA}Reward vector        {RESET}: [r_exec={self._last_r_vec[0]:.4f}, r_keys={self._last_r_vec[1]:.4f}]")
            print(f"{BOLD}{MAGENTA}Preference w         {RESET}: [w_ops={self.current_w[0]:.2f}, w_keys={self.current_w[1]:.2f}]")
            print(f"{BOLD}{MAGENTA}Rule name            {RESET}: {CYAN}{rule_name}{RESET}")
            print(f"{BOLD}{MAGENTA}At position          {RESET}: {BLUE}{pos_idx}{RESET}")
            print(f"{CYAN}{'-'*100}{RESET}")

        # Fast-step optimization: _embed_expression NEVER returns None (it
        # returns a zeros fallback), so the old "embedding is None" branch was
        # dead code and this second GNN forward pass was redundant -- _get_obs()
        # below embeds the exact same expression. Only the max_steps guard from
        # the old else-branch is kept (it is also enforced above, right after
        # applying a non-END rule).
        terminated = terminated or (self.steps >= self.max_steps)

        # ── NATO-SC Terminal Quadratic Penalty ──
        if self.constraint_method in ("nato_sc", "lagrangian_pid_nato") and (terminated or truncated):
            cost_reward = self.calculate_final_reward()
            if self.curr_constraint > self.budget:
                violation_ratio = (self.curr_constraint - self.budget) / max(self.budget, 1)
                reward = cost_reward - 50.0 * (violation_ratio ** 2)
            else:
                # Within budget: the speed reward alone. A bonus of 5 x (memory / budget) was removed: it
                # paid the agent for using more of its budget even when that bought no speed.
                reward = cost_reward

        # ── Margin Barrier Hard Penalty ──
        if self.constraint_method == "margin_barrier" and (terminated or truncated):
            if self.curr_constraint > self.budget:
                reward = -100.0
            else:
                reward = self.calculate_final_reward()   # no budget-use bonus (see NATO-SC)

        # ── Feasibility first (RL/MEMORY_BUDGETS.md section 8.7) ──
        if self.constraint_method == "feasibility_first":
            reward = self._feasibility_first_reward(rule_name != "END" and invalid)

        cost_red = ((self.initial_cost - self.current_cost) / max(self.initial_cost, 1e-6)) * 100.0
        ops_red = ((self.initial_ops - self.curr_ops) / max(self.initial_ops, 1e-6)) * 100.0
        keys_red = ((self.initial_keys - self.curr_keys) / max(self.initial_keys, 1)) * 100.0  # keys are integers; avoid /1e-6 when 0
        is_compliant = bool(self.curr_constraint <= self.budget)

        info = self._step_info(reward, terminated, truncated)

        if terminated or truncated:
            info["episode"] = {"r": reward, "l": self.steps, "t": None}
            val_color = GREEN if is_compliant else RED
            status_str = f"{GREEN}COMPLIANT{RESET}" if is_compliant else f"{RED}VIOLATED (+{self.curr_constraint - self.budget:.1f} {self.metric_unit}){RESET}"

            if self.verbose:
                print(f"\n{BLUE}{'='*30} EPISODE {self.episode_count} SUMMARY {'='*30}{RESET}")
                print(f"{BOLD}{'Metric':<25} | {'Initial':<12} | {'Final':<12} | {'Change / Status'}{RESET}")
                print(f"{'-'*75}")
                print(f"{'Total Cost (Constrained)':<25} | {self.initial_cost:<12} | {self.current_cost:<12} | {cost_red:+.1f}%")
                print(f"{'Exec Cost (MORL Ops)':<25} | {self.initial_ops:<12} | {self.curr_ops:<12} | {ops_red:+.1f}%")
                print(f"{'Keys Cost (MORL Keys)':<25} | {self.initial_keys:<12} | {self.curr_keys:<12} | {keys_red:+.1f}%")
                print(f"{self.metric_name + ' (' + self.metric_unit + ')':<25} | {self.initial_constraint:<12.1f} | {self.curr_constraint:<12.1f} | {status_str}")
                print(f"{self.metric_name + ' Budget':<25} | {self.budget:<12} {self.metric_unit} | {'--':<12} | {'Margin: ' + str(round(self.budget - self.curr_constraint, 1)) + ' ' + self.metric_unit}")
                print(f"{'Preference Vector':<25} | w=[ops={self.current_w[0]:.2f}, keys={self.current_w[1]:.2f}] (Mode: {self.current_mode_name})")
                print(f"{'Episode Length':<25} | {self.steps} steps | Cumulative Reward: {reward:.4f}")
                print(f"{BLUE}{'='*77}{RESET}\n")

        obs = self._get_obs(self.curr_constraint)
        return obs, reward, terminated, truncated, info

    def _step_info(self, reward, terminated=False, truncated=False):
        """Build the step info dict; never raises (safe for early fallbacks)."""
        try:
            cost_red = ((self.initial_cost - self.current_cost) / max(self.initial_cost, 1e-6)) * 100.0
        except Exception:
            cost_red = 0.0
        try:
            ops_red = ((self.initial_ops - self.curr_ops) / max(self.initial_ops, 1e-6)) * 100.0
        except Exception:
            ops_red = 0.0
        try:
            keys_red = ((self.initial_keys - self.curr_keys) / max(self.initial_keys, 1)) * 100.0
        except Exception:
            keys_red = 0.0
        try:
            is_compliant = bool(self.curr_constraint <= self.budget)
            violation = max(0.0, self.curr_constraint - self.budget)
            margin = self.budget - self.curr_constraint
        except Exception:
            is_compliant, violation, margin = True, 0.0, 0.0
        try:
            rot_keys = rotation_steps(self.expression, getattr(self, "estimator", None))
        except Exception:
            rot_keys = -1
        try:
            r_exec, r_keys = float(self._last_r_vec[0]), float(self._last_r_vec[1])
        except Exception:
            r_exec, r_keys = 0.0, 0.0
        info = {
            "expression": getattr(self, "expression", ""),
            "budget": getattr(self, "budget", None),
            "budget_ratio": getattr(self, "budget_ratio", None),
            "estimate_failures": getattr(self, "estimate_failures", 0),
            "skipped_expressions": getattr(self, "skipped_expressions", 0),
            "constraint_value": getattr(self, "curr_constraint", 0.0),
            "noise": getattr(self, "curr_constraint", 0.0),
            "cost": getattr(self, "current_cost", 0),
            "initial_cost": getattr(self, "initial_cost", 0),
            "cost_reduction": cost_red / 100.0,
            "c_exec": getattr(self, "curr_ops", 0),
            "initial_ops": getattr(self, "initial_ops", 0),
            "ops_reduction": ops_red / 100.0,
            "c_keys": getattr(self, "curr_keys", 0),
            "initial_keys": getattr(self, "initial_keys", 0),
            "keys_reduction": keys_red / 100.0,
            "initial_constraint": getattr(self, "initial_constraint", 0.0),
            "constraint_metric": getattr(self, "constraint_metric", "mem"),
            "constraint_name": getattr(self, "metric_name", "Peak RAM"),
            "constraint_unit": getattr(self, "metric_unit", "MB"),
            "violation": violation,
            "margin": margin,
            "is_compliant": is_compliant,
            "standing": self.standing(),
            "preference_vector": getattr(self, "current_w", np.array([1.0, 0.0], dtype=np.float32)),
            "r_exec": r_exec,
            "r_keys": r_keys,
            "rotation_keys": rot_keys,
        }
        if terminated or truncated:
            info["episode"] = {"r": reward, "l": getattr(self, "steps", 0), "t": None}
        # Aliases expected by UnifiedMetricsCallback.
        info.setdefault("final_cost", info["cost"])
        info.setdefault("final_ops", info["c_exec"])
        info.setdefault("final_keys", info["c_keys"])
        info.setdefault("final_constraint", info["constraint_value"])
        return info

    def _reward_vector(self, delta_ops_old, delta_ops_new, delta_keys_old, delta_keys_new) -> np.ndarray:
        r_ops = (delta_ops_old - delta_ops_new) / delta_ops_old if delta_ops_old != 0 else 0.0
        r_keys = (delta_keys_old - delta_keys_new) / self.n_budget
        return np.array([r_ops, r_keys], dtype=np.float32)

    def _kl_bonus(self, r_vec: np.ndarray) -> float:
        r_pos = np.maximum(r_vec, 0.0) + 1e-6
        r_tilde = r_pos / np.sum(r_pos)
        uniform = np.full_like(r_tilde, 1.0 / len(r_tilde))
        return float(np.sum(r_tilde * np.log((r_tilde + 1e-6) / uniform)))

    def _pareto_envelope_bonus(self, r_vec: np.ndarray) -> float:
        return float(max(np.dot(p, r_vec) for p in self.pref_list))

    def _compose_reward(self, r_vec: np.ndarray) -> float:
        reward = float(np.dot(self.current_w, r_vec))
        if self.lambda_env != 0.0:
            reward += self.lambda_env * self._pareto_envelope_bonus(r_vec)
        if self.lambda_kl != 0.0:
            reward += self.lambda_kl * self._kl_bonus(r_vec)
        return reward

    def calculate_intermediate_reward(self, new_ops: float, new_keys: float) -> float:
        r_vec = self._reward_vector(self.curr_ops, new_ops, self.curr_keys, new_keys)
        self._last_r_vec = r_vec
        return self._compose_reward(r_vec)

    def calculate_final_reward(self) -> float:
        r_vec = self._reward_vector(self.initial_ops, self.curr_ops, self.initial_keys, self.curr_keys)
        self._last_r_vec = r_vec
        return self._compose_reward(r_vec) * 100

    def get_cost(self, expr: str) -> float:
        # "Total cost" reported in logs/tests = C_exec (keys are tracked separately)
        if self.exec_cost == "compiled":
            return self.estimator.details(expr)["exec"]
        return exec_cost_mo(parse_sexpr(expr))

    _NON_REGULAR_RULE_TYPES = (
        "vectorize", "vectorize-flexible", "vectorize-rotation",
        "vectorize-rotation-flexible", "de-rotate", "reduce-depth",
    )

    def _find_matches(self, rule_obj, parsed):
        """Same result as rule_obj.find_matching_subexpressions(parsed)[:max_positions].

        Regular rules: same BFS, but stops after max_positions matches (higher
        positions can never be chosen) and skips the per-match _apply_via_path
        check, which never returns None and only rebuilt the tree for nothing.
        Vectorize and de-rotate rules keep the original matcher.
        Set FHE_FAST_MATCH=0 to use the original matcher for every rule.
        """
        if (os.environ.get("FHE_FAST_MATCH", "1") == "0"
                or rule_obj.rule_type in self._NON_REGULAR_RULE_TYPES):
            return rule_obj.find_matching_subexpressions(parsed)
        matches = []
        queue = deque([([], parsed)])
        while queue and len(matches) < self.max_positions:
            path, node = queue.popleft()
            if rule_obj.lhs.match(node) is not None:
                matches.append((path.copy(), node))
            if isinstance(node, Op):
                # Never into the step of a rotation (<< x k), as in pytrs.
                if node.op == "<<" or any(r.lhs.match(node) is not None for r in rule_obj.rotation_rules):
                    queue.append((path + [0], node.args[0]))
                else:
                    for i, child in enumerate(node.args):
                        queue.append((path + [i], child))
        return matches

    def _embed_expression(self, expr: str) -> np.ndarray:
        fallback = np.zeros((self.embedding_dim,), dtype=np.float32)
        try:
            if self.embeddings_model is None:
                self.embed_fallback_count += 1
                return fallback
            cached = self._emb_cache.get(expr)
            if cached is not None:
                return cached.copy()
            if hasattr(self.embeddings_model, "get_embedding"):
                emb = self.embeddings_model.get_embedding(expr)
                if emb is None:
                    self.embed_fallback_count += 1
                    return fallback
                arr = np.asarray(emb, dtype=np.float32).reshape(-1)
                if arr.size != self.embedding_dim:
                    self.embed_fallback_count += 1
                    return fallback
                if len(self._emb_cache) >= self._EMB_CACHE_MAX:
                    self._emb_cache.clear()
                self._emb_cache[expr] = arr
                return arr.copy()
            expr_tree = parse_sexpr(expr)
            with torch.no_grad():
                emb = get_expression_cls_embedding(expr_tree, self.embeddings_model)
            if emb is None:
                self.embed_fallback_count += 1
                return fallback
            arr = emb.squeeze(0).cpu().numpy().astype(np.float32).reshape(-1)
            if arr.size != self.embedding_dim:
                self.embed_fallback_count += 1
                return fallback
            if len(self._emb_cache) >= self._EMB_CACHE_MAX:
                self._emb_cache.clear()
            self._emb_cache[expr] = arr
            return arr.copy()
        except Exception:
            self.embed_fallback_count += 1
            return fallback

    def get_fallback_count(self) -> int:
        return getattr(self, "embed_fallback_count", 0)

    def set_noise_budget(self, budget: int | None):
        if budget is None:
            self.budget = None
            self.budget_one_hot_encoding = None
            return
        self.budget = budget
        self.budget_one_hot_encoding = np.zeros(self.budget_dim, dtype=np.float32)
        if budget in self.budget_options:
            budget_idx = self.budget_options.index(budget)
        else:
            budget_idx = min(range(len(self.budget_options)), key=lambda i: abs(self.budget_options[i] - budget))
        self.budget_one_hot_encoding[budget_idx] = 1.0

    def set_active_budgets(self, budgets):
        self.active_budgets = list(budgets)

    def set_budget_ratios(self, lo: float, hi: float):
        """Range [r_min, r_max] of the relative memory budgets sampled in training (also for a curriculum)."""
        if not 0.0 < lo <= hi:
            raise ValueError(f"budget ratios need 0 < r_min <= r_max, not ({lo}, {hi})")
        self.budget_ratios = (float(lo), float(hi))

    def feasibility_score(self) -> float:
        """Deb's feasibility rules (Deb 2000) as one number for the current state: within the budget
        (or unconstrained) exp(w . r) > 0, r the reward vector from the start (speed, keys); over it
        minus the relative violation, (M - B) / B < 0. So a state within the budget always ranks above
        one over it, states within it rank by speed, and states over it by violation. exp keeps the
        order of w . r, equals 1 at the start, and its slope there is that of the speed reward."""
        if self._unconstrained() or self.curr_constraint <= self.budget:
            r = self._reward_vector(self.initial_ops, self.curr_ops, self.initial_keys, self.curr_keys)
            return float(np.exp(np.dot(self.current_w, r)))
        return -(self.curr_constraint - self.budget) / self.budget

    def standing(self) -> tuple[bool, float]:
        """Orders the programs of an episode, the best one the greatest (Deb 2000): those within the budget first, by the
        preference between speed and keys; the others by how little they exceed it. For every constraint method."""
        if self._unconstrained() or self.curr_constraint <= self.budget:
            r = self._reward_vector(self.initial_ops, self.curr_ops, self.initial_keys, self.curr_keys)
            return True, float(np.dot(self.current_w, r))
        return False, -float(self.curr_constraint)

    def _feasibility_first_reward(self, invalid: bool) -> float:
        """The episode's objective is the score of its final program, F(s_T), times 100 (the scale of
        the other methods' final reward), undiscounted: the episode is judged by its result only, and
        PPO's gamma serves as GAE's variance reduction (Schulman et al. 2016). An invalid action also
        costs -1, as in the other methods. The score is paid as it accrues, by potential-based shaping
        with potential F and gamma = 1 (Ng, Harada and Russell 1999), which leaves the optimal policies
        unchanged: 100 (F(s') - F(s)) per step, so the return is 100 (F(s_T) - F(s_0)). Every step that
        lowers the violation, or within the budget raises the speed, is rewarded when it happens; a
        step that changes nothing earns 0, so stalling pays nothing; no multiplier is needed."""
        phi = self.feasibility_score()
        reward = (-1.0 if invalid else 0.0) + 100.0 * (phi - self._phi)
        self._phi = phi
        return reward

    def _unconstrained(self) -> bool:
        if self.budget is None:
            return True
        if self.relative_budget:
            return getattr(self, "budget_ratio", None) is None
        return self.budget > UNCONSTRAINED_BUDGET_THRESHOLD

    def _set_relative_budget(self, options: dict):
        """Memory budget of the episode, relative to the starting peak M0 = initial_constraint.

        options["budget"] (MB, e.g. a device's RAM) or options["budget_ratio"] (r) set it, None in either
        meaning no limit: every number is a real budget, however large. Otherwise it is sampled:
        unconstrained with probability unconstrained_share, else r log-uniform in budget_ratios.
        """
        m0 = max(float(self.initial_constraint), 1e-9)
        if "budget" in options:
            budget = options["budget"]
            if budget is not None and not float(budget) > 0:
                raise ValueError(f"memory budget must be positive MB or None (no limit), not {budget!r}")
            ratio = None if budget is None else float(budget) / m0
        elif "budget_ratio" in options:
            ratio = options["budget_ratio"]
            ratio = None if ratio is None else float(ratio)
        elif self.np_random.random() < self.unconstrained_share:
            ratio = None
        else:
            lo, hi = self.budget_ratios
            ratio = float(np.exp(self.np_random.uniform(np.log(lo), np.log(hi))))
        self.budget_ratio = ratio
        if ratio is None:
            self.budget = float(UNCONSTRAINED_MEM_BUDGET)
            self.budget_condition = np.array([BUDGET_LOG2_CLIP, 1.0], dtype=np.float32)
        else:
            self.budget = ratio * m0
            self.budget_condition = np.array([np.clip(np.log2(ratio), -BUDGET_LOG2_CLIP, BUDGET_LOG2_CLIP), 0.0],
                                             dtype=np.float32)

    def get_action_mask(self) -> np.ndarray:
        mask = self._base_action_mask()
        blocked = self._blocked.get(self.expression) if self.no_revisit else None
        if blocked:
            for a in blocked:
                mask[a] = 0.0
            if not np.any(mask):
                mask[self._end_action()] = 1.0
        return mask

    def _base_action_mask(self) -> np.ndarray:
        n_actions = len(self.rules.keys()) * self.max_positions
        mask = np.zeros(n_actions, dtype=np.float32)
        try:
            use_masking = (
                self.constraint_method == "noise_masking"
                and self.budget is not None
                and not self._unconstrained()
            )
        except Exception:
            use_masking = False
        # Memoization: the mask is a pure function of the expression (plus the
        # budget only when noise_masking is active), so a cached mask is
        # bit-identical to a freshly computed one.
        cache_key = (self.expression, self.budget) if use_masking else self.expression
        cached = self._mask_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        try:
            parsed = parse_sexpr(self.expression)
        except Exception:
            # Unparseable expression: allow only END so the episode can close.
            mask[self._end_action()] = 1.0
            return mask
        for rule_idx, rule_name in enumerate(self.rules.keys()):
            if rule_name == "END":
                mask[rule_idx * self.max_positions] = 1.0
                continue
            try:
                rule_obj = self.rules[rule_name]
                matches = self._find_matches(rule_obj, parsed)
            except Exception:
                continue
            valid_positions = min(len(matches), self.max_positions)
            if valid_positions > 0:
                start = rule_idx * self.max_positions
                if use_masking:
                    for pos_idx in range(valid_positions):
                        k, _ = matches[pos_idx]
                        try:
                            new_expr_tree = rule_obj.apply_rule(parsed, path=k)
                            val = self.estimator.estimate(new_expr_tree)
                            if val <= self.budget:
                                mask[start + pos_idx] = 1.0
                        except Exception:
                            pass
                else:
                    mask[start:start + valid_positions] = 1.0
        if not np.any(mask):
            mask[self._end_action()] = 1.0  # never return an all-zero mask (would stall sampling)
        return self._store_mask(cache_key, mask)

    def _end_action(self) -> int:
        """Action index of END (position 0 of the END rule; END is not always rule 0)."""
        keys = list(self.rules.keys())
        return keys.index("END") * self.max_positions if "END" in keys else 0

    def _store_mask(self, key, mask: np.ndarray) -> np.ndarray:
        """Cache the pristine mask and hand the caller a copy, so caller-side
        mutation can never poison the cache (results stay bit-identical)."""
        if len(self._mask_cache) >= self._MASK_CACHE_MAX:
            self._mask_cache.clear()
        self._mask_cache[key] = mask
        return mask.copy()
