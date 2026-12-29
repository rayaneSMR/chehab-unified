"""Does the single agent (env_agent.py, policy_agent.py) learn anything? A small training on a few
programs, evaluated on THE SAME programs: a check of the learning, not of the generalization.

    python scripts/train_agent_small.py --reward lagrangian --steps 200000 --seed 0 --out DIR

The memory limits are drawn from the smallest memory of the first program to twice what it takes with everything
kept, three quarters of them in the lower half of this range, where rewriting and planning interact (--limits tight;
balanced: half below the memory with everything kept). Evaluated at --shares of the whole range.
Reward A (lagrangian) by default: the relative gain of each step, 100 x the total gain at the end, minus the multiplier x
the memory over the limit in percent. The end judges the delivered program (--judge last: the last one, as in the current
agent). --penalty original: the multiplier of the current agent, which goes to 0 here; it judges the last program.
The delivered program is the fastest state of the episode that fits. Compared, with the same number of steps:
the starting plan, random legal actions, the network before and after training, and two methods without learning
(agent_baselines.py): the simple rule that keeps in memory what saves the most while it fits, without rewriting,
and the same rule after a search over the rewrites. The agent is useful only if it beats both."""
import argparse
import contextlib
import csv
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
os.environ.setdefault("FHE_RL_EXTRA_RULES", "rules_depth.txt")
OLD_NETWORKS = ("fc_2layer_4",)
V = "(Vec a b c d e f g h)"
ROTATIONS = f"(VecAdd (VecMul {V} (<< {V} 1)) (VecAdd (<< {V} 2) (<< (VecMul {V} {V}) 3)))"


DATA = ROOT / "RL/fhe_rl/datasets"


def programs(which="all") -> list:
    """small: 8 small programs, 15 to 30 MB for most. networks: 6 networks, 35 to 214 MB with everything kept, 5 of them
    with 7 to 31 rotation keys (make_agent_networks.py). unseen_a and unseen_b: the 62 benchmarks never used in training, one of
    two each. To choose between methods: unseen_a. unseen_b is for the last test only, once the method is chosen."""
    named = [("rotations", ROTATIONS)]
    lines = sorted((x.strip() for x in (DATA / "benchmarks.txt").read_text().splitlines() if x.strip()), key=len)
    names = ("dot_product_3", "dot_product_5", "lin_reg_4", "dot_product_8", "l2_distance_5", "unnamed_28", "max_4")
    named += zip(names, lines[:21:3])
    if which in ("unseen_a", "unseen_b"):
        known = {e for _, e in programs("all")}
        others = sorted(set(lines) - known, key=lambda x: (len(x), x))
        return [(f"unseen_{i}", e) for i, e in enumerate(others) if i % 2 == (which == "unseen_b")]
    networks = []
    for file in ("dnn_benchmarks_scaled.txt", "agent_networks.txt"):
        for line in (DATA / file).read_text().splitlines():
            expr, _, name = line.strip().rpartition(":")
            if expr and (file == "agent_networks.txt" or name.strip() in OLD_NETWORKS):
                networks.append((name.strip(), expr.strip()))
    return {"small": named, "networks": networks, "all": named + networks}[which]


def use_unified():
    import pytrs.config
    from fhe_rl.config import set_framework
    pytrs.config.framework = "unified"
    set_framework("unified")


def make_env(rank, reward, backend, max_steps, seed, exprs, phases="interleaved", low_share=None, judge="delivered", options=(), done=0):
    def init():
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed + rank)
        use_unified()
        from fhe_rl.env_agent import fheEnvAgent
        from fhe_rl.utils import create_rules, load_embeddings_from_config
        from stable_baselines3.common.monitor import Monitor
        rules = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt"))
        embedder, _ = load_embeddings_from_config(embedder_type="gnn")
        # Each environment has its own order: else all of them would train on the same part of the dataset at the same time.
        order = np.random.default_rng([seed, rank, done]).permutation(len(exprs))      # done: a training that continues goes on with others
        env = fheEnvAgent(rules, [exprs[i] for i in order], embeddings_model=embedder, memory_backend=backend, reward=reward,
                          max_steps=max_steps, verbose=False, record_states=True, useful_budgets=True, unconstrained_share=0.0, phases=phases, low_share=low_share, judge=judge, **dict(options))
        env.reset(seed=seed + rank)
        return Monitor(env)
    return init


# ---------------------------------------------------------------- evaluation, in as many processes as environments

METHODS = {"random actions": "random", "network, not trained": "untrained", "simple rule, no rewriting": "",
           "rewrites, then simple rule": "", "guided rewrites, then rule": "", "network, trained": "trained", "network, trained, best choice": "trained_best_choice",
           "keys, then guided, then rule": "", "network, trained, attempts": "", "all the simple methods": ""}      # at the end: the position of a method is in its random seed
# The same episodes as these methods, but the simple rule plans the program they chose: what the plan alone is worth.
THEN_RULE = {"network, trained": "network, trained, then rule", "network, trained, best choice": "network, trained, best choice, then rule"}
DETAILS = ("limit_mb", "start_ms", "time_ms", "peak_mb", "over", "keys_start", "keys", "moved_mb", "start_fits", "then_rule")
_own = {}                           # what a process of the evaluation keeps between two tasks
EPISODE_SECONDS = 900               # an episode of the tests stops there and delivers its best program: 6 to 25 s are usual
ANSWER_SECONDS = 3600               # no answer for so long: a process of the tests is blocked or dead


def start_process(reward, backend, max_steps, seed, exprs, rewrites, phases, judge, options=()):
    from multiprocessing.util import Finalize
    from fhe_rl.policy_agent import AgentPolicy
    env = make_env(1000, reward, backend, max_steps, seed, exprs, phases, judge=judge, options=options)().unwrapped
    _own.update(env=env, seed=seed, exprs=exprs, rewrites=rewrites, weights=None,
                policy=AgentPolicy(env.observation_space, env.action_space, lambda _: 3e-4))
    Finalize(None, env.close, exitpriority=10)      # the compiler's process and its files


def own_spaces() -> tuple:
    return _own["env"].observation_space, _own["env"].action_space


def own_spaces_of(pool) -> tuple:
    with contextlib.closing(pool()) as p:
        return p.apply(own_spaces)


def several_attempts(env, policy, weights, expr, share, patience: int = 15) -> float | None:
    """The same number of actions as one episode, but the agent starts again from the first program after END, or after
    ``patience`` planning actions without a better program. For an agent trained without the option attempts. None: nothing fits."""
    import torch
    if weights != _own["weights"]:
        policy.load_state_dict(torch.load(weights, map_location="cpu"))
        _own["weights"] = weights
    best, done = None, 0
    while done < env.max_steps:
        obs, _ = env.reset(options=dict(expression=expr, budget_share=share))
        since, over = 0, False
        while done < env.max_steps and since < patience and not over:
            known = env.best_score
            obs, _, over, _, _ = env.step(policy.predict(obs)[0])
            done, since = done + 1, 0 if env.best_score > known or not env.planned else since + 1
        if env.best and (best is None or env.best[1].time_ms / env.initial_ops < best):
            best = env.best[1].time_ms / env.initial_ops
    return best


def details_of(env, first: str, plan) -> dict:
    """What the comparisons of the constrained agents also look at (scripts/compare_agents.py). ``over``: how much the peak is over
    the limit, as a share of it. ``start_fits``: the first program fits with everything kept, there is nothing to plan."""
    from fhe_rl.agent_baselines import keep_rule
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    start, ruled = env._compile(first), keep_rule(Plan.start(plan.program, env.limit), env.limit)
    return dict(limit_mb=round(env.limit / MB, 3), start_ms=round(env.initial_ops, 5), time_ms=round(plan.time_ms, 5), peak_mb=round(plan.peak / MB, 3),
                over=round(0.0 if plan.fits(env.limit) else plan.peak / env.limit - 1, 5), keys_start=len(start.rotation_steps),
                keys=len(plan.program.rotation_steps), moved_mb=round(plan.moved / MB, 3),
                start_fits=int(Plan(start, start.first_order, {}, False).fits(env.limit)),
                then_rule=round(ruled.time_ms / env.initial_ops, 5) if ruled.fits(env.limit) else None)


def one_episode(task) -> tuple:
    """(program, share, time of the delivered program / of the starting plan or None, steps for the log, effort: programs
    compiled and seconds). Nothing is kept from the episodes before, so that the effort of each method is its own."""
    import torch
    from fhe_rl.agent_baselines import best_first, keep_rule, keys_then_guided, rewrite_then_keep, together
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    method, weights, p, share, episode = task
    env, policy, expr = _own["env"], _own["policy"], _own["exprs"][p]
    numbers = [_own["seed"], list(METHODS).index(method), p, round(100 * share), episode]     # the same whatever the process
    rng = np.random.default_rng(numbers)
    torch.manual_seed(int(rng.integers(2**31)))
    env.forget()
    env.estimator.compilations, began = 0, time.time()
    effort = lambda: (env.estimator.compilations, time.time() - began)
    if method == "network, trained, attempts":
        return p, share, several_attempts(env, policy, weights, expr, share), [], effort()
    if not METHODS[method]:
        program = env._compile(expr)
        mb = env.useful_budget(program, share)
        start = Plan.start(program, mb * MB)
        phases, env.phases = env.phases, "interleaved"      # the methods without learning are the same for every agent
        plan = keep_rule(start, mb * MB) if "no rewriting" in method else \
            (together if "all the" in method else keys_then_guided if "keys" in method else best_first if "guided" in method else rewrite_then_keep)(env, expr, mb, _own["rewrites"], rng)[1]
        env.phases = phases
        spent = effort()
        env.limit, env.initial_ops = mb * MB, start.time_ms
        return p, share, plan.time_ms / start.time_ms, [], spent, details_of(env, expr, plan)
    if weights and weights != _own["weights"]:
        policy.load_state_dict(torch.load(weights, map_location="cpu"))
        _own["weights"] = weights
    act = (lambda obs: env.random_action(rng, end=0)) if method == "random actions" else \
        (lambda obs: policy.predict(obs, deterministic="best choice" in method)[0])
    obs, _ = env.reset(options=dict(expression=expr, budget_share=share))
    steps, finished = [], False
    while not finished and time.time() - began < EPISODE_SECONDS:
        obs, reward, finished, _, info = env.step(act(obs))
        steps.append((info, reward, finished))
    if not finished:
        attempts, env.attempts = env.attempts, False                # END must end the episode, not start another attempt
        obs, reward, finished, _, info = env.step((5, 0, 0))        # END
        env.attempts = attempts
        steps.append((info, reward, finished))
        print(f"note: {method}, program {p} at {share:.0%}: stopped after {EPISODE_SECONDS} s and {len(steps)} actions", flush=True)
    spent = effort()
    return p, share, info["best"] and info["best"]["time_ms"] / info["start_time_ms"], steps, spent, details_of(env, expr, env.top[1])


def evaluate(pool, method, programs, shares, episodes, log=None, weights=None, details=None) -> tuple:
    """(program, share) -> per episode, time of the delivered program / of the starting plan (None: nothing fits), and
    the same for the effort. If a process does not answer any more, the cases without a result stay empty.
    ``details``: a dictionary to fill, (program, share) -> per episode, details_of."""
    start, found = time.time(), {(p, share): [] for p in range(programs) for share in shares}
    efforts = {case: [] for case in found}
    # The last programs, the longest, first: no process waits for one of them at the end.
    tasks = [(method, weights, p, share, i) for p in reversed(range(programs)) for share in shares for i in range(episodes)]
    answers = pool.imap(one_episode, tasks)
    for _ in tasks:
        try:
            p, share, value, steps, effort, *more = answers.next(timeout=ANSWER_SECONDS)
        except multiprocessing.TimeoutError:
            print(f"WARNING: {method}: no answer for {ANSWER_SECONDS} s, the test stops with {sum(map(len, found.values()))} "
                  f"episodes of {len(tasks)}", flush=True)
            pool.terminate()
            break
        found[p, share].append(value)
        efforts[p, share].append(effort)
        if details is not None:
            details.setdefault((p, share), []).append(more[0] if more else {})
        for info, reward, finished in steps:
            log.step(0, info, reward, finished)
        if steps:
            log.flush()
    if log:
        log.close()
    print(f"evaluated: {method}, {len(tasks)} episodes in {time.time() - start:.0f} s", flush=True)
    return found, efforts


def save(results: dict, efforts: dict, a, name: str, details: dict = {}):
    with open(a.out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reward", "seed", "method", "program", "budget_share", "episode", "time_over_start", "compilations", "seconds", *DETAILS])
        for method, found in results.items():
            for (p, share), times in found.items():
                more = details.get(method, {}).get((p, share), [])
                w.writerows([a.reward, a.seed, method, p, share, i, "" if t is None else round(t, 5), n, round(s, 3),
                             *(["" if (x := d.get(k)) is None else x for k in DETAILS] if (d := more[i] if i < len(more) else {}) else [""] * len(DETAILS))]
                            for i, (t, (n, s)) in enumerate(zip(times, efforts[method][p, share])))


def report(title: str, results: dict, efforts: dict, named: list):
    """The two tables: the mean of each method, then each program and limit."""
    # Compared only where every method always delivers something that fits. A method that sometimes delivers nothing (an agent
    # that only rewrites cannot always fit) has its own line, on its own cases, and does not reduce those of the others.
    never = {m for m, found in results.items() if any(t is None for x in found.values() for t in x)}
    whole = {m: found for m, found in results.items() if all(found.values()) and m not in never}      # a blocked test has cases without a result
    common = [c for c in results["random actions"] if all(None not in found[c] for found in whole.values())]
    print(f"\n{title} | time of the delivered program / of the starting plan (below 1: faster), mean over "
          f"{len(common)} cases (program x budget) where all the methods always fit")
    print(f"{'method':32s} {'time':>6s} {'worst case':>10s} {'compiled':>8s} {'seconds':>7s}   episodes that deliver nothing, all {len(results['random actions'])} cases")
    for method, found in [("starting plan", None), *results.items()]:
        if method in never:
            x = [np.mean(t) for t in found.values() if t and None not in t]
            print(f"{method:32s} {np.mean(x) if x else float('nan'):6.3f} on its {len(x)} cases that always fit; episodes that deliver nothing: "
                  f"{np.mean([t is None for x in found.values() for t in x]):.0%}")
            continue
        if found and method not in whole:
            print(f"{method:32s} incomplete: {sum(map(bool, found.values()))} cases of {len(found)}, see CASES")
            continue
        case = [np.mean(found[c]) for c in common] if found else [1.0]
        nothing = f"{np.mean([t is None for x in found.values() for t in x]):.0%}" if found else ""
        n, s = np.mean([x for e in efforts[method].values() for x in e], 0) if found else (0, 0)       # per episode
        print(f"{method:32s} {np.mean(case) if case else float('nan'):6.3f} {max(case, default=float('nan')):10.3f} {n:8.1f} {s:7.1f}   {nothing}")
    short = {"random": "random actions", "untrained": "network, not trained", "trained": "network, trained",
             "best choice": "network, trained, best choice", "simple rule": "simple rule, no rewriting",
             "rewr.+rule": "rewrites, then simple rule", "guided+rule": "guided rewrites, then rule", "keys+guided": "keys, then guided, then rule", "all simple": "all the simple methods", "attempts": "network, trained, attempts",
             "tr.+rule": "network, trained, then rule", "best+rule": "network, trained, best choice, then rule"}
    short = {k: m for k, m in short.items() if m in results}
    print("\nCASES (mean over the episodes)\nprogram             limit " + " ".join(f"{x:>12s}" for x in short))
    for p, share in results["random actions"]:
        cells = [[t for t in results[m][p, share] if t is not None] for m in short.values()]
        print(f"{named[p][0][:18]:18s} {share:6.0%} " + " ".join(f"{np.mean(x):12.3f}" if x else f"{'none':>12s}" for x in cells))
    print(flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--reward", default="lagrangian", choices=("lagrangian", "best_so_far"))
    a.add_argument("--penalty", default="violation", choices=("violation", "original"), help="multiplier of reward A")
    a.add_argument("--judge", default="delivered", choices=("delivered", "last"), help="what the end of an episode judges, reward A")
    a.add_argument("--gamma", type=float, default=1.0, help="0.99 for the discount of the current agent")
    a.add_argument("--phases", default="interleaved", choices=("interleaved", "two_phase", "plan_only", "rewrite_only"),
                   help="two_phase: the same agent, but no rewriting after its first planning action")
    a.add_argument("--actions", default="rewrites_plan", choices=("rewrites_plan", "rewrites"),
                   help="rewrites_plan: the single agent, it rewrites and plans the memory; rewrites: the agent of before, of the branch "
                   "unified-ram-film, with its own environment, network, reward and training (old_agent.py)")
    a.add_argument("--old-method", default="lagrangian_pid", choices=("lagrangian_pid", "lagrangian_conditioned", "ppo_lagrangian", "feasibility_first"),
                   help="with --actions rewrites: how the agent of before respects the memory limit")
    a.add_argument("--old-args", default="", help="with --actions rewrites: more arguments for its training command, after those of before")
    a.add_argument("--limits", default="balanced", choices=("tight", "balanced"), help="memory limits of the training. balanced: half of them below "
                   "the memory with everything kept; with tight, 83% of the programs of final_llm_dataset.txt have nothing to plan at the start")
    a.add_argument("--shares", default="0.1,0.3,0.4,0.6,0.9", help="memory limits of the tests: 0 smallest, 1 twice everything kept")
    a.add_argument("--backend", default="heongpu", choices=("heongpu", "lattigo"))
    a.add_argument("--steps", type=int, default=5_000_000, help="actions of the training, those before --resume included")
    a.add_argument("--resume", type=Path, help="folder of a training that was stopped: it continues from its last checkpoint")
    a.add_argument("--save-every", type=int, default=100_000, help="actions between two checkpoints")
    a.add_argument("--envs", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--train-on", default="llm", choices=("llm", "tests"), help="llm: final_llm_dataset.txt and small networks (training_programs.py), the same for the agent of before; "
                   "tests: the programs of the tests themselves, as until 29 December")
    a.add_argument("--sample", type=int, default=0, help="with --train-on llm: only this number of its lines, for a quick check")
    a.add_argument("--network-share", type=float, default=0.1, help="with --train-on llm: share of the small generated networks")
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--rollout", type=int, default=2048, help="actions per environment between two updates")
    a.add_argument("--epochs", type=int, default=15)
    a.add_argument("--clip-vf", type=float, default=0.0, help="clip of the value in PPO; 0: none; 0.2 for the agent of before")
    a.add_argument("--programs", default="all", choices=("small", "networks", "all", "unseen_a", "unseen_b"))
    a.add_argument("--only", help="positions of the programs to use, for a quick check: 0,8")
    a.add_argument("--max-steps", type=int, default=150)
    a.add_argument("--episodes", type=int, default=3)
    a.add_argument("--rewrites", type=int, default=50, help="of the baseline that rewrites, then plans")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--options", default="", help="of the environment, tested one by one: offload_where_over,attempts,program_signal,rule_plans")
    a.add_argument("--patience", type=int, default=15, help="with the option attempts: actions without a better program before a new attempt")
    a.add_argument("--vf-coef", type=float, default=0.5, help="weight of the value loss (stable-baselines3: 0.5)")
    a.add_argument("--return-scale", type=float, default=25.0, help="PPO sees the rewards divided by this (algos/reward_scale.py); 25: the "
                   "measured spread of the returns")
    a.add_argument("--weights", type=Path, help="no training: test this <name>_trained.pt of an earlier job, with the same --phases and --options, "
                   "or, with --actions rewrites, this model .zip of the agent of before")
    parser, a = a, a.parse_args()
    old = a.actions == "rewrites"
    chosen = tuple(x for x in a.options.split(",") if x)
    if set(chosen) - {"offload_where_over", "attempts", "program_signal", "rule_plans"}:
        raise SystemExit(f"unknown options: {chosen}")
    if old:
        ours = [x for x in ("reward", "penalty", "judge", "gamma", "phases", "limits", "max_steps", "options", "vf_coef", "return_scale", "train_on", "lr", "rollout", "epochs", "clip_vf")
                if getattr(a, x) != parser.get_default(x)]
        if ours:
            raise SystemExit(f"--actions rewrites is the agent of before, with its own settings: remove {', '.join(ours)}")
    a.options = tuple((x, True) for x in chosen) + ((("patience", a.patience),) if "attempts" in chosen else ())
    if a.penalty == "original":
        a.judge = "last"
    a.out.mkdir(parents=True, exist_ok=True)

    use_unified()
    named = programs(a.programs)
    named = [named[int(i)] for i in a.only.split(",")] if a.only else named
    (a.out / "programs.txt").write_text("\n".join(n for n, _ in named) + "\n")       # for explain_agent_episode.py
    print("programs: " + ", ".join(f"{i} {n}" for i, (n, _) in enumerate(named)), flush=True)
    if old:
        import old_agent
        return old_agent.run(a, named)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from fhe_rl.agent_log import EpisodeCallback, EpisodeLog, LearningCallback, SaveCallback, last_checkpoint
    from fhe_rl.callbacks import EntCoefScheduler, linear_schedule
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper
    from fhe_rl.algos.lagrangian_violation import ViolationLagrangianWrapper
    from fhe_rl.algos.reward_scale import RewardScale
    from fhe_rl.policy_agent import AgentPolicy
    exprs, shares, name = [e for _, e in named], tuple(float(x) for x in a.shares.split(",")), f"{a.reward}_seed{a.seed}" + ("" if a.phases == "interleaved" else f"_{a.phases}") \
        + ("" if a.gamma == 1 else f"_gamma{a.gamma:g}") + ("_original" if a.reward == "lagrangian" and a.penalty == "original" else
           "_last" if a.reward == "lagrangian" and a.judge == "last" else "") \
        + "".join(f"_{x}{a.patience}" if x == "attempts" else f"_{x}" for x in chosen) + ("" if a.vf_coef == 0.5 else f"_vf{a.vf_coef:g}") + ("" if a.return_scale == 25 else f"_scale{a.return_scale:g}") \
        + ("_tests" if a.train_on == "tests" else "" if a.network_share == 0.1 else f"_networks{a.network_share:g}")
    pool = lambda: multiprocessing.get_context("spawn").Pool(
        a.envs, start_process, (a.reward, a.backend, a.max_steps, a.seed, exprs, a.rewrites, a.phases, a.judge, a.options))
    saved = lambda method: METHODS[method] and EpisodeLog(a.out, f"{name}_eval_{METHODS[method]}", exprs)

    def test(names, weights: Path, policy=None):
        """Each method with its number of episodes per case. The processes of the evaluation and those of the training
        never exist together: they would need twice the memory. Without ``policy``, a new network is made."""
        with contextlib.closing(pool()) as p:
            if policy is None:
                torch.manual_seed(a.seed)
                policy = AgentPolicy(*p.apply(own_spaces), lambda _: 3e-4)
            torch.save(policy.state_dict(), weights)
            for m, n in names.items():
                details[m] = {}
                results[m], efforts[m] = evaluate(p, m, len(exprs), shares, n, saved(m), str(weights), details[m])
                if m in THEN_RULE:                       # the same episodes, their program planned by the simple rule
                    results[THEN_RULE[m]] = {c: [d.get("then_rule") for d in details[m].get(c, [])] for c in results[m]}
                    efforts[THEN_RULE[m]] = efforts[m]
                save(results, efforts, a, name, details)          # now: a job can be stopped before its end
                if not all(results[m].values()):         # its processes were stopped
                    break
        p.join()

    results, efforts, details = {}, {}, {}
    start, untrained = time.time(), a.out / f"{name}_untrained.pt"
    test({"random actions": a.episodes, "network, not trained": a.episodes, "simple rule, no rewriting": 1,
          "rewrites, then simple rule": min(2, a.episodes), "guided rewrites, then rule": min(2, a.episodes), "keys, then guided, then rule": min(2, a.episodes), "all the simple methods": min(2, a.episodes)}, untrained)
    print(f"evaluated before training in {time.time() - start:.0f} s", flush=True)
    report("BEFORE THE TRAINING", results, efforts, named)
    final = {"network, trained": a.episodes, "network, trained, best choice": 1} | ({} if "attempts" in chosen else {"network, trained, attempts": a.episodes})
    if a.weights:
        policy = AgentPolicy(*own_spaces_of(pool), lambda _: 3e-4)
        policy.load_state_dict(torch.load(a.weights, map_location="cpu"))
        test(final, a.out / f"{name}_tested.pt", policy)
        report(f"RESULT {name}, weights of {a.weights}", results, efforts, named)
        return

    from training_programs import training_programs
    learned = training_programs(exprs, a.network_share, a.sample) if a.train_on == "llm" else exprs
    checkpoint, done = last_checkpoint(a.resume, name) if a.resume else (None, 0)
    venv = SubprocVecEnv([make_env(i, a.reward, a.backend, a.max_steps, a.seed, learned, a.phases, 0.75 if a.limits == "tight" else None, a.judge, a.options, done) for i in range(a.envs)], start_method="spawn")
    if a.reward == "lagrangian":
        venv = (ViolationLagrangianWrapper if a.penalty == "violation" else PIDLagrangianWrapper)(venv)
    multiplier = venv if a.reward == "lagrangian" else None
    if a.return_scale != 1:
        venv = RewardScale(venv, a.return_scale)
    # The PPO settings of the agent of before (train.py), but no discount: an episode is judged by its result, and with
    # 0.99 a gain 150 steps later would count for 22%. And no clip of the value: with 0.2 it could hardly follow the returns.
    model = PPO(AgentPolicy, venv, learning_rate=a.lr, n_steps=a.rollout, batch_size=256, n_epochs=a.epochs, clip_range=0.1,
                clip_range_vf=a.clip_vf or None, gamma=a.gamma, gae_lambda=0.98, ent_coef=0.01, vf_coef=a.vf_coef, seed=a.seed, device="cpu", verbose=1)
    if checkpoint:
        model = PPO.load(checkpoint, env=venv, device="cpu")
        if multiplier is not None:
            for k, v in json.loads(checkpoint.with_suffix(".json").read_text()).items():
                setattr(multiplier, k, v)
        print(f"continues {checkpoint} after {done:,} actions", flush=True)
    else:
        model.policy.load_state_dict(torch.load(untrained))        # the network evaluated before
    print(f"{name}: {sum(p.numel() for p in model.policy.parameters()):,} weights, {len(learned):,} programs", flush=True)
    model.set_logger(configure(str(a.out / f"{name}_ppo"), ["stdout", "csv"]))       # losses, entropy... of each update
    start = time.time()
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()) - 1))
    log = EpisodeLog(a.out, name, learned, states_every=10 if a.steps > 300_000 else 1)  # every episode and step: scripts/show_agent_episodes.py
    model.learn(max(0, a.steps - done), reset_num_timesteps=not checkpoint, callback=[
        EpisodeCallback(log), LearningCallback(), EntCoefScheduler(linear_schedule(0.01)),
        SaveCallback(max(1, a.save_every // a.envs), a.out / "checkpoints", name, multiplier)])
    log.close()
    print(f"trained {model.num_timesteps:,} steps, {log.episodes:,} episodes in {time.time() - start:.0f} s", flush=True)
    model.save(a.out / f"{name}.zip")
    venv.close()
    test(final, a.out / f"{name}_trained.pt", model.policy)

    report(f"RESULT {name}", results, efforts, named)


if __name__ == "__main__":
    main()
