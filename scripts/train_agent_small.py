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
    with 7 to 31 rotation keys (make_agent_networks.py)."""
    named = [("rotations", ROTATIONS)]
    lines = sorted((x.strip() for x in (DATA / "benchmarks.txt").read_text().splitlines() if x.strip()), key=len)
    names = ("dot_product_3", "dot_product_5", "lin_reg_4", "dot_product_8", "l2_distance_5", "unnamed_28", "max_4")
    named += zip(names, lines[:21:3])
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


def make_env(rank, reward, backend, max_steps, seed, exprs, phases="interleaved", low_share=None, judge="delivered"):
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
        shift = rank % len(exprs)           # the environments do not all start with the same program
        env = fheEnvAgent(rules, exprs[shift:] + exprs[:shift], embeddings_model=embedder, memory_backend=backend, reward=reward,
                          max_steps=max_steps, verbose=False, record_states=True, useful_budgets=True, unconstrained_share=0.0, phases=phases, low_share=low_share, judge=judge)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return init


# ---------------------------------------------------------------- evaluation, in as many processes as environments

METHODS = {"random actions": "random", "network, not trained": "untrained", "simple rule, no rewriting": "",
           "rewrites, then simple rule": "", "guided rewrites, then rule": "", "network, trained": "trained", "network, trained, best choice": "trained_best_choice"}
_own = {}                           # what a process of the evaluation keeps between two tasks
EPISODE_SECONDS = 900               # an episode of the tests stops there and delivers its best program: 6 to 25 s are usual
ANSWER_SECONDS = 3600               # no answer for so long: a process of the tests is blocked or dead


def start_process(reward, backend, max_steps, seed, exprs, rewrites, phases, judge):
    from multiprocessing.util import Finalize
    from fhe_rl.policy_agent import AgentPolicy
    env = make_env(1000, reward, backend, max_steps, seed, exprs, phases, judge=judge)().unwrapped
    _own.update(env=env, seed=seed, exprs=exprs, rewrites=rewrites, weights=None,
                policy=AgentPolicy(env.observation_space, env.action_space, lambda _: 3e-4))
    Finalize(None, env.close, exitpriority=10)      # the compiler's process and its files


def own_spaces() -> tuple:
    return _own["env"].observation_space, _own["env"].action_space


def one_episode(task) -> tuple:
    """(program, share, time of the delivered program / of the starting plan or None, steps for the log, effort: programs
    compiled and seconds). Nothing is kept from the episodes before, so that the effort of each method is its own."""
    import torch
    from fhe_rl.agent_baselines import best_first, keep_rule, rewrite_then_keep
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
    if not METHODS[method]:
        program = env._compile(expr)
        mb = env.useful_budget(program, share)
        start = Plan.start(program, mb * MB)
        phases, env.phases = env.phases, "interleaved"      # the methods without learning are the same for every agent
        plan = keep_rule(start, mb * MB) if "no rewriting" in method else \
            (best_first if "guided" in method else rewrite_then_keep)(env, expr, mb, _own["rewrites"], rng)[1]
        env.phases = phases
        return p, share, plan.time_ms / start.time_ms, [], effort()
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
        obs, reward, finished, _, info = env.step((5, 0, 0))        # END
        steps.append((info, reward, finished))
        print(f"note: {method}, program {p} at {share:.0%}: stopped after {EPISODE_SECONDS} s and {len(steps)} actions", flush=True)
    return p, share, info["best"] and info["best"]["time_ms"] / info["start_time_ms"], steps, effort()


def evaluate(pool, method, programs, shares, episodes, log=None, weights=None) -> tuple:
    """(program, share) -> per episode, time of the delivered program / of the starting plan (None: nothing fits), and
    the same for the effort. If a process does not answer any more, the cases without a result stay empty."""
    start, found = time.time(), {(p, share): [] for p in range(programs) for share in shares}
    efforts = {case: [] for case in found}
    # The last programs, the longest, first: no process waits for one of them at the end.
    tasks = [(method, weights, p, share, i) for p in reversed(range(programs)) for share in shares for i in range(episodes)]
    answers = pool.imap(one_episode, tasks)
    for _ in tasks:
        try:
            p, share, value, steps, effort = answers.next(timeout=ANSWER_SECONDS)
        except multiprocessing.TimeoutError:
            print(f"WARNING: {method}: no answer for {ANSWER_SECONDS} s, the test stops with {sum(map(len, found.values()))} "
                  f"episodes of {len(tasks)}", flush=True)
            pool.terminate()
            break
        found[p, share].append(value)
        efforts[p, share].append(effort)
        for info, reward, finished in steps:
            log.step(0, info, reward, finished)
        if steps:
            log.flush()
    if log:
        log.close()
    print(f"evaluated: {method}, {len(tasks)} episodes in {time.time() - start:.0f} s", flush=True)
    return found, efforts


def save(results: dict, efforts: dict, a, name: str):
    with open(a.out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reward", "seed", "method", "program", "budget_share", "episode", "time_over_start", "compilations", "seconds"])
        for method, found in results.items():
            for (p, share), times in found.items():
                w.writerows([a.reward, a.seed, method, p, share, i, "" if t is None else round(t, 5), n, round(s, 3)]
                            for i, (t, (n, s)) in enumerate(zip(times, efforts[method][p, share])))


def report(title: str, results: dict, efforts: dict, named: list):
    """The two tables: the mean of each method, then each program and limit."""
    # Compared only where every method always delivers something that fits.
    whole = {m: found for m, found in results.items() if all(found.values())}      # a blocked test has cases without a result
    common = [c for c in results["random actions"] if all(None not in found[c] for found in whole.values())]
    print(f"\n{title} | time of the delivered program / of the starting plan (below 1: faster), mean over "
          f"{len(common)} cases (program x budget) where all the methods always fit")
    print(f"{'method':32s} {'time':>6s} {'worst case':>10s} {'compiled':>8s} {'seconds':>7s}   episodes that deliver nothing, all {len(results['random actions'])} cases")
    for method, found in [("starting plan", None), *results.items()]:
        if found and method not in whole:
            print(f"{method:32s} incomplete: {sum(map(bool, found.values()))} cases of {len(found)}, see CASES")
            continue
        case = [np.mean(found[c]) for c in common] if found else [1.0]
        nothing = f"{np.mean([t is None for x in found.values() for t in x]):.0%}" if found else ""
        n, s = np.mean([x for e in efforts[method].values() for x in e], 0) if found else (0, 0)       # per episode
        print(f"{method:32s} {np.mean(case) if case else float('nan'):6.3f} {max(case, default=float('nan')):10.3f} {n:8.1f} {s:7.1f}   {nothing}")
    short = {"random": "random actions", "untrained": "network, not trained", "trained": "network, trained",
             "best choice": "network, trained, best choice", "simple rule": "simple rule, no rewriting",
             "rewr.+rule": "rewrites, then simple rule", "guided+rule": "guided rewrites, then rule"}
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
    a.add_argument("--phases", default="interleaved", choices=("interleaved", "two_phase", "plan_only"),
                   help="two_phase: the same agent, but no rewriting after its first planning action")
    a.add_argument("--limits", default="tight", choices=("tight", "balanced"), help="memory limits of the training")
    a.add_argument("--shares", default="0.1,0.3,0.4,0.6,0.9", help="memory limits of the tests: 0 smallest, 1 twice everything kept")
    a.add_argument("--backend", default="heongpu", choices=("heongpu", "lattigo"))
    a.add_argument("--steps", type=int, default=200_000)
    a.add_argument("--envs", type=int, default=3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--programs", default="all", choices=("small", "networks", "all"))
    a.add_argument("--only", help="positions of the programs to use, for a quick check: 0,8")
    a.add_argument("--max-steps", type=int, default=150)
    a.add_argument("--episodes", type=int, default=3)
    a.add_argument("--rewrites", type=int, default=50, help="of the baseline that rewrites, then plans")
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    if a.penalty == "original":
        a.judge = "last"
    a.out.mkdir(parents=True, exist_ok=True)

    use_unified()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from fhe_rl.agent_log import EpisodeCallback, EpisodeLog
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper
    from fhe_rl.algos.lagrangian_violation import ViolationLagrangianWrapper
    from fhe_rl.policy_agent import AgentPolicy
    named = programs(a.programs)
    named = [named[int(i)] for i in a.only.split(",")] if a.only else named
    exprs, shares, name = [e for _, e in named], tuple(float(x) for x in a.shares.split(",")), f"{a.reward}_seed{a.seed}" + ("" if a.phases == "interleaved" else f"_{a.phases}") \
        + ("" if a.gamma == 1 else f"_gamma{a.gamma:g}") + ("_original" if a.reward == "lagrangian" and a.penalty == "original" else
           "_last" if a.reward == "lagrangian" and a.judge == "last" else "")
    (a.out / "programs.txt").write_text("\n".join(n for n, _ in named) + "\n")       # for explain_agent_episode.py
    print("programs: " + ", ".join(f"{i} {n}" for i, (n, _) in enumerate(named)), flush=True)
    pool = lambda: multiprocessing.get_context("spawn").Pool(
        a.envs, start_process, (a.reward, a.backend, a.max_steps, a.seed, exprs, a.rewrites, a.phases, a.judge))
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
                results[m], efforts[m] = evaluate(p, m, len(exprs), shares, n, saved(m), str(weights))
                save(results, efforts, a, name)          # now: a job can be stopped before its end
                if not all(results[m].values()):         # its processes were stopped
                    break
        p.join()

    results, efforts = {}, {}
    start, untrained = time.time(), a.out / f"{name}_untrained.pt"
    test({"random actions": a.episodes, "network, not trained": a.episodes, "simple rule, no rewriting": 1,
          "rewrites, then simple rule": min(2, a.episodes), "guided rewrites, then rule": min(2, a.episodes)}, untrained)
    print(f"evaluated before training in {time.time() - start:.0f} s", flush=True)
    report("BEFORE THE TRAINING", results, efforts, named)

    venv = SubprocVecEnv([make_env(i, a.reward, a.backend, a.max_steps, a.seed, exprs, a.phases, 0.75 if a.limits == "tight" else None, a.judge) for i in range(a.envs)], start_method="spawn")
    if a.reward == "lagrangian":
        venv = (ViolationLagrangianWrapper if a.penalty == "violation" else PIDLagrangianWrapper)(venv)
    # The PPO settings of the current agent (train.py), with smaller rollouts and no discount: an episode is
    # judged by its result, and with 0.99 a gain 150 steps later would count for 22%.
    model = PPO(AgentPolicy, venv, learning_rate=3e-4, n_steps=1536 // a.envs, batch_size=256, n_epochs=8, clip_range=0.1,
                gamma=a.gamma, gae_lambda=0.98, ent_coef=0.01, seed=a.seed, device="cpu", verbose=1)
    model.policy.load_state_dict(torch.load(untrained))        # the network evaluated before
    print(f"{name}: {sum(p.numel() for p in model.policy.parameters()):,} weights, {len(exprs)} programs", flush=True)
    model.set_logger(configure(str(a.out / f"{name}_ppo"), ["stdout", "csv"]))       # losses, entropy... of each update
    start = time.time()
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()) - 1))
    log = EpisodeLog(a.out, name, exprs)    # every episode and step: scripts/show_agent_episodes.py
    model.learn(a.steps, callback=[EpisodeCallback(log), CheckpointCallback(
        max(1, 50_000 // a.envs), str(a.out / "checkpoints"), name)])
    log.close()
    print(f"trained {model.num_timesteps:,} steps, {log.episodes:,} episodes in {time.time() - start:.0f} s", flush=True)
    model.save(a.out / f"{name}.zip")
    venv.close()
    test({"network, trained": a.episodes, "network, trained, best choice": 1}, a.out / f"{name}_trained.pt", model.policy)

    report(f"RESULT {name}", results, efforts, named)


if __name__ == "__main__":
    main()
