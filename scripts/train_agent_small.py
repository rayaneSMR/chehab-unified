"""Does the single agent (env_agent.py, policy_agent.py) learn anything? A small training on a few
programs, evaluated on THE SAME programs: a check of the learning, not of the generalization.

    python scripts/train_agent_small.py --reward best_so_far --steps 200000 --seed 0 --out DIR

The memory limits are drawn from the smallest memory of the first program to twice what it takes with everything
kept (env_agent.py, useful_budgets). Evaluated at 20%, 50% and 80% of this range.
The delivered program is the fastest state of the episode that fits. Compared, with the same number of steps:
the starting plan, random legal actions, the network before and after training, and two methods without learning
(agent_baselines.py): the simple rule that keeps in memory what saves the most while it fits, without rewriting,
and the same rule after a search over the rewrites. The agent is useful only if it beats both."""
import argparse
import csv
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


def make_env(rank, reward, backend, max_steps, seed, exprs):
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
                          max_steps=max_steps, verbose=False, record_states=True, useful_budgets=True, unconstrained_share=0.1)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return init


def evaluate(env, act, shares, episodes, log) -> dict:
    """(program, share) -> per episode, time of the delivered program / of the starting plan; None: nothing fits."""
    found = {}
    for p, expr in enumerate(env.expressions):
        for share in shares:
            times = found[p, share] = []
            for _ in range(episodes):
                obs, _ = env.reset(options=dict(expression=expr, budget_share=share))
                finished = False
                while not finished:
                    obs, reward, finished, _, info = env.step(act(obs))
                    log.step(0, info, reward, finished)
                times.append(info["best"] and info["best"]["time_ms"] / info["start_time_ms"])
    log.close()
    return found


def baseline(env, deliver, shares, episodes) -> dict:
    """As ``evaluate``, for deliver(expression, budget in MB) -> plan."""
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    found = {}
    for p, expr in enumerate(env.expressions):
        program = env._compile(expr)
        for share in shares:
            budget = env.useful_budget(program, share)
            start = Plan.start(program, budget * MB).time_ms
            found[p, share] = [deliver(expr, budget).time_ms / start for _ in range(episodes)]
    return found


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--reward", default="best_so_far", choices=("lagrangian", "best_so_far"))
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
    a.out.mkdir(parents=True, exist_ok=True)

    use_unified()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from fhe_rl.agent_baselines import keep_rule, rewrite_then_keep
    from fhe_rl.agent_log import EpisodeCallback, EpisodeLog
    from fhe_rl.agent_plan import Plan
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper
    from fhe_rl.compiled_memory import MB
    from fhe_rl.policy_agent import AgentPolicy
    named = programs(a.programs)
    named = [named[int(i)] for i in a.only.split(",")] if a.only else named
    exprs, shares, name = [e for _, e in named], (0.2, 0.5, 0.8), f"{a.reward}_seed{a.seed}"
    print("programs: " + ", ".join(f"{i} {n}" for i, (n, _) in enumerate(named)), flush=True)
    test = make_env(1000, a.reward, a.backend, a.max_steps, a.seed, exprs)().unwrapped
    test.expressions = exprs
    rng = np.random.default_rng(a.seed)
    venv = SubprocVecEnv([make_env(i, a.reward, a.backend, a.max_steps, a.seed, exprs) for i in range(a.envs)], start_method="spawn")
    if a.reward == "lagrangian":            # reward A: the multiplier of the current agent
        venv = PIDLagrangianWrapper(venv)
    # The PPO settings of the current agent (train.py), with smaller rollouts; no discount for best_so_far,
    # whose return is then exactly the improvement of the delivered program.
    model = PPO(AgentPolicy, venv, learning_rate=3e-4, n_steps=1536 // a.envs, batch_size=256, n_epochs=8, clip_range=0.1,
                gamma=1.0 if a.reward == "best_so_far" else 0.99, gae_lambda=0.98, ent_coef=0.01, seed=a.seed, device="cpu", verbose=1)
    print(f"{name}: {sum(p.numel() for p in model.policy.parameters()):,} weights, {len(exprs)} programs", flush=True)
    network = lambda deterministic: lambda obs: model.policy.predict(obs, deterministic=deterministic)[0]
    model.set_logger(configure(str(a.out / f"{name}_ppo"), ["stdout", "csv"]))       # losses, entropy... of each update
    saved = lambda method: EpisodeLog(a.out, f"{name}_eval_{method}", exprs)
    results, start = {}, time.time()
    results["random actions"] = evaluate(test, lambda obs: test.random_action(rng, end=0), shares, a.episodes, saved("random"))
    results["network, not trained"] = evaluate(test, network(False), shares, a.episodes, saved("untrained"))
    results["simple rule, no rewriting"] = baseline(
        test, lambda expr, mb: keep_rule(Plan.start(test._compile(expr), mb * MB), mb * MB), shares, 1)
    results["rewrites, then simple rule"] = baseline(
        test, lambda expr, mb: rewrite_then_keep(test, expr, mb, a.rewrites, rng)[1], shares, min(2, a.episodes))
    print(f"evaluated before training in {time.time() - start:.0f} s", flush=True)
    start = time.time()
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()) - 1))
    log = EpisodeLog(a.out, name, exprs)    # every episode and step: scripts/show_agent_episodes.py
    model.learn(a.steps, callback=[EpisodeCallback(log), CheckpointCallback(
        max(1, 50_000 // a.envs), str(a.out / "checkpoints"), name)])
    log.close()
    print(f"trained {model.num_timesteps:,} steps, {log.episodes:,} episodes in {time.time() - start:.0f} s", flush=True)
    model.save(a.out / f"{name}.zip")
    venv.close()
    results["network, trained"] = evaluate(test, network(False), shares, a.episodes, saved("trained"))
    results["network, trained, best choice"] = evaluate(test, network(True), shares, 1, saved("trained_best_choice"))
    test.close()

    with open(a.out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reward", "seed", "method", "program", "budget_share", "episode", "time_over_start"])
        for method, found in results.items():
            for (p, share), times in found.items():
                w.writerows([a.reward, a.seed, method, p, share, i, "" if t is None else round(t, 5)] for i, t in enumerate(times))
    # Compared only where every method always delivers something that fits.
    common = [c for c in results["random actions"] if all(None not in found[c] for found in results.values())]
    print(f"\nRESULT {name} | time of the delivered program / of the starting plan (below 1: faster), mean over "
          f"{len(common)} cases (program x budget) where all the methods always fit")
    print(f"{'method':32s} {'time':>6s} {'worst case':>10s}   episodes that deliver nothing, all {len(results['random actions'])} cases")
    for method, found in [("starting plan", None), *results.items()]:
        case = [np.mean(found[c]) for c in common] if found else [1.0]
        nothing = f"{np.mean([t is None for x in found.values() for t in x]):.0%}" if found else ""
        print(f"{method:32s} {np.mean(case) if case else float('nan'):6.3f} {max(case, default=float('nan')):10.3f}   {nothing}")

    short = {"random": "random actions", "trained": "network, trained", "best choice": "network, trained, best choice",
             "simple rule": "simple rule, no rewriting", "rewr.+rule": "rewrites, then simple rule"}
    print("\nCASES (mean over the episodes)\nprogram             limit " + " ".join(f"{x:>12s}" for x in short))
    for p, share in results["random actions"]:
        cells = [[t for t in results[m][p, share] if t is not None] for m in short.values()]
        print(f"{named[p][0][:18]:18s} {share:6.0%} " + " ".join(f"{np.mean(x):12.3f}" if x else f"{'none':>12s}" for x in cells))


if __name__ == "__main__":
    main()
