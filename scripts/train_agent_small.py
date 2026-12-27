"""Does the single agent (env_agent.py, policy_agent.py) learn anything? A small training on a few small
programs, evaluated on THE SAME programs: a check of the learning, not of the generalization.

    python scripts/train_agent_small.py --reward lagrangian --steps 100000 --seed 0 --out DIR

The memory limits are drawn where they matter: a plan of the first program always fits, never with everything kept
in memory (env_agent.py, useful_budgets). Evaluated at 25% and 75% of this range.
The delivered program is the fastest state of the episode that fits. Compared, with the same number of steps:
the starting plan, random legal actions, the network before training, the network after training."""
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
V = "(Vec a b c d e f g h)"
ROTATIONS = f"(VecAdd (VecMul {V} (<< {V} 1)) (VecAdd (<< {V} 2) (<< (VecMul {V} {V}) 3)))"


def programs(n: int) -> list:
    lines = [x.strip() for x in (ROOT / "RL/fhe_rl/datasets/benchmarks.txt").read_text().splitlines() if x.strip()]
    lines = sorted(lines, key=len)
    return [ROTATIONS] + lines[:3 * (n - 1):3]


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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--reward", default="lagrangian", choices=("lagrangian", "best_so_far"))
    a.add_argument("--backend", default="heongpu", choices=("heongpu", "lattigo"))
    a.add_argument("--steps", type=int, default=100_000)
    a.add_argument("--envs", type=int, default=3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--programs", type=int, default=8)
    a.add_argument("--max-steps", type=int, default=40)
    a.add_argument("--episodes", type=int, default=8)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    use_unified()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from fhe_rl.agent_log import EpisodeCallback, EpisodeLog
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper
    from fhe_rl.policy_agent import AgentPolicy
    exprs, shares, name = programs(a.programs), (0.25, 0.75), f"{a.reward}_seed{a.seed}"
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
    print(f"evaluated before training in {time.time() - start:.0f} s", flush=True)
    start = time.time()
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()) - 1))
    log = EpisodeLog(a.out, name, exprs)    # every episode and step: scripts/show_agent_episodes.py
    model.learn(a.steps, callback=EpisodeCallback(log))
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


if __name__ == "__main__":
    main()
