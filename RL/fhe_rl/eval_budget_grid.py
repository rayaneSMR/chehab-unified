"""Evaluate memory-constrained policies over a grid of budgets, relative (r = B / M0) or in MB or GB.

For each policy, each program and each r (and once unconstrained), the policy rewrites the program
from its starting peak M0 with the budget B = r * M0, deterministically. The result is the best program
of the episode, the starting one included (env_unified.standing): the fastest within the budget, or the
closest to it if none is within. The columns last_* keep the program the policy ended on. Per r it reports:

A budget is a number r, or an amount of memory such as 64MB or 2GB (1 GB = 1024 MB), the same for every
program, which the policy gets as r = B / M0.

  reachable    programs whose budget some rewrite meets (B >= M_min, payoff table)
  within       share of the reachable programs whose final program meets the budget
  violation    mean relative violation (M - B) / B of the programs that exceed it
  speed        mean C_exec of the final program over that of the same policy unconstrained

    cd RL && python -m fhe_rl.eval_budget_grid --models A=ckpt_a.zip B=ckpt_b.zip C=ckpt_c.zip \\
        --payoff fhe_rl/datasets/payoff/bench.csv --out budget_grid.csv

fhe_rl/compare_budget_methods.py runs it on several models and puts their seeds together
(scripts/compare_budget_multipliers.sbatch, RL/MEMORY_BUDGETS.md section 8.8).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import pytrs.config

pytrs.config.framework = "constrained"  # what --framework unified sets (fhe_rl/__main__.py)

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from .config import get_env_class, get_tokenizer_type, set_embeddings_model_type, set_framework  # noqa: E402
from .payoff import budget_amount, min_memory_ratios  # noqa: E402
from .utils import create_rules, load_embeddings_from_config, load_expressions_named  # noqa: E402

GRID = (0.75, 0.85, 0.95, 1.05, 1.15)


def load_model(path: str, env):
    with zipfile.ZipFile(path) as z:
        if any(n.startswith("cost_critic") for n in z.namelist()):
            from .algos.ppo_lagrangian import PPOLagrangian
            return PPOLagrangian.load(path, env=env)
    return PPO.load(path, env=env)


def episode(model, env, expression: str, budget, preference) -> dict:
    """budget: r, an amount of memory ("64MB"), or None for no limit."""
    amount, absolute = budget_amount(budget) if budget is not None else (None, False)
    env.set_options({"expression": expression, "budget" if absolute else "budget_ratio": amount,
                     "preference_vector": preference})
    obs = env.reset()
    fhe = env.envs[0].env
    m0, c0 = float(fhe.initial_constraint), float(fhe.initial_cost)
    names = list(fhe.rules.keys())
    done, actions, memory = False, [], []
    best = fhe.standing(), {"m": m0, "c": c0, "final": expression}
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        actions.append(names[int(action[0]) // fhe.max_positions])
        obs, _, dones, infos = env.step(action)
        done, info = bool(dones[0]), infos[0]
        last = {"m": float(info["constraint_value"]), "c": float(info["cost"]), "final": info["expression"]}
        if not done:
            memory.append(f"{last['m']:.1f}")
        if info["standing"] > best[0]:
            best = info["standing"], last
    # The rules chosen, in order, and the memory after each (MB): what the policy did, not only where it ended.
    return {"m0": m0, "c0": c0, **best[1], "budget": float(info["budget"]), "actions": " ".join(actions),
            "memory_path": " ".join(memory), **{f"last_{k}": v for k, v in last.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="label=checkpoint.zip ...")
    p.add_argument("--dataset", default="./fhe_rl/datasets/benchmarks.txt")
    p.add_argument("--payoff", help="payoff table of the dataset (M_min, for 'reachable')")
    p.add_argument("--ratios", default=",".join(map(str, GRID)), help="budgets: r,... or 64MB,2GB,...")
    p.add_argument("--preference", default="1,0", help="w = [ops, keys] the policy runs at")
    p.add_argument("--method", default="none")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    set_framework("unified")
    set_embeddings_model_type("gnn")
    embeddings, _ = load_embeddings_from_config(get_tokenizer_type(), embedder_type="gnn")
    named = load_expressions_named(args.dataset)
    expressions = [e for e, _ in named]
    ratios = [r if budget_amount(r)[1] else float(r) for r in args.ratios.split(",")]
    preference = [float(x) for x in args.preference.split(",")]
    reach = min_memory_ratios(args.payoff, args.dataset) if args.payoff else {}

    root = Path(__file__).resolve().parent.parent
    rules = create_rules(str(root / "rules.txt"), str(root / "rotations_rules.txt"), rules_subset="all")
    rules["END"] = None
    EnvCls = get_env_class()
    env = DummyVecEnv([lambda: Monitor(EnvCls(rules, expressions, max_positions=16, embeddings_model=embeddings,
                                              constraint_method=args.method, constraint_metric="mem",
                                              verbose=False))])

    rows = []
    for spec in args.models:
        label, path = spec.split("=", 1)
        model = load_model(path, env)
        for expression, name in named:
            try:
                free = episode(model, env, expression, None, preference)
            except Exception as e:
                print(f"[{label}] {name}: {type(e).__name__}: {e}", flush=True)
                continue
            rows.append({"model": label, "program": name, "start": expression, "ratio": "none", **free,
                         "reachable": "", "within": "", "speed": 1.0})
            for r in ratios:
                res = episode(model, env, expression, r, preference)
                reachable = (res["budget"] / res["m0"] >= reach[expression] - 1e-9) if expression in reach else ""
                rows.append({"model": label, "program": name, "start": expression, "ratio": r, **res,
                             "reachable": reachable,
                             "within": res["m"] <= res["budget"] * (1 + 1e-9),
                             "speed": res["c"] / free["c"] if free["c"] else ""})
            print(f"[{label}] {name} done", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'model':<6} {'r':<6} {'reachable':>9} {'within':>8} {'violation':>9} {'speed':>7}")
    groups = defaultdict(list)
    for row in rows:
        if row["ratio"] != "none":
            groups[(row["model"], row["ratio"])].append(row)
    for (label, r), rs in sorted(groups.items(), key=lambda g: (g[0][0], budget_amount(g[0][1])[0])):
        reach_rs = [x for x in rs if x["reachable"] is True] if reach else rs
        within = np.mean([x["within"] for x in reach_rs]) if reach_rs else float("nan")
        over = [(x["m"] - x["budget"]) / x["budget"] for x in rs if not x["within"]]
        speed = np.mean([x["speed"] for x in rs if x["speed"] != ""])
        print(f"{label:<6} {r:<6} {len(reach_rs):>9} {within:>8.1%} {np.mean(over) if over else 0:>9.1%} {speed:>7.3f}")
    print(f"rows: {args.out}")


if __name__ == "__main__":
    main()
