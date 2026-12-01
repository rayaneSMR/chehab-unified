"""Rewritten states of RL expressions, by random walks over the environment's rewrite rules.

The peak-RSS estimator is called on the states the agent visits during an episode: vectorized
expressions with rotations, not only the unoptimized expressions of the datasets. This script
produces such states, several per source expression, so that the estimator can be checked on
them and on how it ranks rewrites of the same expression.

From each source expression, one walk applies --steps rewrites. At each step it picks a rule
family uniformly among the families with at least one match (normal rewrites, vectorize,
vectorize with rotation, de-rotate), then a rule of that family, then one of its first
--max_positions matches, as the environment's action space allows. Picking a family first keeps
the walk from being dominated by identity rewrites (a -> a*1, a -> a+0), which match almost
everywhere. The walk keeps
the states after the steps listed in --keep (0 is the source).

Output: one "expression:name" line per kept state, the name being <source>_s<step>.

    python3 scripts/random_walk_states.py RL/fhe_rl/datasets/benchmarks.txt --sources 20 --out states.txt
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts")]
from measure_expression_memory import read_dataset  # noqa: E402

FAMILY = {"vectorize-flexible": "vectorize", "vectorize-rotation-flexible": "vectorize-rotation"}


def walk(expr: str, rules: dict, steps: int, keep: set[int], max_positions: int, rng: random.Random):
    """[(step, expression)] of the kept states; stops early when no rule matches."""
    from fhe_rl.env_unified import expr_to_str
    from pytrs import parse_sexpr

    kept = [(0, expr)] if 0 in keep else []
    current = expr
    for step in range(1, steps + 1):
        tree = parse_sexpr(current)
        families = defaultdict(list)
        for name, rule in rules.items():
            if name == "END":
                continue
            try:
                matches = rule.find_matching_subexpressions(tree)[:max_positions]
            except Exception:
                continue
            if matches:
                families[FAMILY.get(rule.rule_type, rule.rule_type)].append((rule, matches))
        if not families:
            break
        rule, matches = rng.choice(families[rng.choice(sorted(families))])
        path, _ = rng.choice(matches)
        current = expr_to_str(rule.apply_rule(tree, path=path))
        if step in keep:
            kept.append((step, current))
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", type=int, help="random sample of this many source expressions (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--keep", default="0,10,20,40", help="steps whose state is kept")
    parser.add_argument("--max_positions", type=int, default=16, help="as in training (train_mo.py)")
    args = parser.parse_args()

    from fhe_rl.utils import create_rules
    rules = create_rules(str(ROOT / "RL" / "rules.txt"), str(ROOT / "RL" / "rotations_rules.txt"))
    keep = {int(s) for s in args.keep.split(",")}
    rng = random.Random(args.seed)
    rows = read_dataset(Path(args.dataset), args.sources, args.seed)
    with open(args.out, "w") as out:
        for i, name, expr in rows:
            states = walk(expr, rules, args.steps, keep, args.max_positions, rng)
            for step, state in states:
                out.write(f"{state}:{name}_s{step}\n")
            print(f"{name}: {len(states)} states, rotations in the last {states[-1][1].count('<<')}", flush=True)


if __name__ == "__main__":
    main()
