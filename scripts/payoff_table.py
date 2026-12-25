"""Payoff table of the speed/memory problem of each program, for the memory budgets of the ε-constraint
method (Mavrotas 2009, "Effective implementation of the ε-constraint method in Multi-Objective
Mathematical Programming problems").

For a program p, the two objectives are the execution cost C_exec (the environment's speed objective:
pytrs.cost.exec_cost_mo, or the compiled program's cost with $FHE_RL_EXEC_COST=compiled) and the peak memory M (the environment's memory estimator). The
payoff table optimizes each objective in turn, the other breaking ties (lexicographic optimization,
so that both points are Pareto-optimal):

    fastest  minimizes (C_exec, M): its memory is the nadir M_fast(p)
    smallest minimizes (M, C_exec): its memory is the ideal M_min(p)

A memory budget B is infeasible below M_min and never binds from M_fast up, the fastest program
fitting it; only budgets in [M_min, M_fast) trade speed for memory. A budget is then given by its
tightness α in [0, 1]:  B = M_min + α (M_fast − M_min).

The exact optima are out of reach, so each is estimated by a beam search over the environment's
actions (each rule at each of its first --max_positions matches) for at most --steps rewrites, the
episode length (fheEnvUnified.max_steps), stopping when the best state has not improved for
--patience steps. The estimates bound the exact values from above: M_min is at most the memory
found, and the fastest program is at least as fast as the one found.

Output (CSV): name, then for the source program, the fastest and the smallest found, C_exec and M
in MB, and the number of rewrites that reached them.

    python3 scripts/payoff_table.py RL/fhe_rl/datasets/final_llm_dataset.txt --sources 200 \
        --out payoff_train.csv --workers 8
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts")]
from measure_expression_memory import read_dataset  # noqa: E402

FIELDS = ["name", "c_exec_0", "mem_0", "c_exec_fast", "mem_fast", "steps_fast",
          "c_exec_small", "mem_small", "steps_small", "seconds", "error"]

_worker = {}


def _init(backend: str, max_positions: int):
    from fhe_rl.compiled_memory import make_memory_estimator
    from fhe_rl.utils import create_rules
    rules = create_rules(str(ROOT / "RL" / "rules.txt"), str(ROOT / "RL" / "rotations_rules.txt"))
    rules.pop("END", None)
    estimator = make_memory_estimator(backend)
    # C_exec as the environment computes it ($FHE_RL_EXEC_COST, env_unified.fheEnvUnified.get_cost).
    estimator.with_exec = os.environ.get("FHE_RL_EXEC_COST", "tree") == "compiled"
    _worker.update(rules=rules, estimator=estimator,
                   matcher=SimpleNamespace(max_positions=max_positions,
                                           _NON_REGULAR_RULE_TYPES=_non_regular()))


def _non_regular():
    from fhe_rl.env_unified import fheEnvUnified
    return fheEnvUnified._NON_REGULAR_RULE_TYPES


def neighbours(expr: str) -> list[str]:
    """The states one action away, as the environment applies actions."""
    from fhe_rl.env_unified import _APPLY_RULE_TIMEOUT_S, _apply_rule_with_timeout, fheEnvUnified
    from pytrs import expr_to_str, parse_sexpr
    tree = parse_sexpr(expr)
    out = []
    for rule in _worker["rules"].values():
        try:
            matches = fheEnvUnified._find_matches(_worker["matcher"], rule, tree)
        except Exception:
            continue
        for path, _ in matches[:_worker["matcher"].max_positions]:
            try:
                out.append(expr_to_str(_apply_rule_with_timeout(rule, tree, path, _APPLY_RULE_TIMEOUT_S)))
            except Exception:
                pass
    return out


class Objectives:
    """C_exec and M of states, cached; a state that does not compile or parse is None."""

    def __init__(self):
        self.c, self.m = {}, {}

    def c_exec(self, expr):
        if expr not in self.c:
            from pytrs import parse_sexpr
            from pytrs.cost import exec_cost_mo
            try:
                if _worker["estimator"].with_exec:
                    self.c[expr] = float(_worker["estimator"].details(expr)["exec"])
                else:
                    self.c[expr] = float(exec_cost_mo(parse_sexpr(expr)))
            except Exception:
                self.c[expr] = None
        return self.c[expr]

    def mem(self, expr):
        if expr not in self.m:
            try:
                self.m[expr] = float(_worker["estimator"].estimate(expr))
            except Exception:
                self.m[expr] = None
        return self.m[expr]


def beam_search(source: str, key, width: int, steps: int, patience: int):
    """Best state by key (lower is better, None excluded) over at most `steps` rewrites, and its depth."""
    best, best_key, best_depth = source, key(source), 0
    beam, seen, stale = [source], {source}, 0
    for depth in range(1, steps + 1):
        scored = []
        for state in beam:
            for nxt in neighbours(state):
                if nxt in seen:
                    continue
                seen.add(nxt)
                k = key(nxt)
                if k is not None:
                    scored.append((k, nxt))
        if not scored:
            break
        scored.sort(key=lambda t: t[0])
        beam = [s for _, s in scored[:width]]
        if scored[0][0] < best_key:
            best_key, best, best_depth, stale = scored[0][0], scored[0][1], depth, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best, best_depth


def payoff(row, width: int, steps: int, patience: int) -> dict:
    _, name, expr = row
    start = time.time()
    obj = Objectives()
    out = {"name": name, "c_exec_0": obj.c_exec(expr), "mem_0": obj.mem(expr)}
    if out["c_exec_0"] is None or out["mem_0"] is None:
        return {**out, "error": "source does not compile", "seconds": round(time.time() - start, 1)}

    # Fastest: lexicographic (C_exec, M). The search ranks on C_exec only, and M is computed only for
    # states that tie with the best C_exec, since compiling every candidate would dominate the time.
    def speed_key(e):
        c = obj.c_exec(e)
        return None if c is None else (c,)
    fast, d_fast = beam_search(expr, speed_key, width, steps, patience)
    ties = [e for e, c in obj.c.items() if c is not None and c == obj.c_exec(fast) and obj.mem(e) is not None]
    fast = min(ties, key=obj.mem) if ties else fast

    def mem_key(e):
        m, c = obj.mem(e), obj.c_exec(e)
        return None if m is None or c is None else (m, c)
    small, d_small = beam_search(expr, mem_key, width, steps, patience)

    out.update(c_exec_fast=obj.c_exec(fast), mem_fast=obj.mem(fast), steps_fast=d_fast,
               c_exec_small=obj.c_exec(small), mem_small=obj.mem(small), steps_small=d_small,
               seconds=round(time.time() - start, 1))
    return out


def _run(args_row):
    row, width, steps, patience = args_row
    try:
        return payoff(row, width, steps, patience)
    except Exception as e:  # one program must not stop the table
        return {"name": row[1], "error": f"{type(e).__name__}: {e}"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--sources", type=int, help="random sample of this many programs (default: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="lattigo", choices=["lattigo", "heongpu"])
    p.add_argument("--width", type=int, default=8, help="beam width")
    p.add_argument("--steps", type=int, default=75, help="rewrites at most: the episode length")
    p.add_argument("--patience", type=int, default=5, help="stop after this many steps without improvement")
    p.add_argument("--max_positions", type=int, default=16, help="matches per rule, as in the environment")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = p.parse_args()

    rows = read_dataset(Path(args.dataset), args.sources, args.seed)
    jobs = [(r, args.width, args.steps, args.patience) for r in rows]
    with open(args.out, "w", newline="") as f, \
            mp.Pool(args.workers, _init, (args.backend, args.max_positions)) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, res in enumerate(pool.imap_unordered(_run, jobs), 1):
            w.writerow(res)
            f.flush()
            if res.get("error"):
                print(f"[{i}/{len(jobs)}] {res['name']}: {res['error']}", flush=True)
            else:
                print(f"[{i}/{len(jobs)}] {res['name']}: M0 {res['mem_0']:.1f}  M_min {res['mem_small']:.1f}"
                      f"  M_fast {res['mem_fast']:.1f} MB  ({res['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
