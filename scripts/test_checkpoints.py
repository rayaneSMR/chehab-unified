"""Test the saved models of trainings that are still running, without touching them. No training.

    python scripts/test_checkpoints.py logs/small_agent.JOB1 logs/small_agent.JOB2 ... --out DIR [--step auto|last|400000]

Each folder says by itself which agent it is (the names of its checkpoints). To compare them after the same training, --step auto takes
the last checkpoint that every one of them has reached; last: the last one of each; a number: the last one before it.
The same programs, limits and episodes as the final test (train_agent_small.py). The methods without learning are not run again: the
trainings of the single agent tested them before they started. The metrics are explained under the table.

With --gpu, the final program of every method for every case is also written with its memory plan as a HEonGPU program, in DIR/gpu:
then PROGRAMS=DIR/gpu sbatch scripts/run_gpu_plans.sbatch measures them. Of the drawn episodes of an agent, the first one is kept.

For the agent of before: its last program (A), and B, the best of all the programs it met, each planned by the simple rule."""
import argparse
import csv
import json
import multiprocessing
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import old_agent  # noqa: E402
import train_agent_small as T  # noqa: E402

NAME = re.compile(r"(?:(lagrangian|best_so_far)_seed(\d+)(_two_phase)?|rl_model)_(\d+)_steps")
SIMPLE, RULE, UNTRAINED = "all the simple methods", "simple rule, no rewriting", "network, not trained"
PLANNED = "every program met, then rule"
_own = {}


def agent_of(folder: Path) -> dict | None:
    """{label, old, reward, seed, phases, files: {steps: checkpoint}}, or None if nothing is saved yet."""
    files, found = {}, None
    for f in sorted(folder.rglob("*_steps.zip")):
        m = NAME.fullmatch(f.stem)
        if m and zipfile.is_zipfile(f):                     # not the one being written now
            files[int(m[4])], found = f, m
    if not files:
        return None
    if found[1]:
        phases = "two_phase" if found[3] else "interleaved"
        label = f"new, {'two-phase' if found[3] else 'interleaved'}, {'reward A' if found[1] == 'lagrangian' else 'each improvement'}"
        return dict(label=label, old=False, reward=found[1], seed=int(found[2]), phases=phases, files=files, folder=folder)
    right = f"_{old_agent.METHOD}_" in next(iter(files.values())).parent.name
    return dict(label="old agent" if right else "old agent, low limits", old=True, reward="old agent", seed=0, files=files, folder=folder)


def choose(agents: list, step: str) -> list:
    """The checkpoint of each agent. Those that have none early enough are left out."""
    limit = min(max(x["files"]) for x in agents) if step == "auto" else float("inf") if step == "last" else int(step)
    for x in agents:
        x["steps"] = max((n for n in x["files"] if n <= limit), default=None)
        if x["steps"] is None:
            print(f"left out: {x['label']}, first checkpoint at {min(x['files']):,} actions, asked at most {limit:,}")
    return [x for x in agents if x["steps"] is not None]


def weights_of(checkpoint: Path, out: Path) -> Path:
    """The network alone, as the test of train_agent_small.py reads it."""
    with zipfile.ZipFile(checkpoint) as z, z.open("policy.pth") as f:
        out.write_bytes(f.read())
    return out


def saved(expr: str, plan) -> dict:
    """A program and its plan, as scripts/gpu_plans.py reads them."""
    return dict(expression=expr, order=list(plan.order), out=[list(i[:4]) for i, out in zip(plan.intervals, plan.out) if out])


class KeepsTheResult:
    """The log of the episodes, which also keeps what each one delivers, in their order."""

    def __init__(self, log):
        self.log, self.delivered, self.flush, self.close = log, [], log.flush, log.close

    def step(self, env, info, reward, finished, *more):
        self.log.step(env, info, reward, finished, *more)
        if finished:
            self.delivered.append(info["best"] and {k: info["best"][k] for k in ("expression", "order", "out")})


def test_new(x: dict, a, exprs: list, shares: list, out: Path):
    from fhe_rl.agent_log import EpisodeLog
    weights = str(weights_of(x["files"][x["steps"]], out / "network.pt"))
    results, efforts, details = {}, {}, {}
    pool = multiprocessing.get_context("spawn").Pool(a.processes, T.start_process, (x["reward"], a.backend, 150, x["seed"], exprs, 50, x["phases"], "delivered", ()))
    with pool:
        for method, n in (("network, trained", a.episodes), ("network, trained, best choice", 1)):
            details[method] = {}
            log = KeepsTheResult(EpisodeLog(out, f"eval_{T.METHODS[method]}", exprs))
            results[method], efforts[method] = T.evaluate(pool, method, len(exprs), shares, n, log, weights, details[method])
            if method == "network, trained":            # T.evaluate: the last programs first, then the limits, then the episodes
                cases = [(p, s) for p in reversed(range(len(exprs))) for s in shares]
                x["finals"] = {x["label"]: dict(zip(cases, log.delivered[::n]))}
            results[T.THEN_RULE[method]] = {c: [d.get("then_rule") for d in details[method].get(c, [])] for c in results[method]}
            efforts[T.THEN_RULE[method]] = efforts[method]
    return results, efforts, details


def start_old(weights: str, backend: str, exprs: list):
    from fhe_rl.eval_budget_grid import load_model
    os.environ["SLURM_CPUS_PER_TASK"] = "1"                 # one thread each
    T.use_unified()
    old_agent.settings(backend)
    model = load_model(weights, None)
    env = old_agent.old_env(exprs, old_agent.METHOD, old_agent.rules_of(model))
    if model.observation_space != env.observation_space:
        raise SystemExit(f"{weights} was trained with other inputs: {model.observation_space}")
    _own.update(model=model, env=env, exprs=exprs, ours=T.make_env(0, "best_so_far", backend, 1, 0, exprs[:1])().unwrapped)


def old_case(task) -> tuple:
    from fhe_rl.agent_baselines import keep_rule
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    from fhe_rl.env_unified import EstimateError
    p, share = task
    ours, env, expr = _own["ours"], _own["env"], _own["exprs"][p]
    first, began = ours._compile(expr), time.time()
    limit = ours.useful_budget(first, share)
    env.estimator._cache.clear()
    met = old_agent.episode(_own["model"], env, expr, limit)
    ours.limit, ours.initial_ops = limit * MB, Plan.start(first, limit * MB).time_ms
    value, columns = old_agent.judged(ours, expr, met[-1], limit)
    seconds, plans = time.time() - began, []
    different = list(dict.fromkeys(m[0] for m in met))
    for program in different:
        try:
            plan = keep_rule(Plan.start(ours._compile(program), ours.limit), ours.limit)
        except EstimateError:
            continue
        if plan.fits(ours.limit):
            plans.append((plan, program))
    best, planned = min(plans, key=lambda x: x[0].time_ms)  # the first program always fits with a plan
    alone = None
    if value is not None:                                   # within the limit: it runs with all its data on the GPU
        alone = saved(met[-1][0], Plan(compiled := ours._compile(met[-1][0]), compiled.first_order, {}, False))
    return p, share, value, columns, best.time_ms / ours.initial_ops, T.details_of(ours, expr, best), len(different), seconds, (alone, saved(planned, best))


def test_old(x: dict, a, exprs: list, shares: list, out: Path):
    results, efforts, details = ({m: {} for m in (old_agent.LAST, PLANNED)} for _ in range(3))
    began, tasks = time.time(), [(p, s) for p in reversed(range(len(exprs))) for s in shares]          # the longest programs first
    x["finals"] = {f"{x['label']}, alone (A)": {}, f"{x['label']}, planned (B)": {}}
    with multiprocessing.get_context("spawn").Pool(a.processes, start_old, (str(x["files"][x["steps"]].resolve()), a.backend, exprs)) as pool:
        for p, s, value, columns, best, more, compiled, seconds, finals in pool.imap_unordered(old_case, tasks):
            for found, final in zip(x["finals"].values(), finals):
                found[p, s] = final
            for m, v, d in ((old_agent.LAST, value, columns), (PLANNED, best, more)):
                results[m][p, s], efforts[m][p, s], details[m][p, s] = [v], [(compiled, seconds)], [d]
    print(f"evaluated: {x['label']}, {len(tasks)} episodes in {time.time() - began:.0f} s", flush=True)
    return results, efforts, details


def simple_case(task) -> tuple:
    """The starting plan, the simple rule alone, and all the simple methods (one search), of a case."""
    from fhe_rl.agent_baselines import keep_rule, together
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    p, share = task
    env, expr = T._own["env"], T._own["exprs"][p]
    env.forget()
    program = env._compile(expr)
    limit = env.useful_budget(program, share)
    start = Plan.start(program, limit * MB)
    rng = np.random.default_rng([T._own["seed"], list(T.METHODS).index(SIMPLE), p, round(100 * share), 0])
    best = together(env, expr, limit, T._own["rewrites"], rng)
    return p, share, limit, {"starting plan": saved(expr, start), RULE: saved(expr, keep_rule(start, limit * MB)), SIMPLE: saved(best[0], best[1])}


def for_the_gpu(finals: dict, a, names: list, exprs: list, shares: list):
    """DIR/gpu: every final program with its plan."""
    import gpu_plans
    began, tasks, limits, cases = time.time(), [(p, s) for p in reversed(range(len(exprs))) for s in shares], {}, []
    with multiprocessing.get_context("spawn").Pool(a.processes, T.start_process, ("best_so_far", a.backend, 150, 0, exprs, 50, "interleaved", "delivered", ())) as pool:
        for p, s, limits[p, s], found in pool.imap_unordered(simple_case, tasks):
            for method, final in found.items():
                finals.setdefault(method, {})[p, s] = final
    for method, found in finals.items():
        for (p, s), final in sorted(found.items()):
            cases.append(dict(group=f"{names[p]} {s:.0%}", name=names[p], limit_mb=limits[p, s], expression=final and final["expression"],
                              plans={method: final and dict(order=final["order"], out=final["out"])}))
    folder = a.out / "gpu"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.json").write_text(json.dumps(cases))
    print(f"\nfinal programs of {len(finals)} methods found in {time.time() - began:.0f} s", flush=True)
    gpu_plans.make(cases, folder, quiet=True)


# ---------------------------------------------------------------------------------------------- the metrics

def read(folder: Path) -> dict:
    """{method: {(program, share): [(time ratio or None if it does not fit, programs compiled, violation), one per episode]}}."""
    files, found = [f for f in folder.glob("*.csv") if not f.name.endswith("_episodes.csv")], {}
    if len(files) == 1:
        with open(files[0], newline="") as f:
            for r in csv.DictReader(f):
                time_ = float(r["time_over_start"]) if r["time_over_start"] else None
                found.setdefault(r["method"], {}).setdefault((int(r["program"]), float(r["budget_share"])), []).append((time_, float(r["compilations"]), float(r.get("over") or 0)))
    return found


def times_of(episodes: dict) -> dict:
    """{case: mean time ratio}. A program that does not fit counts as 1: the starting plan is delivered, no gain."""
    return {c: float(np.mean([1.0 if t is None else t for t, *_ in e])) for c, e in episodes.items()}


def gmean(x) -> float:
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def ratio(x: dict, y: dict, draws: int = 4000) -> tuple:
    """Geometric mean of x / y, with its 95% interval over the programs (one seed: another training is not covered)."""
    logs = {}
    for c in x:
        logs.setdefault(c[0], []).append(np.log(x[c] / y[c]))
    values, sizes = np.array([np.sum(v) for v in logs.values()]), np.array([len(v) for v in logs.values()])
    pick = np.random.default_rng(0).integers(0, len(values), (draws, len(values)))
    return (float(np.exp(values.sum() / sizes.sum())), *np.exp(np.percentile(values[pick].sum(1) / sizes[pick].sum(1), [2.5, 97.5])))


def table(rows: list, names: list, every: list):
    """rows: [(label, actions of training or None, its episodes, the same programs planned by the rule or None)].
    every: the episodes of all the methods known, for the best known time of each case."""
    networks = {i for i, n in enumerate(names) if n.startswith(("fc_", "mlp_", "dense_"))}
    empty, rows = [r[0] for r in rows if not r[2]], [r for r in rows if r[2]]
    times = {r[0]: times_of(r[2]) for r in rows}
    cases = sorted(set.intersection(*(set(t) for t in times.values())))
    best = {c: min([1.0] + [t for e in every for t, *_ in e.get(c, []) if t is not None]) for c in cases}
    parts = cases, [c for c in cases if c[0] in networks], [c for c in cases if c[0] not in networks]
    show = lambda x: "-" if x is None else f"{x - 1:+.1%}"
    print("\nPredicted, not measured. One training seed per agent, provisional.")
    print("\nTABLE 1. Solution quality")
    print(f"{'':36s} {'steps':>9s} | {'NET, all':>9s} {'networks':>9s} {'others':>9s} | {'BKS gap':>8s} {'rewriting':>9s} {'planning':>9s} | {'evaluations':>11s}")
    print(f"{'instances (program x budget)':36s} {'':9s} | " + " ".join(f"{len(x):9d}" for x in parts) + " |")
    for label, steps, episodes, planned in rows:
        t = times[label]
        plan = gmean([t[c] / q[c] for c in cases]) if planned and (q := times_of(planned)) else None
        gap = gmean([t[c] / best[c] for c in cases])
        print(f"{label:36s} {f'{steps:,}' if steps else '-':>9s} | " + " ".join(f"{gmean([t[c] for c in part]):9.3f}" for part in parts)
              + f" | {show(gap):>8s} {show(None if plan is None else gap / plan):>9s} {show(plan):>9s} | {np.mean([e[1] for c in cases for e in episodes[c]]):11.1f}")
    for label in empty:
        print(f"{label:36s} no result")
    print("\nTABLE 2. Constraint satisfaction")
    print(f"{'':36s} {'feasibility':>11s} {'violation':>9s} | {'mean':>8s} {'median':>8s} {'maximum':>8s} | {'expected':>8s}")
    print(f"{'':36s} {'rate':>11s} {'rate':>9s} | {'size of the violations':^26s} | {'violation':>8s}")
    for label, _, episodes, _ in rows:
        every_one = [e for c in cases for e in episodes[c]]
        over, bad = np.array([e[2] for e in every_one if e[0] is None]), np.mean([e[0] is None for e in every_one])
        sizes = [f"{x:8.1%}" for x in (over.mean(), np.median(over), over.max())] if over.size else [f"{'-':>8s}"] * 3
        print(f"{label:36s} {1 - bad:11.1%} {bad:9.1%} | {' '.join(sizes)} | {over.sum() / len(every_one):8.1%}")
    print("""
NET                 normalized execution time: delivered / starting plan, geometric mean. Lower is better, 1: no gain. An infeasible
                    solution counts as 1 (the starting plan is delivered)
BKS gap             relative gap to the best-known solution: the best time of any method whose results are read here. Not the optimum
rewriting, planning decomposition of this gap. Rewriting regret: its program with the simple rule's plan, against the best known.
                    Planning regret: its own plan against the simple rule's plan of the same program
evaluations         programs compiled in one episode: the search cost
feasibility rate    share of the solutions whose peak memory is within the budget; violation rate: the others
size                (peak memory - budget) / budget, over the infeasible solutions only
expected violation  the same, over all the solutions, 0 for the feasible ones""")
    references = [r[0] for r in rows if not r[0].startswith("new")]
    print("\nTABLE 3. Paired comparison on the same instances. Ratio of the NET, below 1: the new agent is faster. [95% bootstrap interval over the programs, not over the seeds]")
    print(f"{'':36s}   {'':36s} {'ratio':>5s} {'':16s} {'win':>4s} {'tie (2%)':>10s} {'loss':>5s}")
    for label in (r[0] for r in rows if r[0].startswith("new")):
        for other in references:
            r, low, high = ratio({c: times[label][c] for c in cases}, times[other])
            each = np.array([times[label][c] / times[other][c] for c in cases])
            won, lost = np.mean(each < 1 / 1.02), np.mean(each > 1.02)
            print(f"{label:36s} / {other:36s} {r:.3f} [{low:.3f}, {high:.3f}] {won:4.0%} {1 - won - lost:10.0%} {lost:5.0%}  {'faster' if high < 1 else 'slower' if low > 1 else 'not significant'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--step", default="auto", help="auto, last or a number of actions")
    p.add_argument("--processes", type=int, default=8)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--shares", default="0.1,0.3,0.4,0.6,0.9")
    p.add_argument("--programs", default="all", choices=("small", "networks", "all", "unseen_a"))
    p.add_argument("--only", help="positions of the programs, for a quick check: 0,8")
    p.add_argument("--backend", default="heongpu")
    p.add_argument("--gpu", action="store_true", help="also write the final programs for a real GPU")
    a = p.parse_args()
    T.use_unified()
    named = T.programs(a.programs)
    named = [named[int(i)] for i in a.only.split(",")] if a.only else named
    names, exprs, shares, agents = [n for n, _ in named], [e for _, e in named], [float(s) for s in a.shares.split(",")], []
    for where in a.folders:
        x = agent_of(where)
        if x is None:
            print(f"left out: {where}, nothing saved yet")
            continue
        print(f"{where.name}: {x['label']}, {len(x['files'])} checkpoints, the last at {max(x['files']):,} actions")
        agents.append(x)
    if not agents:
        raise SystemExit("no saved model")
    rows, every, folder, finals = [], [], None, {}
    for x in choose(agents, a.step):
        out = a.out / re.sub(r"\W+", "_", f"{x['folder'].name}_{x['steps']}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "programs.txt").write_text("\n".join(names) + "\n")
        try:
            results, efforts, details = (test_old if x["old"] else test_new)(x, a, exprs, shares, out)
        except Exception as e:                              # the others still count
            print(f"FAILED: {x['label']}: {type(e).__name__}: {e}", flush=True)
            continue
        T.save(results, efforts, argparse.Namespace(out=out, reward=x["reward"], seed=x["seed"]), "results", details)
        finals.update(x["finals"])
        found = read(out)
        every += found.values()
        if x["old"]:
            rows += [(f"{x['label']}, alone (A)", x["steps"], found[old_agent.LAST], None), (f"{x['label']}, planned (B)", x["steps"], found[PLANNED], None)]
        else:
            rows += [(x["label"], x["steps"], found["network, trained"], found["network, trained, then rule"])]
            folder = x["folder"]
    if folder:                                              # tested by the training itself, before it started
        listed = (folder / "programs.txt").read_text().split()
        where = {i: names.index(n) for i, n in enumerate(listed) if n in names}
        before = {m: {(where[i], s): e for (i, s), e in cases.items() if i in where and s in shares} for m, cases in read(folder).items()}
        every += before.values()
        rows += [(label, None, before.get(method, {}), None) for label, method in
                 (("simple methods, no learning (C)", SIMPLE), ("simple rule, no rewriting (D)", RULE), ("network not trained", UNTRAINED))]
    if rows:
        table(rows, names, every)
    if rows and a.gpu:
        for_the_gpu(finals, a, names, exprs, shares)


if __name__ == "__main__":
    main()
