"""The agent of before (branch unified-ram-film), for the comparison: scripts/train_agent_small.py --actions rewrites.

It is NOT env_agent.py with fewer actions. The training is the command of scripts/train_budget_multiplier.sbatch, unchanged:
its environment (env_unified.py), network (policy.py, film_a), reward, preferences, limits relative to the memory of the first
program, 75 actions per episode. Only the list of its programs is given: the one of the single agent (training_programs.py).
Its own reading of final_llm_dataset.txt would keep 5 benchmarks and refuse almost all the networks. Its methods for the memory limit (--old-method):
    lagrangian_pid          (default) A, one multiplier for all the limits: "the current method" of that branch
    lagrangian_conditioned  B;   ppo_lagrangian  C;   feasibility_first  D, no multiplier (RL/MEMORY_BUDGETS.md 8)
Three settings are given by variables of that branch: the memory of a GPU (FHE_RL_MEMORY_BACKEND=heongpu, there Lattigo by
default), the cost of the compiled program (FHE_RL_EXEC_COST=compiled) and the rule reduce-depth (FHE_RL_EXTRA_RULES), as in the
comparisons of that branch.

The models of this agent are on the HPC, in RL/ (jobs in RL/MEMORY_BUDGETS.md: 19902024, 19975856, 19975921...). Those of the
repository (trained_models/unified_joint_noise_*.zip) were trained with a limit on the noise: another agent, refused here.

The test is ours: the same programs and limits (MB) as the single agent, preference "time only", most probable action, and
    network, trained                    the last program, what this agent delivers
    network, trained, best that fits    the fastest program of the episode within the limit: its rollback
    ..., then rule                      the same program, planned by the simple rule: "rewrite, then plan"
Without a plan, a program needs the memory that env_unified estimates: all its data is loaded at the start and stays. Its time is
that of our plan with everything kept, relative to the same starting plan as the single agent."""
import json
import os
import shlex
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"lagrangian_pid": ("lagrangian_pid", "none"), "lagrangian_conditioned": ("lagrangian_conditioned", "none"),
           "ppo_lagrangian": ("ppo_lagrangian", "none"), "feasibility_first": ("ppo", "feasibility_first")}       # --algo, --method
STEPS, ENVS = 1_500_000, 8                              # of train_budget_multiplier.sbatch; --steps: 5,000,000 for all our agents
LAST, BEST = "network, trained", "network, trained, best that fits"


def settings(backend: str):
    """The variables of the old agent, for this process and the training."""
    os.environ.update(FHE_RL_MEMORY_BACKEND=backend, FHE_RL_EXEC_COST="compiled", FHE_RL_PLANNER="off")
    os.environ.setdefault("FHE_RL_EXTRA_RULES", "rules_depth.txt")


def command(a, dataset: Path, checkpoint: Path | None = None) -> list:
    algo, method = METHODS[a.old_method]
    return [sys.executable, "-u", str(Path(__file__).resolve()), "--framework", "unified", "train", "--dataset", str(dataset), "--constraint", "mem",
            "--unconstrained_share", "0.25", "--timesteps", str(a.steps), "--eval_freq", "300000", "--num_envs", str(a.envs),
            "--method", method, "--algo", algo, "--budget_encoding", "film", "--policy_variant", "film_a", "--embedder", "gnn",
            *(["--checkpoint", str(checkpoint)] if checkpoint else ["--fresh_start"]), "--seed", str(a.seed), *shlex.split(a.old_args)]


def train(a, tests: list) -> Path:
    """The model, in the folder of the job, with its checkpoints."""
    from training_programs import training_programs
    dataset = a.out.resolve() / "training_programs.txt"
    dataset.write_text("\n".join(training_programs(tests, a.network_share, a.sample)) + "\n", encoding="utf8")
    env = dict(os.environ)
    env.setdefault("SLURM_JOB_ID", "local")             # the name of the model
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "RL"), str(ROOT / "RL/pytrs"), env.get("PYTHONPATH", "")])
    checkpoint = None
    if a.resume:
        from fhe_rl.agent_log import last_checkpoint
        checkpoint, done = last_checkpoint(a.resume.resolve(), "rl_model")
        print(f"continues {checkpoint} after {done:,} actions", flush=True)
    line = command(a, dataset, checkpoint)
    print("the training of the old agent:\n  " + " ".join(line[1:]), flush=True)
    start = time.time()
    subprocess.run(line, cwd=a.out, env=env, check=True)
    model = a.out / f"model_{env['SLURM_JOB_ID']}_{METHODS[a.old_method][1]}_film_a_gnn.zip"
    if not model.exists():
        raise SystemExit(f"the training ended without {model}")
    print(f"trained in {time.time() - start:.0f} s: {model}", flush=True)
    return model


def rules_of(model) -> dict:
    """The rules this model was trained with: with those of FHE_RL_EXTRA_RULES, or without. Sets the variable."""
    from fhe_rl.utils import create_rules
    for extra in dict.fromkeys((os.environ["FHE_RL_EXTRA_RULES"], "")):
        os.environ["FHE_RL_EXTRA_RULES"] = extra
        rules = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt"), rules_subset="all")
        rules["END"] = None
        if len(rules) * 16 == model.action_space.n:
            return rules
    raise SystemExit(f"this model was trained with other rules: {model.action_space.n} actions, here {len(rules) * 16}")


def old_env(exprs: list, method: str, rules: dict):
    """The environment of before, for the test. The rules are searched as in env_agent.py: the same matches, faster."""
    import torch
    from fhe_rl.env_agent import FastSearch
    from fhe_rl.utils import load_embeddings_from_config
    env = FastSearch(rules, exprs, max_positions=16, embeddings_model=load_embeddings_from_config(embedder_type="gnn")[0],
                     constraint_method=method, constraint_metric="mem", verbose=False)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or 2)))      # the embedding of a long program is slow
    return env


def episode(model, env, expr: str, limit_mb: float) -> list:
    """[(program, MB, cost)]: the first program, then the one after each action. MB and cost are those of env_unified."""
    obs, _ = env.reset(options=dict(expression=expr, budget=limit_mb, preference_vector=[1.0, 0.0]))
    met, over = [(env.expression, env.curr_constraint, env.current_cost)], False
    while not over:
        obs, _, end, cut, _ = env.step(model.predict(obs, deterministic=True)[0].item())
        met.append((env.expression, env.curr_constraint, env.current_cost))
        over = end or cut
    return met


def best_that_fits(met: list, limit_mb: float) -> tuple:
    """The rollback: the cheapest program within the limit, the last one if there is none."""
    fit = [m for m in met if m[1] <= limit_mb * (1 + 1e-9)]
    return min(fit, key=lambda m: m[2]) if fit else met[-1]


def judged(ours, first: str, program: tuple, limit_mb: float) -> tuple:
    """(time / starting plan or None if it does not fit, the columns of details_of) of a program without a plan."""
    from fhe_rl.agent_plan import Plan
    from fhe_rl.env_unified import EstimateError
    import train_agent_small as T
    expr, mb, _ = program
    try:
        compiled = ours._compile(expr)
    except EstimateError as e:
        print(f"note: a program cannot be measured: {e}", flush=True)
        return None, {}
    kept, fits = Plan(compiled, compiled.first_order, {}, False), mb <= limit_mb * (1 + 1e-9)
    columns = T.details_of(ours, first, kept) | dict(peak_mb=round(mb, 3), over=0.0 if fits else round(mb / limit_mb - 1, 5))
    return kept.time_ms / ours.initial_ops if fits else None, columns


def test(a, weights: Path, named: list, name: str):
    import numpy as np
    from fhe_rl.agent_plan import Plan
    from fhe_rl.compiled_memory import MB
    from fhe_rl.eval_budget_grid import load_model
    import train_agent_small as T
    exprs, shares = [e for _, e in named], [float(x) for x in a.shares.split(",")]
    model = load_model(str(weights), None)
    if "budget_condition" not in model.observation_space.spaces:
        raise SystemExit(f"{weights} was not trained with the memory limit (its inputs: {', '.join(model.observation_space.spaces)})")
    env = old_env(exprs, METHODS[a.old_method][1], rules_of(model))
    if model.observation_space != env.observation_space:
        raise SystemExit(f"{weights} was trained with other inputs: {model.observation_space}")
    ours = T.make_env(0, "best_so_far", a.backend, 1, 0, exprs[:1])().unwrapped
    print(f"{weights.name}: {model.num_timesteps:,} actions of training, extra rules: {os.environ['FHE_RL_EXTRA_RULES'] or 'none'}", flush=True)
    results, efforts, details = ({m: {} for m in (LAST, BEST)} for _ in range(3))
    try:
        for p, (label, expr) in enumerate(named):
            first = ours._compile(expr)
            for share in shares:
                limit, began = ours.useful_budget(first, share), time.time()
                env.estimator._cache.clear()            # the effort of each case is its own
                met = episode(model, env, expr, limit)
                effort = len({m[0] for m in met}), time.time() - began      # each different program is compiled once
                ours.limit, ours.initial_ops = limit * MB, Plan.start(first, limit * MB).time_ms
                for m, program in ((LAST, met[-1]), (BEST, best_that_fits(met, limit))):
                    value, columns = judged(ours, expr, program, limit)
                    results[m][p, share], efforts[m][p, share], details[m][p, share] = [value], [effort], [columns]
                    results.setdefault(f"{m}, then rule", {})[p, share] = [columns.get("then_rule")]
                    efforts.setdefault(f"{m}, then rule", {})[p, share] = [effort]
                print(f"{label[:16]:16s} {share:4.0%} limit {limit:7.2f} MB, first program {met[0][1]:7.2f} MB, last {met[-1][1]:7.2f} MB, "
                      f"{len(met) - 1:2d} actions | " + " | ".join(f"{m.replace('network, trained', 'agent')}: {'too big' if (v := results[m][p, share][0]) is None else f'{v:.3f}'}"
                                                                  for m in results), flush=True)
            T.save(results, efforts, a, name, details)
    finally:
        env.close()
        ours.close()
    print(f"\nRESULT {name} | predicted time / starting plan, {len(named)} programs x {len(shares)} limits")
    for m, found in results.items():
        times = [t[0] for t in found.values() if t[0] is not None]
        print(f"{m:46s} fits in {len(times):3d} of {len(found)} cases, mean time on them {np.mean(times) if times else float('nan'):.3f}")
    print("Not comparable directly: each mean is on the cases that fit. scripts/compare_agents.py uses the same cases for all.", flush=True)


def run(a, named: list):
    settings(a.backend)
    a.reward = "old agent"                              # the column of the results: it has its own reward
    name = f"old_agent_{a.weights.stem if a.weights else f'{a.old_method}_seed{a.seed}'}"
    weights = a.weights.resolve() if a.weights else train(a, [e for _, e in named])
    test(a, weights, named, name)


class InItsOwnOrder:
    """The environment of before, each one with its own random order of the programs, as --program_order random of unified-ram-film
    (RL/MEMORY_BUDGETS.md 8.9). Without it, the 8 environments read the same programs at the same time, from the top of the file,
    and never reach the networks, at its end."""

    def __init__(self, environment, programs: int, seed: int):
        self.environment, self.programs, self.seed = environment, programs, seed

    def __call__(self, rules, exprs, **options):
        import numpy as np
        if len(exprs) == self.programs:                 # not the benchmarks of its evaluation
            exprs = [exprs[i] for i in np.random.default_rng([self.seed, options.get("env_idx", 0)]).permutation(len(exprs))]
        return self.environment(rules, exprs, **options)


def launch():
    """The training program of before (python -m fhe_rl), with the arguments of ``command``. Three changes, none in its files: its
    list of programs is read as it is, each environment has its own order, and a training can continue with its multiplier."""
    dataset = sys.argv[sys.argv.index("--dataset") + 1]
    import fhe_rl.__main__ as before
    import fhe_rl.train as training
    own = training.load_expressions

    def load(file, *more):
        if file != dataset:
            return own(file, *more)                     # benchmarks.txt, for its evaluation
        found = [x for x in Path(file).read_text(encoding="utf8").splitlines() if x]
        print(f"programs of the training: {len(found):,}", flush=True)
        environment = training.get_env_class()
        checkpoint = sys.argv[sys.argv.index("--checkpoint") + 1] if "--checkpoint" in sys.argv else ""
        training.get_env_class = lambda: InItsOwnOrder(environment, len(found), zlib.crc32(f"{sys.argv[sys.argv.index('--seed') + 1]} {Path(checkpoint).name}".encode()))
        return found
    training.load_expressions = load
    # train.py saves and restores the multiplier with these two methods, which its class for lagrangian_pid does not have.
    from fhe_rl.agent_log import MULTIPLIER
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper as Multiplier
    Multiplier.save_state = lambda self, path: Path(path).write_text(json.dumps({k: getattr(self, k) for k in MULTIPLIER}))
    Multiplier.load_state = lambda self, path: [setattr(self, k, v) for k, v in json.loads(Path(path).read_text()).items()]
    before.main()


if __name__ == "__main__":
    launch()
