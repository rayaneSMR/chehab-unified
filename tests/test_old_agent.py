"""--actions rewrites: the agent of before, not a version of the single agent with fewer actions (scripts/old_agent.py)."""
import argparse
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
import old_agent  # noqa: E402
import train_agent_small  # noqa: E402


def options(**more):
    return argparse.Namespace(**dict(steps=5_000_000, envs=8, seed=42, old_args="") | more)


def test_the_training_is_the_command_of_before():
    """Every argument of scripts/train_unified_ram_film.sbatch, with its value."""
    text = (ROOT / "scripts/train_unified_ram_film.sbatch").read_text(encoding="utf8")
    values = dict(re.findall(r'^([A-Z_]+)="?([^"\n]*)"?$', text, re.M))
    line = re.search(r"-m fhe_rl(.*?)\"\$@\"", text, re.S)[1].replace("\\\n", " ")
    before = shlex.split(re.sub(r"\$(\w+)", lambda m: values[m[1]], line))
    now = old_agent.command(options(), Path("ours.txt"))[3:]
    pairs = lambda x: {k: v for k, v in zip(x, x[1:]) if k.startswith("--")}
    assert before[:3] == now[:3] == ["--framework", "unified", "train"]
    before, now = pairs(before), pairs(now)
    # the list of programs; the limits in MB, ignored for the memory; how often it tests itself; what the script leaves to chance
    assert {k for k in before if before[k] != now.get(k)} == {"--dataset", "--budgets", "--eval_freq"}
    assert set(now) - set(before) == {"--fresh_start", "--seed"}


def test_only_two_agents(monkeypatch, tmp_path):
    monkeypatch.setattr(old_agent, "run", lambda a, named: pytest.fail("not refused"))
    for wrong in (["--actions", "other"], ["--actions", "rewrites", "--old-method", "feasibility_first"]):
        monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), *wrong])
        with pytest.raises(SystemExit):
            train_agent_small.main()


def test_it_refuses_the_settings_of_the_single_agent(monkeypatch, tmp_path):
    monkeypatch.setattr(old_agent, "run", lambda a, named: pytest.fail("not refused"))         # never a real training from here
    for more in (["--reward", "best_so_far"], ["--phases", "two_phase"], ["--return-scale", "1"], ["--options", "attempts"], ["--lr", "3e-4"]):
        monkeypatch.setattr(sys, "argv", ["x", "--actions", "rewrites", "--out", str(tmp_path / "x"), *more])
        with pytest.raises(SystemExit, match="agent of before"):
            train_agent_small.main()


def test_the_flag_chooses_the_agent(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(old_agent, "run", lambda a, named: called.append((a.steps, a.envs, [n for n, _ in named])))
    monkeypatch.setattr(sys, "argv", ["x", "--actions", "rewrites", "--only", "0,1", "--out", str(tmp_path)])
    train_agent_small.main()
    assert called == [(5_000_000, 8, ["rotations", "dot_product_3"])]


def test_rollback():
    met = [("a", 50.0, 9.0), ("b", 30.0, 5.0), ("c", 30.0, 4.0), ("d", 60.0, 1.0)]
    assert old_agent.best_that_fits(met, 40.0)[0] == "c"
    assert old_agent.best_that_fits(met, 70.0)[0] == "d"
    assert old_agent.best_that_fits(met, 10.0)[0] == "d"        # nothing fits: the last one


def test_the_faster_search_finds_the_same_matches():
    """In the test of the agent of before: every rule, on programs of each kind."""
    train_agent_small.use_unified()
    from pytrs import parse_sexpr
    from fhe_rl.env_agent import FastSearch
    from fhe_rl.env_unified import fheEnvUnified
    from fhe_rl.utils import create_rules
    rules = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt"), rules_subset="all")
    before, fast = object.__new__(fheEnvUnified), object.__new__(FastSearch)
    before.max_positions = fast.max_positions = 16
    found, programs = 0, dict(train_agent_small.programs("all"))
    for name in ("rotations", "dot_product_5", "lin_reg_4", "max_4", "fc_2layer_4", "mlp_8_8_x2"):
        tree = parse_sexpr(programs[name])
        for rule in rules.values():
            if rule is not None:
                old, new = ([list(path) for path, _ in env._find_matches(rule, tree)[:16]] for env in (before, fast))
                assert old == new, (name, rule)
                found += len(old)
    assert found > 100


def test_the_rules_follow_the_model(monkeypatch):
    """The first models have the 92 actions of before reduce-depth, END included; a new training has one more."""
    train_agent_small.use_unified()
    for actions, extra in ((93 * 16, "rules_depth.txt"), (92 * 16, "")):
        monkeypatch.setenv("FHE_RL_EXTRA_RULES", "rules_depth.txt")
        model = argparse.Namespace(action_space=argparse.Namespace(n=actions))
        assert len(old_agent.rules_of(model)) * 16 == actions and old_agent.os.environ["FHE_RL_EXTRA_RULES"] == extra
    monkeypatch.setenv("FHE_RL_EXTRA_RULES", "rules_depth.txt")
    with pytest.raises(SystemExit, match="other rules"):
        old_agent.rules_of(argparse.Namespace(action_space=argparse.Namespace(n=16)))


def test_an_agent_trained_with_the_noise_limit_is_refused(tmp_path):
    train_agent_small.use_unified()
    old_agent.settings("heongpu")
    model = ROOT / "RL/fhe_rl/trained_models/unified_joint_noise_19038296_best_4.6M.zip"
    a = argparse.Namespace(shares="0.4", backend="heongpu", out=tmp_path)
    with pytest.raises(SystemExit, match="not trained with the memory limit"):
        old_agent.test(a, model, [("x", "(Vec (+ a b))")], "x")


def test_a_stopped_training_continues(tmp_path):
    from fhe_rl.agent_log import last_checkpoint
    folder = tmp_path / "checkpoints" / "model_1_none_film_a_gnn"
    folder.mkdir(parents=True)
    for file in ("rl_model_40000_steps.zip", "rl_model_120000_steps.zip", "rl_model_120000_steps_pid.json", "rl_model_emergency.zip"):
        (folder / file).touch()
    file, done = last_checkpoint(tmp_path, "rl_model")
    assert (file.name, done) == ("rl_model_120000_steps.zip", 120_000)
    line = old_agent.command(options(), Path("ours.txt"), file)
    assert "--fresh_start" not in line and line[line.index("--checkpoint") + 1] == str(file)
    (tmp_path / "lagrangian_seed0_two_phase_100000_steps.zip").touch()
    with pytest.raises(SystemExit, match="no checkpoint"):          # another training, whose name only starts in the same way
        last_checkpoint(tmp_path, "lagrangian_seed0")


def test_each_environment_has_its_own_order_of_the_programs():
    """And meets all of them, the networks at the end of the list too. The benchmarks of the evaluation keep their order."""
    import pickle
    make = pickle.loads(pickle.dumps(old_agent.InItsOwnOrder(tuple_of, 50, 3)))
    programs = [str(i) for i in range(50)]
    first, second = (make("rules", programs, env_idx=i)[0] for i in range(2))
    assert first != second and sorted(first) == sorted(second) == sorted(programs) and first == make("rules", programs, env_idx=0)[0]
    assert make("rules", programs[:9], env_idx=1)[0] == programs[:9]


def tuple_of(rules, exprs, **options):
    return exprs, options
