"""The final tests of a training (scripts/train_agent_small.py): one that is blocked must not block the job."""
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
import train_agent_small as T  # noqa: E402


class Pool:
    """Answers the first tasks, then nothing."""
    stopped = False

    def __init__(self, answers):
        self.answers = answers

    def imap(self, _, tasks):
        given = iter(tasks[:self.answers])

        class Answers:
            def next(self, timeout):
                task = next(given, None)
                if task is None:
                    raise multiprocessing.TimeoutError
                return task[2], task[3], 0.5, [], (3, 1.0)
        return Answers()

    def terminate(self):
        self.stopped = True


def test_a_blocked_test_keeps_the_other_results(capsys):
    shares, named = (0.1, 0.9), [("one", ""), ("two", "")]
    pool = Pool(100)
    results, efforts = {}, {}
    results["random actions"], efforts["random actions"] = T.evaluate(pool, "random actions", 2, shares, 3)
    assert not pool.stopped and all(len(x) == 3 for x in results["random actions"].values())
    blocked = Pool(1)
    name = "network, trained, best choice"
    results[name], efforts[name] = T.evaluate(blocked, name, 2, shares, 1)
    assert blocked.stopped and sum(map(len, results[name].values())) == 1
    T.report("RESULT", results, efforts, named)
    out = capsys.readouterr().out
    assert "WARNING" in out and "mean over 4 cases" in out and "incomplete: 1 cases of 4" in out and "none" in out


def test_reward_scale_only_changes_what_ppo_sees():
    import numpy as np
    from stable_baselines3.common.vec_env import DummyVecEnv
    import gymnasium as gym
    from fhe_rl.algos.reward_scale import RewardScale

    class One(gym.Env):
        observation_space, action_space = gym.spaces.Box(0, 1, (1,)), gym.spaces.Discrete(2)

        def reset(self, seed=None, options=None):
            return np.zeros(1, np.float32), {}

        def step(self, action):
            return np.zeros(1, np.float32), 50.0, True, False, {"env_reward": 50.0}

    venv = RewardScale(DummyVecEnv([One]), 25.0)
    venv.reset()
    _, rewards, _, infos = venv.step(np.array([0]))
    assert rewards[0] == 2 and infos[0]["env_reward"] == 50 and getattr(venv, "reward_scale") == 25


def test_unseen_programs_are_never_those_of_the_training():
    train, a, b = ({e for _, e in T.programs(x)} for x in ("all", "unseen_a", "unseen_b"))
    assert len(a) == len(b) == 31 and not a & b and not (a | b) & train


def test_a_method_that_does_not_always_fit_keeps_the_cases_of_the_others(capsys, tmp_path):
    """An agent that only rewrites sometimes delivers nothing: its own line, and the other means do not change."""
    cases, named = [(0, 0.1), (0, 0.9)], [("one", "")]
    results = {"random actions": {c: [0.9] for c in cases}, "network, trained": {cases[0]: [None], cases[1]: [0.4]},
               "network, trained, then rule": {c: [0.6] for c in cases}}
    efforts = {m: {c: [(3, 1.0)] for c in cases} for m in results}
    T.report("RESULT", results, efforts, named)
    out = capsys.readouterr().out
    assert "mean over 2 cases" in out and "0.400 on its 1 cases that always fit; episodes that deliver nothing: 50%" in out
    a = type("A", (), dict(out=tmp_path, reward="best_so_far", seed=0))
    T.save(results, efforts, a, "x", {"network, trained": {c: [dict(limit_mb=5.0, over=0.1, keys=2, then_rule=0.6)] for c in cases}})
    import csv
    rows = list(csv.DictReader(open(tmp_path / "x.csv")))
    assert rows[2]["time_over_start"] == "" and rows[2]["over"] == "0.1" and rows[2]["then_rule"] == "0.6" and rows[0]["over"] == ""


def test_training_programs():
    """The same list whatever the agent, 10% of networks, none of the programs of the tests, nor their structure with other weights."""
    import train_agent_small as T
    from training_programs import KINDS, LONGEST, networks, structure, training_programs
    T.use_unified()
    tests = [e for _, e in T.programs("all")]
    first = training_programs(tests, 0.1, sample=80)
    assert first == training_programs(tests, 0.1, sample=80)
    made = [e for e in first if "<<" in e]
    assert abs(len(made) / len(first) - 0.1) < 0.02 and not set(first) & set(tests)
    fewer = training_programs(tests + first[:3], 0.1, sample=80)
    assert not set(first[:3]) & set(fewer)
    many = networks(400, tests)
    assert len(set(many)) == 400 and max(map(len, many)) <= LONGEST and not {structure(e) for e in many} & {structure(e) for e in tests}
    assert structure(tests[-1]) not in {structure(e) for e in networks(20, [])} and len(KINDS) == 5


def test_kept_steps():
    """A weight with a normal gradient keeps its step, one with a gradient far below the epsilon of Adam does not learn."""
    import torch
    from fhe_rl.agent_log import kept_steps
    big, small = (torch.nn.Parameter(torch.zeros(4)) for _ in range(2))
    adam = torch.optim.Adam([big, small], lr=1e-3, eps=1e-5)
    for _ in range(3):
        big.grad, small.grad = torch.full((4,), 1e-2), torch.full((4,), 1e-7)
        adam.step()
    kept = kept_steps(adam, [("type_head.0.weight", big), ("interval_heads.KEEP.0.weight", small)])
    assert kept["type_head"] > 0.99 and kept["interval_heads.KEEP"] < 0.02


def test_states_of_one_episode_out_of_n(tmp_path):
    """A long training keeps every action and reward, but not every state."""
    from fhe_rl.agent_log import EpisodeLog, read_steps
    log = EpisodeLog(tmp_path, "x", ["p"], states_every=3)
    state = dict(expression="p")
    for _ in range(7):
        for end in (False, True):
            log.step(0, dict(action="a", choice=(0, 0, 0), undone=False, env_reward=1.0, c_exec=1.0, constraint_value=1.0, is_compliant=True,
                             program="p", budget_ratio=1.0, budget=1.0, best_time_ms=1.0, start_time_ms=1.0, state=state, start_state=state), 1.0, end)
    log.close()
    found = list(read_steps(tmp_path / "x_steps.jsonl.xz"))
    assert [e["start"] is not None for e in found] == [True, False, False, True, False, False, True]
    assert all(len(e["steps"]) == 2 and (e["steps"][0]["state"] is not None) == (e["start"] is not None) for e in found)
