"""The network of the single agent (RL/fhe_rl/policy_agent.py), on states of the real environment.
Run: python -m pytest tests/test_policy_agent.py. Needs the compiler, as test_env_agent.py."""
import csv

import numpy as np
import pytest

from test_env_agent import PROGRAMS, ROOT, ROTATIONS, RUNNER  # noqa: F401  (first: it sets the paths and the options)
import torch  # noqa: E402
from fhe_rl.env_agent import ACTIONS, DECOMPOSE_KEY, END, KEEP, OFFLOAD, REORDER, REWRITE, fheEnvAgent  # noqa: E402
from fhe_rl.policy_agent import AgentPolicy  # noqa: E402
from fhe_rl.utils import create_rules  # noqa: E402

pytestmark = pytest.mark.skipif(not RUNNER.exists(), reason=f"{RUNNER} is not built")


V = "(Vec a b c d e f g h)"
FOUR = f"(VecAdd (VecAdd (<< {V} 1) (<< {V} 2)) (VecAdd (<< {V} 3) (<< {V} 4)))"       # 4 = 1 + 3 = 2 + 2


def make_env(**kwargs):
    rules = create_rules(str(ROOT / "RL/rules.txt"), str(ROOT / "RL/rotations_rules.txt"))
    return fheEnvAgent(rules, PROGRAMS, memory_backend="heongpu", verbose=False, **{"max_steps": 30, **kwargs})


@pytest.fixture(scope="module")
def env():
    env = make_env()
    yield env
    env.close()


@pytest.fixture()
def policy(env):
    torch.manual_seed(0)
    return AgentPolicy(env.observation_space, env.action_space, lambda _: 1e-3)


def states(env, programs=PROGRAMS, steps=5, seed=0):
    """(observation, legal actions) of states met by random actions."""
    rng = np.random.default_rng(seed)
    for expr in programs:
        obs, _ = env.reset(seed=0, options=dict(expression=expr, budget_ratio=0.7))
        for _ in range(steps):
            m = env.masks()
            legal = [(REWRITE, a, b) for a, b in np.argwhere(m["rewrite_mask"])]
            legal += [(DECOMPOSE_KEY, a, b) for a, b in np.argwhere(m["key_mask"])]
            legal += [(k, a, 0) for k in (OFFLOAD, KEEP) for a in np.flatnonzero(m["interval_mask"][k - OFFLOAD])]
            legal += [(REORDER, a, b) for a, (first, last) in enumerate(m["places"]) if first >= 0
                      for b in range(first, last + 1) if b != a]
            yield obs, legal + [(END, 0, 0)]
            obs = env.step(env.random_action(rng, end=0))[0]


def batch(many):
    return {k: torch.as_tensor(np.stack([o[k] for o in many])) for k in many[0]}


def test_the_probabilities_of_the_legal_actions_sum_to_one(env, policy):
    for obs, legal in states(env, PROGRAMS[:5]):
        total = 0.0
        for i in range(0, len(legal), 256):
            some = torch.as_tensor(np.array(legal[i:i + 256]))
            with torch.no_grad():
                log_prob = policy.evaluate_actions({k: v.expand(len(some), *v.shape[1:]) for k, v in batch([obs]).items()}, some)[1]
            total += float(log_prob.double().exp().sum())
        assert total == pytest.approx(1, abs=1e-3)


def test_chosen_actions_are_legal(env, policy):
    seen = set()
    for obs, legal in states(env):
        legal = {tuple(map(int, a)) for a in legal}
        for _ in range(10):
            action = tuple(int(x) for x in policy.predict(obs)[0])
            assert action in legal and env.is_legal(action)
            seen.add(action[0])
        assert tuple(int(x) for x in policy.predict(obs, deterministic=True)[0]) in legal
    assert seen >= {REWRITE, DECOMPOSE_KEY, OFFLOAD, KEEP, REORDER}, [ACTIONS[k] for k in seen]


def test_same_answer_alone_and_in_a_batch(env, policy):
    """Programs of different sizes together: the empty rows have no effect."""
    many = [obs for obs, _ in states(env)]
    with torch.no_grad():
        actions, values, log_prob = policy(batch(many))
        again = policy.evaluate_actions(batch(many), actions.float())       # PPO stores the actions as floats
        np.testing.assert_allclose(again[0], values, atol=1e-4)
        np.testing.assert_allclose(again[1], log_prob, atol=1e-4)
        assert (again[2] >= -1e-4).all() and (again[2] <= 3 + 1e-4).all()
        for i, obs in enumerate(many):
            value, alone, _ = policy.evaluate_actions(batch([obs]), actions[i:i + 1])
            assert float(value) == pytest.approx(float(values[i]), abs=1e-4)
            assert float(alone) == pytest.approx(float(log_prob[i]), abs=1e-4)


def test_every_weight_learns(env, policy):
    many, actions, rng = [], [], np.random.default_rng(0)
    for obs, legal in states(env, [FOUR, *PROGRAMS[:4]], steps=8):
        obs = {**obs, "observation": rng.normal(size=obs["observation"].shape).astype(np.float32)}  # zeros without embedder
        for kind in range(len(ACTIONS)):
            some = [a for a in legal if a[0] == kind]
            if some:                # the first parameter with the most second ones: a single choice teaches nothing
                first = [a[1] for a in some]
                many.append(obs)
                actions.append(some[first.index(max(first, key=first.count))])
    values, log_prob, entropy = policy.evaluate_actions(batch(many), torch.as_tensor(np.array(actions)))
    (values.sum() + log_prob.sum() + entropy.sum()).backward()
    for name, p in policy.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_small_gradients_still_teach(policy):
    """The optimizer does not ignore the small gradients of the choices: the epsilon of the agent of before."""
    from fhe_rl.agent_log import kept_steps
    assert {g["eps"] for g in policy.optimizer.param_groups} == {1e-8}
    adam = torch.optim.Adam([weight := torch.nn.Parameter(torch.zeros(3))], eps=policy.optimizer.param_groups[0]["eps"])
    weight.grad = torch.full((3,), 5e-7)            # the usual size for the choice of the key, in the trainings of December
    adam.step()
    assert kept_steps(adam, [("key_head.0.weight", weight)])["key_head"] > 0.95


def test_untrained_agent_rarely_stops(env, policy):
    stop = []
    for obs, _ in states(env):
        with torch.no_grad():
            stop.append(float(policy.evaluate_actions(batch([obs]), torch.tensor([[END, 0, 0]]))[1].exp()))
    assert max(stop) < 0.05


def test_ppo_updates_saves_and_loads(env, tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from fhe_rl.agent_log import EpisodeCallback, EpisodeLog, read_steps
    from fhe_rl.algos.lagrangian_violation import ViolationLagrangianWrapper
    venv = ViolationLagrangianWrapper(DummyVecEnv([lambda: make_env(record_states=True)] * 2))
    try:
        model = PPO(AgentPolicy, venv, n_steps=32, batch_size=16, n_epochs=2, device="cpu", policy_kwargs=dict(width=32))
        before = {k: v.clone() for k, v in model.policy.state_dict().items()}
        log = EpisodeLog(tmp_path, "test", PROGRAMS)
        model.learn(256, callback=EpisodeCallback(log))
        log.close()
        rows = list(csv.DictReader(open(tmp_path / "test_episodes.csv", newline="")))
        steps = list(read_steps(tmp_path / "test_steps.jsonl.xz"))
        assert len(rows) == len(steps) == log.episodes >= 4
        for row, episode in zip(rows, steps):
            taken = episode["steps"]
            assert int(row["steps"]) == len(taken) == sum(int(row[a]) for a in ACTIONS) <= 30
            assert float(row["reward"]) == pytest.approx(sum(s["reward"] for s in taken), abs=1e-3)
            assert float(row["final_ms"]) == taken[-1]["time_ms"] and row["program"].isdigit()
            fitting = [s["time_ms"] for s in taken if s["fits"]]
            previous = episode["start"]
            assert previous["expression"] == PROGRAMS[int(row["program"])] and previous["time_ms"] == pytest.approx(episode["start_ms"], abs=1e-3)
            for s in taken:         # the states follow each other: a plan action keeps the expression, an undone one keeps all
                after = s["state"]
                assert after["time_ms"] == s["time_ms"] and after["peak_mb"] == s["peak_mb"] and 0 < s["probability"] <= 1
                assert len(after["operations"]) == len(after["memory_mb"])
                if s["choice"][0] not in (REWRITE, DECOMPOSE_KEY):
                    assert after["expression"] == previous["expression"]
                if s["undone"] or s["choice"][0] == END:
                    assert after == previous
                assert s["reward"] == pytest.approx(s["env_reward"] - s["penalty"], abs=1e-4)
                previous = after
            if fitting:             # the starting plan can also be the best
                assert float(row["best_ms"]) <= min(fitting) + 1e-3
        assert any(not torch.equal(v, before[k]) for k, v in model.policy.state_dict().items())
        assert all(torch.isfinite(v).all() for v in model.policy.state_dict().values())
        model.save(tmp_path / "agent.zip")
        other = PPO.load(tmp_path / "agent.zip", device="cpu")
        for obs, _ in states(env, PROGRAMS[:3], steps=2):
            assert (model.predict(obs, deterministic=True)[0] == other.predict(obs, deterministic=True)[0]).all()
    finally:
        venv.close()


def test_multiplier_of_reward_a():
    """The original multiplier goes to 0 when most episodes end below their budget; the other follows the violations."""
    from fhe_rl.algos.lagrangian_pid import PIDLagrangianWrapper
    from fhe_rl.algos.lagrangian_violation import ViolationLagrangianWrapper

    def multiplier(cls, ends):
        wrapper = cls.__new__(cls)              # only its controller: no environment
        wrapper.Kp, wrapper.Ki, wrapper.Kd, wrapper.lambda_penalty, wrapper.lambda_max = 0.005, 0.001, 0.001, 0.1, 20.0
        wrapper._integral = wrapper._prev_error = 0.0
        wrapper.tolerance = 0.01
        path = []
        for memory in ends:
            wrapper.update_lambda_penalty(memory, 100.0)
            path.append(wrapper.lambda_penalty)
        return path
    often_over = [60.0, 120.0, 55.0, 70.0] * 100            # one episode in four, 20% over
    assert multiplier(PIDLagrangianWrapper, often_over)[-1] == 0
    path = multiplier(ViolationLagrangianWrapper, often_over)
    assert path[-1] > 1 and path[-1] > path[100] > path[20]
    assert multiplier(ViolationLagrangianWrapper, [60.0] * 400)[-1] < 0.1       # nothing over: it comes down
    assert max(multiplier(ViolationLagrangianWrapper, [300.0] * 3000)) == 20


def test_penalty_of_the_judged_program():
    """No penalty when the delivered program fits, even if the last one does not; a penalty when nothing fits."""
    from fhe_rl.algos.lagrangian_violation import ViolationLagrangianWrapper
    wrapper = ViolationLagrangianWrapper.__new__(ViolationLagrangianWrapper)
    wrapper.Kp = wrapper.Ki = wrapper.Kd = 0.0
    wrapper.lambda_penalty, wrapper.lambda_max, wrapper._integral, wrapper._prev_error, wrapper.tolerance = 0.5, 20.0, 0.0, 0.0, 0.01

    class Fake:
        def step_wait(self):
            infos = [dict(constraint_value=130.0, judged_mb=90.0, budget=100.0), dict(constraint_value=120.0, judged_mb=120.0, budget=100.0),
                     dict(constraint_value=150.0, budget=100.0)]
            return None, np.array([10.0, 10.0, 1.0]), np.array([True, True, False]), infos
    wrapper.venv = Fake()
    assert list(wrapper.step_wait()[1]) == [10.0, 10.0 - 0.5 * 20.0, 1.0]
