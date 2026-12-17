"""Lagrangian penalty with a multiplier of the episode's starting state (option B, RL/MEMORY_BUDGETS.md).

The same shaping as PIDLagrangianWrapper, at the end of each episode,

    reward -= lambda * 100 * max(0, e),   e = (M - B) / B,

with lambda = lambda(s0) evaluated at the episode's starting state s0 = (program, r)
(algos/budget_multiplier.py) instead of one value for every episode. lambda takes one dual ascent step
per batch of finished constrained episodes (one per environment by default), on the same schedule as
PPO-Lagrangian (option C). Unconstrained episodes are neither penalised nor used in the update.
"""

from __future__ import annotations

import json

import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from .budget_multiplier import StateMultiplier, state_input


class ConditionedLagrangianWrapper(VecEnvWrapper):
    def __init__(self, venv, lambda_max: float = 20.0, lambda_init: float = 0.1, lr: float = 1e-3,
                 batch: int | None = None, seed: int = 0):
        super().__init__(venv)
        space = venv.observation_space
        self.multiplier = StateMultiplier(space["observation"].shape[0], space["budget_condition"].shape[0],
                                          lambda_max=lambda_max, lambda_init=lambda_init, lr=lr, seed=seed)
        self.batch = batch or venv.num_envs
        self._start = [None] * venv.num_envs  # multiplier input of each environment's current episode
        self._x: list[np.ndarray] = []
        self._e: list[float] = []
        self.updates = 0

    @property
    def lambda_penalty(self) -> float:
        """Mean lambda of the recent episodes, for the logs that expect one value."""
        return self.multiplier.mean()

    def lambda_curve(self) -> dict[float, float]:
        return self.multiplier.curve()

    def _record_starts(self, obs, envs):
        for i in envs:
            self._start[i] = state_input(obs["observation"][i], obs["budget_condition"][i])

    def reset(self):
        obs = self.venv.reset()
        self._record_starts(obs, range(self.num_envs))
        return obs

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i, info in enumerate(infos):
            if not dones[i] or info.get("budget_ratio") is None:  # running, or unconstrained
                continue
            budget = float(info.get("budget", 1.0))
            e = (float(info.get("constraint_value", 0.0)) - budget) / max(budget, 1e-9)
            x = self._start[i]
            if e > 0:
                rewards[i] -= float(self.multiplier.values(x)[0]) * 100.0 * e
            self._x.append(x)
            self._e.append(e)
            if len(self._x) >= self.batch:
                self.multiplier.update(self._x, self._e)
                self.updates += 1
                self._x.clear()
                self._e.clear()
        # A finished environment was reset by the VecEnv: obs is the first observation of its next episode.
        self._record_starts(obs, np.flatnonzero(dones))
        return obs, rewards, dones, infos

    def save_state(self, path: str):
        self.multiplier.save_state(path.replace(".json", ".pt"))
        with open(path, "w") as f:
            json.dump({"updates": self.updates, "lambda": self.lambda_curve()}, f)

    def load_state(self, path: str):
        self.multiplier.load_state(path.replace(".json", ".pt"))
        with open(path) as f:
            self.updates = json.load(f).get("updates", 0)
