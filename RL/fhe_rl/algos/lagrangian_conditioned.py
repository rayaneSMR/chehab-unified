"""Lagrangian penalty with a multiplier that depends on the budget (option B, RL/MEMORY_BUDGETS.md).

The same shaping as PIDLagrangianWrapper, at the end of each episode,

    reward -= lambda * 100 * max(0, e),   e = (M - B) / B,

with lambda = lambda(r) evaluated at the episode's own budget r = B / M0 (algos/budget_multiplier.py)
instead of one value for every budget. lambda(r) takes one dual ascent step per batch of finished
constrained episodes (one per environment by default). Unconstrained episodes are neither penalised
nor used in the update.
"""

from __future__ import annotations

import json

from stable_baselines3.common.vec_env import VecEnvWrapper

from .budget_multiplier import BudgetMultiplier, budget_input


class ConditionedLagrangianWrapper(VecEnvWrapper):
    def __init__(self, venv, lambda_max: float = 20.0, lambda_init: float = 0.1, lr: float = 1e-3,
                 batch: int | None = None, seed: int = 0):
        super().__init__(venv)
        self.multiplier = BudgetMultiplier(lambda_max=lambda_max, lambda_init=lambda_init, lr=lr, seed=seed)
        self.batch = batch or venv.num_envs
        self._x: list[float] = []
        self._e: list[float] = []
        self.updates = 0

    @property
    def lambda_penalty(self) -> float:
        """lambda at r = 1 (the program's own peak), for the logs that expect one value."""
        return self.multiplier.curve((1.0,))[1.0]

    def lambda_curve(self) -> dict[float, float]:
        return self.multiplier.curve()

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i, info in enumerate(infos):
            if not dones[i]:
                continue
            ratio = info.get("budget_ratio")
            if ratio is None:  # unconstrained
                continue
            budget = float(info.get("budget", 1.0))
            e = (float(info.get("constraint_value", 0.0)) - budget) / max(budget, 1e-9)
            x = budget_input(ratio)
            if e > 0:
                rewards[i] -= float(self.multiplier.values([x])[0]) * 100.0 * e
            self._x.append(x)
            self._e.append(e)
        if len(self._x) >= self.batch:
            self.multiplier.update(self._x, self._e)
            self.updates += 1
            self._x.clear()
            self._e.clear()
        return obs, rewards, dones, infos

    def save_state(self, path: str):
        self.multiplier.save_state(path.replace(".json", ".pt"))
        with open(path, "w") as f:
            json.dump({"updates": self.updates, "lambda": self.lambda_curve()}, f)

    def load_state(self, path: str):
        self.multiplier.load_state(path.replace(".json", ".pt"))
        with open(path) as f:
            self.updates = json.load(f).get("updates", 0)
