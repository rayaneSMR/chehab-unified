"""PPO-Lagrangian with a cost critic and a multiplier of the episode's starting state (option C,
RL/MEMORY_BUDGETS.md).

PPO-Lagrangian (Ray et al., 2019, "Benchmarking Safe Exploration in Deep RL") keeps the constraint
out of the reward: a second critic estimates the expected cost, and the policy is updated with the
advantage

    A = (A_reward - lambda * A_cost) / (1 + lambda).

Here, as in constraint-conditioned policy optimisation (Yao et al., NeurIPS 2023), one policy serves
every budget, so the cost critic sees the budget (it reads the policy's features, which include
log2 r) and the multiplier is lambda(s0), s0 = (program, r) the episode's starting state
(algos/budget_multiplier.py, Feasible Actor-Critic). Each sample's advantage uses the lambda of its
episode's starting state. lambda is updated by dual ascent on the finished constrained episodes, one
step per batch of n_envs of them, as the multiplier of option B (algos/lagrangian_conditioned.py), so
that B and C differ only in where lambda acts.

The cost of an episode is 100 * max(0, e), e = (M - B) / B, the final program's relative violation in
percent (the scale of the penalty of the other Lagrangian wrappers), on its last step; 0 on the other
steps and in unconstrained episodes. The reward is the environment's, unchanged.

The cost critic reads the policy's encoder features without training the encoder, so the policy and
its checkpoints are unchanged; its own weights and optimiser, and the multiplier's, are saved with
the model.
"""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from ..utils import mlp
from .budget_multiplier import StateMultiplier, state_input


class _CostRecorder(BaseCallback):
    """Stores each step's cost at the rollout buffer position the step is about to be written to."""

    def __init__(self, owner: "PPOLagrangian"):
        super().__init__()
        self.owner = owner

    def _on_step(self) -> bool:
        owner = self.owner
        pos = owner.rollout_buffer.pos
        # owner._last_obs is the observation of the sample written at pos; at an episode's first step it
        # is the episode's starting state.
        for i, first in enumerate(owner._last_episode_starts):
            if first or owner._start[i] is None:
                owner._start[i] = state_input(owner._last_obs["observation"][i],
                                              owner._last_obs["budget_condition"][i])
            owner._start_inputs[pos, i] = owner._start[i]
        for i, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"])):
            if not done or info.get("budget_ratio") is None:
                continue
            budget = float(info.get("budget", 1.0))
            e = (float(info.get("constraint_value", 0.0)) - budget) / max(budget, 1e-9)
            owner._costs[pos, i] = 100.0 * max(0.0, e)
            owner._episode_x.append(owner._start[i])
            owner._episode_e.append(e)
            if len(owner._episode_x) >= owner.n_envs:
                owner._dual_step()
        return True


class PPOLagrangian(PPO):
    def __init__(self, *args, lambda_max: float = 20.0, lambda_init: float = 0.1,
                 multiplier_lr: float = 1e-3, cost_hidden_dims=(128, 64, 32), **kwargs):
        self.lambda_max = lambda_max
        self.lambda_init = lambda_init
        self.multiplier_lr = multiplier_lr
        self.cost_hidden_dims = list(cost_hidden_dims)
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        lr = self.lr_schedule(1.0)
        self.cost_critic = mlp(self.policy.encoder.features_dim, self.cost_hidden_dims, 1,
                               layernorm=True).to(self.device)
        self.cost_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=lr)
        space = self.observation_space
        self.multiplier = StateMultiplier(space["observation"].shape[0], space["budget_condition"].shape[0],
                                          lambda_max=self.lambda_max, lambda_init=self.lambda_init,
                                          lr=self.multiplier_lr, seed=self.seed or 0)
        in_dim = self.multiplier.in_dim
        self._costs = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self._start = [None] * self.n_envs  # multiplier input of each environment's current episode
        self._start_inputs = np.zeros((self.n_steps, self.n_envs, in_dim), dtype=np.float32)
        self._episode_x: list[np.ndarray] = []
        self._episode_e: list[float] = []
        self._rollout_e: list[float] = []
        self.dual_updates = 0
        self._recorder = None

    def _dual_step(self) -> None:
        """One dual ascent step of lambda(s0) on the batch of finished constrained episodes."""
        self.multiplier.update(self._episode_x, self._episode_e)
        self.dual_updates += 1
        self._rollout_e.extend(self._episode_e)
        self._episode_x.clear()
        self._episode_e.clear()

    # Saved with th.save, not pickled.
    def _get_torch_save_params(self):
        state_dicts, variables = super()._get_torch_save_params()
        return state_dicts + ["cost_critic", "cost_optimizer", "multiplier", "multiplier.optimizer"], variables

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "cost_critic", "cost_optimizer", "multiplier", "_costs", "_episode_x", "_episode_e", "_rollout_e",
            "_start", "_start_inputs", "_recorder"]

    # The logs that expect one value (UnifiedMetricsCallback) read the mean lambda of the recent episodes.
    @property
    def lambda_penalty(self) -> float:
        return self.multiplier.mean()

    def lambda_curve(self) -> dict[float, float]:
        return self.multiplier.curve()

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        self._costs[:] = 0.0
        if self._recorder is None:
            self._recorder = _CostRecorder(self)
            self._recorder.init_callback(self)
        # The caller's callbacks are already initialised by learn(); the list only dispatches to them.
        combined = CallbackList([callback, self._recorder])
        combined.model = self
        return super().collect_rollouts(env, combined, rollout_buffer, n_rollout_steps)

    def _features(self, observations: dict) -> torch.Tensor:
        """Encoder features of observations of shape (n, ...), in chunks, without gradient."""
        n = len(next(iter(observations.values())))
        out = []
        with torch.no_grad():
            for start in range(0, n, self.batch_size):
                chunk = {k: torch.as_tensor(v[start:start + self.batch_size], device=self.device,
                                            dtype=torch.float32) for k, v in observations.items()}
                out.append(self.policy.encoder(chunk))
        return torch.cat(out)

    def train(self) -> None:
        buf = self.rollout_buffer
        n_steps, n_envs = buf.buffer_size, buf.n_envs
        flat_obs = {k: v.reshape(n_steps * n_envs, *v.shape[2:]) for k, v in buf.observations.items()}
        features = self._features(flat_obs)
        last_features = self._features({k: np.asarray(v) for k, v in self._last_obs.items()})

        # Cost advantages by GAE, as RolloutBuffer.compute_returns_and_advantage does for the reward.
        with torch.no_grad():
            values = self.cost_critic(features).squeeze(-1).cpu().numpy().reshape(n_steps, n_envs)
            last_values = self.cost_critic(last_features).squeeze(-1).cpu().numpy()
        costs = self._costs[:n_steps]
        advantages = np.zeros_like(values)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        last_dones = np.asarray(self._last_episode_starts, dtype=np.float32)
        for step in reversed(range(n_steps)):
            if step == n_steps - 1:
                non_terminal, next_values = 1.0 - last_dones, last_values
            else:
                non_terminal, next_values = 1.0 - buf.episode_starts[step + 1], values[step + 1]
            delta = costs[step] + self.gamma * next_values * non_terminal - values[step]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            advantages[step] = last_gae
        returns = advantages + values

        # lambda of each sample's episode, at its starting state; 0 for unconstrained episodes (last input,
        # the unconstrained flag of budget_condition).
        starts = self._start_inputs[:n_steps]
        lam = self.multiplier.values(starts.reshape(-1, starts.shape[-1])).reshape(n_steps, n_envs)
        lam[starts[..., -1] > 0.5] = 0.0
        buf.advantages = (buf.advantages - lam * advantages) / (1.0 + lam)

        # The dual steps of this rollout were taken as its episodes finished (_CostRecorder).
        if self._rollout_e:
            self.logger.record("lagrangian/episodes", len(self._rollout_e))
            self.logger.record("lagrangian/mean_violation", float(np.mean(self._rollout_e)))
            self._rollout_e.clear()
        self.logger.record("lagrangian/dual_updates", self.dual_updates)
        self.logger.record("lagrangian/lambda_at_cap", self.multiplier.at_cap())
        for r, value in self.lambda_curve().items():
            self.logger.record(f"lagrangian/lambda_r{r:.2f}", value)

        # Cost critic: regression on the cost returns, same epochs and minibatches as PPO.
        target = torch.as_tensor(returns.reshape(-1), device=self.device)
        losses = []
        for _ in range(self.n_epochs):
            for idx in torch.randperm(len(target), device=self.device).split(self.batch_size):
                loss = torch.nn.functional.mse_loss(self.cost_critic(features[idx]).squeeze(-1), target[idx])
                self.cost_optimizer.zero_grad()
                loss.backward()
                self.cost_optimizer.step()
                losses.append(loss.item())
        self.logger.record("lagrangian/cost_value_loss", float(np.mean(losses)))

        super().train()
