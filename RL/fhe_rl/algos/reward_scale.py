"""Rewards divided by a constant, for PPO only: the best policy does not change, and the logs keep the real rewards.

Why: the returns of the single agent spread over about 25 (100 x a gain), and its network is shared by the policy and by
the value. Measured on a trained agent (28 December): in the shared part, the gradient of the value loss is 350 times that
of the policy, and the clip of the total norm at 0.5 then leaves almost nothing of the policy's. The gradient of the value
loss goes with the square of the scale: with returns divided by their spread, both have the same order."""
from stable_baselines3.common.vec_env import VecEnvWrapper


class RewardScale(VecEnvWrapper):
    def __init__(self, venv, scale: float):
        super().__init__(venv)
        if not scale > 0:
            raise ValueError("the scale must be positive")
        self.reward_scale = scale

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        return obs, rewards / self.reward_scale, dones, infos
