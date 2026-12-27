"""Reward A's multiplier for the agent that plans the memory (env_agent.py): it follows the violations only.

PIDLagrangianWrapper, unchanged, updates its multiplier with (memory - budget) / budget, also when it is negative. There, an
episode that ends far below its budget lowers the multiplier more than a small violation raises it. With the agent's
budgets, up to twice what the first program needs, most episodes end below: the multiplier goes to 0 and stays there,
and a program over its budget costs nothing.

Here the error is the violation, max(0, memory - budget) / budget, minus the mean violation tolerated: as in Stooke et al. (ICML
2020), where the cost is never negative and is compared with a limit. The multiplier rises while the mean violation is
above the tolerance and comes back down below it. It cannot rise in vain, the failure described in
RL/MEMORY_BUDGETS.md, 8.3: with useful_budgets every episode starts with a plan that fits. The penalty itself is the
same: multiplier x violation in percent, at the end of the episode.

The memory is that of the program the episode is judged on (judged_mb in the infos). When it is the delivered one, it fits
whenever any state of the episode does: there is then no violation, and the multiplier only serves the episodes where
nothing fits."""
from .lagrangian_pid import PIDLagrangianWrapper


class ViolationLagrangianWrapper(PIDLagrangianWrapper):
    def __init__(self, venv, tolerance: float = 0.01, **kwargs):
        super().__init__(venv, **kwargs)
        self.tolerance = tolerance

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i in range(len(infos)):
            if dones[i]:
                memory, budget = infos[i].get("judged_mb", infos[i]["constraint_value"]), infos[i]["budget"]
                rewards[i] -= self.lambda_penalty * max(0.0, 100.0 * (memory - budget) / max(budget, 1))
                self.update_lambda_penalty(memory, budget)
        return obs, rewards, dones, infos

    def update_lambda_penalty(self, constraint_value, budget):
        violation = max(0.0, (constraint_value - budget) / max(budget, 1))
        super().update_lambda_penalty(1.0 + violation - self.tolerance, 1.0)      # its error is then violation - tolerance
