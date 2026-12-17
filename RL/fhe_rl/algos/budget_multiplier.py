"""Lagrange multiplier of the memory budget as a function of the episode's starting state: lambda(p, r).

One policy is trained for a whole range of budgets (env_unified: r = B / M0 drawn per episode). Each
episode carries its own constraint: from program p, with budget r, the final program's relative
violation e = (M - B) / B is at most 0. Whether that constraint can be met depends on p and r together
(M_min(p) / M0(p) <= r): a single multiplier (PID Lagrangian, Stooke et al., ICML 2020), or one of r
alone, mixes the constraints that can be met with those that cannot, and the latter, which have no
finite multiplier, raise it for all (RL/MEMORY_BUDGETS.md section 10.5).

Feasible Actor-Critic (Ma et al., 2021, "Feasible Actor-Critic: Constrained Reinforcement Learning
for Ensuring Statewise Safety") gives each state its own constraint and learns the multipliers as a
network of the state, by dual ascent. Here the state is the episode's starting state s0 = (p, r), as
the policy observes it: the program's embedding and the budget input [log2 r, unconstrained]:

    nu(s0) = softplus(f_psi(s0)),    max_psi  sum_i nu(s0_i) * e_i,    lambda(s0) = min(nu(s0), lambda_max)

over the finished constrained episodes i, softplus keeping the multiplier non-negative as in FAC.
nu grows where budgets are exceeded and shrinks where they are met; where no rewrite meets a budget it
grows without bound (a constraint with no feasible point has no finite multiplier), the lambda used
stays at lambda_max, and the policy minimises the violation there (FAC), without raising lambda for
programs whose budget can be met. The cap applies where lambda is used, not in the dual step, so the
dual step keeps its gradient (softplus' derivative tends to 1) and a multiplier raised too far comes
back down: a sigmoid cap's derivative vanishes at the cap and holds it there.
f_psi reads (p, r) as the policy does: the budget input modulates the program's embedding by FiLM
(policy.CustomFeaturesExtractor, budget_encoding "film"), followed by a head with the cost critic's
architecture (algos/ppo_lagrangian.py). Read as one more input among the embedding's 256, log2 r
(within +-0.4 in training) is ignored. The embedding is the fixed embedder's, so the input does not
change as the policy trains.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from ..utils import mlp

# The policy's input clips log2 r to the same interval (env_unified.BUDGET_LOG2_CLIP).
LOG2_CLIP = 4.0
# The r at which the logs report lambda: each finished episode counts at its nearest grid point.
LOG_GRID = (0.75, 0.85, 0.95, 1.05, 1.15)
HIDDEN_DIMS = (128, 64, 32)


def budget_input(ratio) -> float:
    return float(np.clip(np.log2(ratio), -LOG2_CLIP, LOG2_CLIP))


def state_input(observation, budget_condition) -> np.ndarray:
    """The multiplier's input for one starting state: the program's embedding and [log2 r, unconstrained]."""
    return np.concatenate([np.asarray(observation, dtype=np.float32).reshape(-1),
                           np.asarray(budget_condition, dtype=np.float32).reshape(-1)])


class StateMultiplier(nn.Module):
    def __init__(self, embed_dim: int, budget_dim: int = 2, lambda_max: float = 20.0, lambda_init: float = 0.1,
                 lr: float = 1e-3, seed: int = 0, log_window: int = 512):
        super().__init__()
        from gymnasium import spaces
        from ..policy import CustomFeaturesExtractor
        self.embed_dim, self.budget_dim = int(embed_dim), int(budget_dim)
        self.in_dim = self.embed_dim + self.budget_dim
        self.lambda_max = float(lambda_max)
        space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, shape=(self.embed_dim,), dtype=np.float32),
            "budget_condition": spaces.Box(-np.inf, np.inf, shape=(self.budget_dim,), dtype=np.float32)})
        with torch.random.fork_rng():  # its own seed, without moving the global generator
            torch.manual_seed(seed)
            self.film = CustomFeaturesExtractor(space, budget_encoding="film")
            self.head = mlp(self.film.features_dim, list(HIDDEN_DIMS), 1, layernorm=True)
        self.net = nn.ModuleDict({"film": self.film, "head": self.head})
        last = [m for m in self.head.modules() if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            # Start at lambda_init for every state, as the PID Lagrangian does (softplus^-1).
            last.weight.zero_()
            last.bias.fill_(float(np.log(np.expm1(lambda_init))))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._recent = deque(maxlen=log_window)  # (r, lambda) of the last finished episodes, for the logs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The uncapped multiplier nu for inputs x of shape (n, in_dim): [embedding, budget_condition]."""
        x = x.reshape(-1, self.in_dim)
        features = self.film({"observation": x[:, :self.embed_dim], "budget_condition": x[:, self.embed_dim:]})
        return nn.functional.softplus(self.head(features).squeeze(-1))

    def values(self, x) -> np.ndarray:
        """lambda = min(nu, lambda_max), the multiplier the penalty and the advantages use."""
        with torch.no_grad():
            nu = self(torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1, self.in_dim))).numpy()
        return np.minimum(nu, self.lambda_max)

    def update(self, x, violation) -> float:
        """One dual ascent step on episodes with starting states x and relative violations e."""
        x = torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1, self.in_dim))
        e = torch.as_tensor(np.asarray(violation, dtype=np.float32).reshape(-1))
        nu = self(x)
        loss = -(nu * e).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        log2r = x[:, -2].numpy()
        lam = np.minimum(nu.detach().numpy(), self.lambda_max)
        self._recent.extend(zip(np.exp2(log2r).tolist(), lam.tolist()))
        return float(-loss.detach())

    def curve(self, grid=LOG_GRID) -> dict[float, float]:
        """Mean lambda of the recent episodes, by nearest r of the grid (absent if none)."""
        if not self._recent:
            return {}
        r, lam = np.array(self._recent).T
        nearest = np.abs(r[:, None] - np.array(grid)[None, :]).argmin(axis=1)
        return {float(g): float(lam[nearest == k].mean()) for k, g in enumerate(grid) if (nearest == k).any()}

    def at_cap(self) -> float:
        """Share of the recent episodes whose lambda is within 1% of lambda_max (infeasible budgets)."""
        if not self._recent:
            return 0.0
        lam = np.array(self._recent)[:, 1]
        return float((lam >= 0.99 * self.lambda_max).mean())

    def mean(self) -> float:
        return float(np.mean(np.array(self._recent)[:, 1])) if self._recent else 0.0

    def save_state(self, path: str):
        torch.save({"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "lambda_max": self.lambda_max, "embed_dim": self.embed_dim, "budget_dim": self.budget_dim}, path)

    def load_state(self, path: str):
        state = torch.load(path, map_location="cpu")
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lambda_max = float(state["lambda_max"])
