"""Lagrange multiplier that depends on the memory budget: lambda(r), r = B / M0.

One policy is trained for a whole range of budgets (env_unified: r drawn per episode). A single
multiplier, as in the PID Lagrangian (Stooke et al., ICML 2020), enforces a single threshold: with
budgets from infeasible to loose, its update follows the average sign of the violations and serves
none of them. Here the multiplier is a function of the budget, as Feasible Actor-Critic (Ma et al.,
2021) makes it a function of the state:

    lambda(r) = lambda_max * sigmoid(f_psi(log2 r))

with f_psi a small network. The constraint of a budget is that the final program's relative
violation e = (M - B) / B is at most 0, and psi follows the dual ascent of the Lagrangian,

    max_psi  sum_i lambda(r_i) * e_i

over the constrained episodes i: lambda(r) grows where budgets r are exceeded and shrinks where they
are met. Unconstrained episodes have no budget and take no part.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# The policy's input clips log2 r to the same interval (env_unified.BUDGET_LOG2_CLIP).
LOG2_CLIP = 4.0


def budget_input(ratio) -> float:
    return float(np.clip(np.log2(ratio), -LOG2_CLIP, LOG2_CLIP))


class BudgetMultiplier(nn.Module):
    def __init__(self, lambda_max: float = 20.0, lambda_init: float = 0.1, hidden: int = 16,
                 lr: float = 1e-3, seed: int = 0):
        super().__init__()
        self.lambda_max = float(lambda_max)
        generator = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():
            for layer in (self.net[0], self.net[2]):
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator) * 0.1)
                layer.bias.zero_()
            # Start at lambda_init for every budget, as the PID Lagrangian does.
            self.net[2].weight.zero_()
            self.net[2].bias.fill_(float(np.log(lambda_init / (self.lambda_max - lambda_init))))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """lambda for inputs x = log2 r, shape (n,)."""
        return self.lambda_max * torch.sigmoid(self.net(x.reshape(-1, 1)).squeeze(-1))

    def values(self, x) -> np.ndarray:
        with torch.no_grad():
            return self(torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1))).numpy()

    def update(self, x, violation) -> float:
        """One dual ascent step on episodes with inputs x = log2 r and relative violations e."""
        x = torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1))
        e = torch.as_tensor(np.asarray(violation, dtype=np.float32).reshape(-1))
        loss = -(self(x) * e).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(-loss.detach())

    def curve(self, ratios=(0.75, 0.85, 0.95, 1.05, 1.15)) -> dict[float, float]:
        lam = self.values([budget_input(r) for r in ratios])
        return {float(r): float(v) for r, v in zip(ratios, lam)}

    def save_state(self, path: str):
        torch.save({"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "lambda_max": self.lambda_max}, path)

    def load_state(self, path: str):
        state = torch.load(path, map_location="cpu")
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lambda_max = float(state["lambda_max"])
