"""The network of the single agent that rewrites and plans (env_agent.py). For stable-baselines3's PPO.

    PPO(AgentPolicy, env, policy_kwargs=dict(width=64, layers=2))

What it reads: the expression (the frozen embedding of the current agent), the numbers of the whole state,
and three tables: the operations in their current order, the intervals of the plan, the rotation keys.

Encoder. Each row becomes ``width`` numbers. Then, ``layers`` times, each row is updated from the rows it is
linked to: an operation from its operands, its users, its neighbours in the order and the intervals that
start or end at it; an interval from the operations at its two ends and from its key; a key from its
intervals; a summary of the state from all of them, which every row also reads.

Choice, in two or three steps, illegal choices excluded at each: the type of action, then its first
parameter, then its second one.
    REWRITE        rule, then match: from the summary only, as the current agent does
    DECOMPOSE_KEY  a score per key, then a score per part
    OFFLOAD, KEEP  a score per interval
    REORDER        a score per operation, then a score per place

The log-probability is the sum over the steps. The entropy given to PPO is that of the type plus those of the
parameters, each divided by its largest possible value: else the actions with many choices would dominate it.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .env_agent import ACTIONS, DATA, DECOMPOSE_KEY, END, KEEP, OFFLOAD, REORDER, REWRITE
from .agent_plan import KINDS


TABLES = ("ops", "intervals", "keys")


def net(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, outputs))


def scorer(inputs: int, width: int) -> nn.Sequential:
    """A score per candidate. No constant at the end: it would not change the probabilities."""
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, 1, bias=False))


def rows(h: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """h[batch, index[batch, i]] for each i; zeros where the index is -1."""
    found = h.gather(1, index.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    return found * (index >= 0).unsqueeze(-1)


def pool(h: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """For each of ``n`` rows, the mean of the h[batch, i] whose index[batch, i] is that row; zeros if none."""
    here = (index >= 0).unsqueeze(-1).to(h.dtype)
    at = index.clamp(min=0).unsqueeze(-1)
    total = h.new_zeros(h.shape[0], n, h.shape[-1]).scatter_add(1, at.expand_as(h), h * here)
    count = h.new_zeros(h.shape[0], n, 1).scatter_add(1, at, here)
    return total / count.clamp(min=1)


def mean(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return h.sum(1) / valid.sum(1, keepdim=True).clamp(min=1)        # the rows that are not valid are zeros


class Layer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ops, self.intervals, self.keys, self.state = (net(k * d, d, d) for k in (8, 5, 3, 5))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(4))

    def forward(self, e: dict) -> dict:
        ops, intervals, keys, state = e["ops"], e["intervals"], e["keys"], e["state"]
        n, nothing = ops.shape[1], torch.zeros_like(ops[:, :1])
        every = lambda h: state.unsqueeze(1).expand(-1, h.shape[1], -1)
        start, end, first, second = e["starts"], e["ends"], *e["operands"].unbind(-1)
        operands = (rows(ops, first) + rows(ops, second)) / 2
        users = (pool(ops, first, n) + pool(ops, second, n)) / 2
        new_ops = self.norms[0](ops + self.ops(torch.cat([
            ops, operands, users, torch.cat([nothing, ops[:, :-1]], 1), torch.cat([ops[:, 1:], nothing], 1),
            pool(intervals, start, n), pool(intervals, end, n), every(ops)], -1)))
        new_intervals = self.norms[1](intervals + self.intervals(torch.cat([
            intervals, rows(ops, start), rows(ops, end), rows(keys, e["interval_key"]), every(intervals)], -1)))
        new_keys = self.norms[2](keys + self.keys(torch.cat([
            keys, pool(intervals, e["interval_key"], keys.shape[1]), every(keys)], -1)))
        ops, intervals, keys = (h * e[f"valid_{k}"].unsqueeze(-1) for k, h in
                                (("ops", new_ops), ("intervals", new_intervals), ("keys", new_keys)))
        largest = ops.masked_fill(~e["valid_ops"].unsqueeze(-1), -1e4).amax(1)
        state = self.norms[3](state + self.state(torch.cat([
            state, mean(ops, e["valid_ops"]), largest, mean(intervals, e["valid_intervals"]),
            mean(keys, e["valid_keys"])], -1)))
        return {**e, "ops": ops, "intervals": intervals, "keys": keys, "state": state}


class AgentPolicy(nn.Module):
    """``end_probability``: how often an untrained agent chooses END."""

    def __init__(self, observation_space, action_space, lr_schedule, width: int = 64, layers: int = 2,
                 end_probability: float = 0.01, **_):
        super().__init__()
        size, d = {k: s.shape for k, s in observation_space.spaces.items()}, width
        n_rules, n_matches = size["rewrite_mask"]
        self.expression = nn.Sequential(nn.LayerNorm(size["observation"][0]), nn.Linear(size["observation"][0], d))
        self.state = net(size["globals"][0] + d, d, d)
        self.tables = nn.ModuleList(nn.Linear(size[k][-1], d) for k in TABLES)     # a ModuleDict refuses "keys"
        self.layers = nn.ModuleList(Layer(d) for _ in range(layers))
        self.type_head = net(d, d, len(ACTIONS))
        self.rule_head, self.rules, self.match_head = net(d, d, n_rules), nn.Embedding(n_rules, d), net(2 * d, d, n_matches)
        self.key_head, self.part_head = scorer(2 * d, d), scorer(3 * d, d)
        self.interval_heads = nn.ModuleDict({ACTIONS[k]: scorer(2 * d, d) for k in (OFFLOAD, KEEP)})
        self.op_head, self.place_head = scorer(2 * d, d), scorer(3 * d + 2, d)      # + side and distance
        self.value_head = net(d, d, 1)
        with torch.no_grad():
            last = self.type_head[-1]
            last.weight *= 0.01
            last.bias.zero_()
            last.bias[END] = math.log(end_probability * (len(ACTIONS) - 1) / (1 - end_probability))
        # The epsilon of the agent of before (policy.py: the default of Adam). With 1e-5, the usual value for PPO, the small
        # gradients of the choices were treated as zero: 3% to 9% of a normal step for the keys (agent_log.kept_steps).
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr_schedule(1), eps=1e-8)

    # ------------------------------------------------------------------------------------------- encoder

    def _encode(self, obs: dict) -> dict:
        """The tables without their empty rows (up to the largest program of the batch), encoded."""
        valid = {"ops": obs["ops"][..., :len(KINDS)].sum(-1) > 0,
                 "intervals": obs["intervals"][..., :len(DATA)].sum(-1) > 0,
                 "keys": obs["keys"][..., 0] > 0}
        n = {k: max(1, int(v.sum(1).max())) for k, v in valid.items()}
        o, i, k = n["ops"], n["intervals"], n["keys"]
        e = {f"valid_{x}": v[:, :n[x]] for x, v in valid.items()}
        for x, layer in zip(TABLES, self.tables):
            e[x] = layer(obs[x][:, :n[x]].float()) * e[f"valid_{x}"].unsqueeze(-1)
        e.update(operands=obs["op_operands"][:, :o].long(), starts=obs["interval_ops"][:, :i, 0].long(),
                 ends=obs["interval_ops"][:, :i, 1].long(), interval_key=obs["interval_key"][:, :i].long(),
                 type_mask=obs["type_mask"].bool(), rewrite_mask=obs["rewrite_mask"].bool(),
                 key_mask=obs["key_mask"][:, :k, :k].bool(), interval_mask=obs["interval_mask"][:, :, :i].bool(),
                 places=obs["places"][:, :o].long())
        e["state"] = self.state(torch.cat([obs["globals"].float(), self.expression(obs["observation"].float())], -1))
        for layer in self.layers:
            e = layer(e)
        return e

    # ------------------------------------------------------------------------------------------- choices

    @staticmethod
    def _pick(logits, mask, given, deterministic):
        """(choice, its log-probability, entropy / largest possible entropy) among the legal choices."""
        dist = Categorical(logits=logits.masked_fill(~mask, -1e9), validate_args=False)
        choice = given if given is not None else dist.probs.argmax(-1) if deterministic else dist.sample()
        most = mask.sum(-1).clamp(min=2).float().log()
        return choice, dist.log_prob(choice), dist.entropy() / most

    def _where(self, kind: int, e: dict, given, deterministic):
        """The two parameters of an action of this type, for states that all have one."""
        state, each = e["state"], torch.arange(len(e["state"]), device=e["state"].device)
        first, second = (given[:, 0], given[:, 1]) if given is not None else (None, None)
        beside = lambda h, *more: torch.cat([h, *(x.unsqueeze(1).expand(-1, h.shape[1], -1) for x in more)], -1)
        pick = lambda logits, mask, g: self._pick(logits, mask, g, deterministic)
        if kind == REWRITE:
            a, log_a, ent_a = pick(self.rule_head(state), e["rewrite_mask"].any(-1), first)
            b, log_b, ent_b = pick(self.match_head(torch.cat([state, self.rules(a)], -1)), e["rewrite_mask"][each, a], second)
        elif kind == DECOMPOSE_KEY:
            keys = e["keys"]
            a, log_a, ent_a = pick(self.key_head(beside(keys, state)).squeeze(-1), e["key_mask"].any(-1), first)
            b, log_b, ent_b = pick(self.part_head(beside(keys, keys[each, a], state)).squeeze(-1), e["key_mask"][each, a], second)
        elif kind == REORDER:
            ops, places = e["ops"], e["places"]
            a, log_a, ent_a = pick(self.op_head(beside(ops, state)).squeeze(-1), places[..., 0] >= 0, first)
            at = torch.arange(ops.shape[1], device=a.device).expand(len(a), -1)
            away = (at - a.unsqueeze(1)).float()
            legal = (at >= places[each, a, :1]) & (at <= places[each, a, 1:]) & (away != 0)
            n = e["valid_ops"].sum(1, keepdim=True)       # of this program, not of the largest of the batch
            where = torch.stack([away.sign(), away / n], -1)
            b, log_b, ent_b = pick(self.place_head(torch.cat([beside(ops, ops[each, a], state), where], -1)).squeeze(-1), legal, second)
        else:
            logits = self.interval_heads[ACTIONS[kind]](beside(e["intervals"], state)).squeeze(-1)
            a, log_a, ent_a = pick(logits, e["interval_mask"][:, kind - OFFLOAD], first)
            b, log_b, ent_b = torch.zeros_like(a), 0.0, 0.0
        return a, b, log_a + log_b, ent_a + ent_b

    def _act(self, obs: dict, given=None, deterministic=False):
        """(actions, values, log-probabilities, entropies); ``given``: the actions to evaluate."""
        e = self._encode(obs)
        kind, log_prob, entropy = self._pick(self.type_head(e["state"]), e["type_mask"],
                                             None if given is None else given[:, 0], deterministic)
        actions = torch.zeros(len(kind), 3, dtype=torch.long, device=kind.device)
        actions[:, 0] = kind
        for k in range(END):
            at = (kind == k).nonzero().squeeze(-1)
            if len(at):
                a, b, log_k, entropy_k = self._where(k, {x: v[at] for x, v in e.items()},
                                                          None if given is None else given[at, 1:], deterministic)
                actions[at, 1], actions[at, 2] = a, b
                log_prob, entropy = log_prob.index_add(0, at, log_k), entropy.index_add(0, at, entropy_k)
        return actions, self.value_head(e["state"]).squeeze(-1), log_prob, entropy

    # ------------------------------------------------------------------- what stable-baselines3's PPO calls

    def forward(self, obs, deterministic: bool = False):
        actions, values, log_prob, _ = self._act(obs, None, deterministic)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        _, values, log_prob, entropy = self._act(obs, actions.long().view(-1, 3))
        return values, log_prob, entropy

    def predict_values(self, obs):
        return self.value_head(self._encode(obs)["state"]).squeeze(-1)

    def set_training_mode(self, mode: bool):
        self.train(mode)

    def obs_to_tensor(self, observation: dict):
        """(tensors with a batch dimension, whether there was one)."""
        device, batched = next(self.parameters()).device, np.ndim(observation["globals"]) == 2
        obs = {k: torch.as_tensor(np.asarray(v), device=device) for k, v in observation.items()}
        return (obs if batched else {k: v.unsqueeze(0) for k, v in obs.items()}), batched

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = False):
        obs, batched = self.obs_to_tensor(observation)
        with torch.no_grad():
            actions = self.forward(obs, deterministic)[0].cpu().numpy()
        return (actions if batched else actions[0]), state
