"""One agent for the arithmetic programs and the linear layers of networks, within a peak-RAM budget.

    python -m fhe_rl.merged_agent train net --steps 1500000 --programs 8 --layers 56
    python -m fhe_rl.merged_agent test  net.zip

Every step of the training advances both kinds of program: `programs` environments hold an arithmetic program
(env_unified, the dataset and the rules of the main agent) and `layers` hold a linear layer in its plain form (one
rotation per non-zero diagonal). One policy acts on both. It chooses a rule, then where to apply it:

  * the rules of the arithmetic programs, at one of 16 positions;
  * share(b): take the rotation by b out of the terms and merge them (pytrs/rotation_sharing.py);
  * fold(block): add up the blocks of an unused part of the slots (the same file);
  * key(s): create the rotation key of s and compute with it every rotation whose distance is s away from another
    one of the layer; those no longer need a key of their own, which serves for one distance only;
  * END.

The peak RAM of an arithmetic program is that of the program it compiles to, and so is that of a layer
(layer_env.cpp). Its time is counted in modular multiplications for both. The constraint is handled as in
feasibility_first (method D), with one score for both kinds of program:

    within the budget    ln(1 + time at the start / time now)      > 0
    over it              - ln(peak / budget)                       < 0

so that a program within the budget always ranks above one over it. An action's reward is 100 x the change of the
score. The start of a layer needs tens of times the RAM and the time of a good form: the logarithms keep its
rewards on the scale of those of the arithmetic programs.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv
from torch.distributions import Categorical

from . import rotation_agent
from .policy import HierarchicalMaskablePolicy
from .rotation_agent import LONGEST, compile_layers, read_layers, real_networks, training_layers
from .rotation_plan import split
from .unified_memory import MB, WORD, Lattigo
from .utils import mlp

POSITIONS = 16
UNCONSTRAINED = 0.25  # share of the episodes without a budget, as in the training of the main agent
EMBEDDING = 256


# ---------------------------------------------------------------------------------------------- layers

class Context:
    """The encryption parameters a layer runs with, and what they make its operations and objects cost."""

    def __init__(self, slots, q, p, level):
        self.slots, self.q, self.p, self.level = slots, q, p, level
        n, profile = 2 * slots, Lattigo()
        program = self.program([], 0)
        ring = profile.ring(program)
        setup = profile.setup(program, ring)
        unused = (q - 1) * (q + p) * n  # evaluator buffers no key switch writes (profiles/lattigo.yaml)
        fixed = profile.baseline(program, ring) / WORD + sum(setup.values()) - unused + ring.ciphertext(q - 1)
        one = profile.setup(self.program([], 1), ring)
        from .joint_dp import Work
        s = Work.switch_parts(slots.bit_length(), p, level)
        self.sizes = np.array([
            fixed, sum(one.values()) - sum(setup.values()), ring.ciphertext(level), ring.plaintext(), q * (q + p) * n,
            s["intt"] + s["decompose"], s["inner"] + s["mod_down"], 2 * (level + 1),
            2 * ((level + 1) * slots.bit_length() / 2 + level)], np.float64)

    def program(self, terms, keys):
        """As the compiler exports it (chehab-program/1)."""
        return {"format": "chehab-program/1", "backend": "lattigo", "func": "layer", "slot_count": self.slots,
                "params": {"scheme": "ckks", "log_n": self.slots.bit_length(), "log_q": [40] * self.q,
                           "log_p": [50] * self.p, "log_p_boot": [], "log_scale": 40, "bootstrap": False,
                           "ring_type": "standard", "log_slots": -1},
                "rotation_steps": list(range(keys)), "terms": terms}


# The most bits of Q and P for 128-bit security (ckks_params.cpp), by log2 of the ring degree.
SECURE_BITS = {13: 218, 14: 438, 15: 881, 16: 1772}


def context(rng, slots):
    """As the compiler chooses them: a first prime of 55 bits, one of 40 per level, two special ones of 50."""
    most = (SECURE_BITS[slots.bit_length()] - 100 - 55) // 40 + 1
    q = rng.randint(2, max(2, most))
    return Context(slots, q, 2, rng.randint(1, q - 1))


class LayerBatch:
    """`count` layers rewritten side by side (layer_env.cpp). One at a time: a new one replaces the last."""
    lib = None

    def __init__(self, count):
        if LayerBatch.lib is None:
            LayerBatch.lib = compile_layers("layer_env.cpp")
            LayerBatch.lib.set_budget.argtypes = [ctypes.c_int, ctypes.c_double]
        sizes = np.zeros(5, np.int32)
        self.lib.layer_sizes(self.ints(sizes))
        self.shares, self.folds, self.keys, self.width, self.state = map(int, sizes)
        self.choices, self.count = self.shares + self.folds + self.keys, count
        self.lib.create_layers(count)

    ints = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    floats = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    doubles = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

    def reset(self, i, layer, may_fold, ctx, budget=None):
        """budget: MB, None for no limit."""
        diagonals, used, n = layer
        d = np.array(diagonals, np.int32)
        self.lib.reset_layer(int(i), self.ints(d), len(d), used, n, int(may_fold), self.doubles(ctx.sizes))
        self.lib.set_budget(int(i), 0.0 if budget is None else budget * MB / WORD)

    def observe(self):
        f = np.empty((self.count, self.choices, self.width), np.float32)
        mask, state = np.empty((self.count, self.choices), np.float32), np.empty((self.count, self.state), np.float32)
        self.lib.observe_layers(self.count, self.floats(f), self.floats(mask), self.floats(state))
        return f, mask, state

    def step(self, actions):
        reward, a = np.empty(self.count, np.float32), np.array(actions, np.int32)
        self.lib.step_layers(self.count, self.ints(a), self.floats(reward))
        return reward

    def program(self, i):
        counts, costs = np.zeros(6, np.int32), np.zeros(2)
        self.lib.program_now(int(i), self.ints(counts), self.doubles(costs))
        names = ("keys", "rotations", "decompositions", "products", "live", "hoisted")
        return {**dict(zip(names, counts.tolist())), "time": costs[0], "ram": costs[1] * WORD / MB}

    def form(self, i):
        """(block, folds, low, small rotations, big rotations)"""
        fold, sets = np.zeros(3, np.int32), []
        self.lib.fold_of(int(i), self.ints(fold))
        for big in (0, 1):
            v = np.zeros(self.lib.distances(int(i), big, None), np.int32)
            self.lib.distances(int(i), big, self.ints(v))
            sets.append(frozenset(v.tolist()))
        return (*fold.tolist(), *sets)

    def used(self, i, layer):
        """The small and the big rotations that a diagonal needs, 0 included."""
        block, folds, low, small, big = self.form(i)
        small, order = small | {0}, sorted(big, key=lambda g: (abs(g), g))
        pairs = [next((r - g, g) for g in order if r - g in small) for _, r in split(layer[0], block, folds, low).values()]
        return frozenset({0, *(a for a, _ in pairs)}), frozenset({0, *(g for _, g in pairs)})

    def key_steps(self, i):
        """(the keys usable from every rotation: chosen, or of the fold; those that only make their own rotation)"""
        out = []
        for own in (0, 1):
            keys = np.zeros(self.lib.keys_now(int(i), own, None), np.int32)
            self.lib.keys_now(int(i), own, self.ints(keys))
            out.append(set(keys.tolist()))
        return out


def simple_methods(batch, jobs):
    """For each (layer, may_fold, context): the programs of two simple methods, both starting with the action that
    removes the most rotations until none does; then (first) every rotation keeps its own key, or (second) the
    key that saves the most keys is chosen until none does. The budgets of the training lie between their peaks."""
    out = []
    for start in range(0, len(jobs), batch.count):
        some = jobs[start:start + batch.count]
        for i, job in enumerate(some):
            batch.reset(i, *job)
        ends = []
        for column, first, last in ((7, 0, batch.shares + batch.folds), (19, batch.shares + batch.folds, batch.choices)):
            going = np.arange(batch.count) < len(some)
            for _ in range(LONGEST):
                f, mask, _ = batch.observe()
                gain = np.where(mask[:, first:last] > 0, -f[:, first:last, column], 0.0)
                a = gain.argmax(1)
                going &= gain[np.arange(batch.count), a] > 1e-6
                if not going.any():
                    break
                batch.step(np.where(going, a + first, -1))
            ends.append([batch.program(i) for i in range(len(some))])
        out += list(zip(*ends))
    return out


class TrainingLayers:
    """Random layers, half of them allowed to fold, each with its encryption parameters and its range of budgets."""

    def __init__(self, count, seed, batch):
        rng = random.Random(seed)
        self.jobs = [(layer, rng.random() < 0.5, context(rng, layer[2])) for layer in training_layers(count, seed)]
        rng.shuffle(self.jobs)
        ends = simple_methods(batch, self.jobs)
        self.peaks = [tuple(sorted(p["ram"] for p in pair)) for pair in ends]
        self.own_time = [own["time"] for own, _ in ends]

    def draw(self, rng):
        i = rng.randrange(len(self.jobs))
        low, high = self.peaks[i]
        budget = None if rng.random() < UNCONSTRAINED else float(np.exp(rng.uniform(np.log(low), np.log(high))))
        return self.jobs[i], budget, self.own_time[i]


# --------------------------------------------------------------------------- both kinds of program together

def arithmetic_env(rank, seed, programs):
    """An environment of the main agent with the score of this module (made in its own process)."""
    def make():
        os.environ.update(FHE_RL_EXEC_COST="compiled", FHE_RL_NO_REVISIT="1")
        torch.set_num_threads(1)
        from .env_unified import fheEnvUnified
        from .utils import load_embeddings_from_config, load_expressions

        class Programs(fheEnvUnified):
            def feasibility_score(self):
                if not self._unconstrained() and self.curr_constraint > self.budget:
                    return -float(np.log(self.curr_constraint / self.budget))
                return float(np.log(1 + self.initial_ops / max(self.curr_ops, 1e-9)))

        env = Programs(rules(), load_expressions(programs), POSITIONS, load_embeddings_from_config(embedder_type="gnn")[0],
                       constraint_method="feasibility_first", constraint_metric="mem", verbose=False,
                       pref_list=[[1.0, 0.0]], env_idx=rank, program_order="random", unconstrained_share=UNCONSTRAINED)
        env.reset(seed=seed + rank)
        return env
    return make


def rules():
    from .utils import create_rules
    here = os.path.dirname(rotation_agent.HERE)
    found = create_rules(os.path.join(here, "rules.txt"), os.path.join(here, "rotations_rules.txt"), rules_subset="all")
    found["END"] = None
    return found


class Both(VecEnv):
    """`programs` arithmetic programs (one process each) and `layers` layers (one batch), as one VecEnv."""

    def __init__(self, programs, layers, seed, dataset, count):
        self.arithmetic = SubprocVecEnv([arithmetic_env(i, seed, dataset) for i in range(programs)], "spawn") if programs else None
        self.batch, self.rng = LayerBatch(layers), random.Random(seed)
        self.data = TrainingLayers(count, seed, self.batch)
        self.programs, self.names = programs, list(rules())
        self.end, self.sites = self.names.index("END") * POSITIONS, len(self.names) * POSITIONS
        self.age, self.goal = np.zeros(layers, int), [None] * layers  # the budget and the time of the simple method
        box = lambda *shape: spaces.Box(-np.inf, np.inf, shape, np.float32)  # noqa: E731
        super().__init__(programs + layers, spaces.Dict({
            "observation": box(EMBEDDING), "budget_condition": box(2), "noise_ratio": box(1),
            "action_mask": box(self.sites + self.batch.choices),
            "choices": box(self.batch.choices, self.batch.width), "layer": box(self.batch.state)}),
            spaces.Discrete(self.sites + self.batch.choices))

    def start(self, i):
        job, budget, own_time = self.data.draw(self.rng)
        self.goal[i] = budget or float("inf"), own_time
        self.batch.reset(i, *job, budget)
        self.age[i] = 0

    def together(self, arithmetic):
        out = {k: np.zeros((self.num_envs, *s.shape), np.float32) for k, s in self.observation_space.spaces.items()}
        p = self.programs
        if arithmetic is not None:
            for k in ("observation", "budget_condition", "noise_ratio"):
                out[k][:p] = arithmetic[k]
            out["action_mask"][:p, :self.sites] = arithmetic["action_mask"]
        out["choices"][p:], out["action_mask"][p:, self.sites:], out["layer"][p:] = self.batch.observe()
        out["action_mask"][p:, self.end] = 1
        return out

    def reset(self):
        for i in range(self.batch.count):
            self.start(i)
        return self.together(self.arithmetic.reset() if self.arithmetic else None)

    def step_async(self, actions):
        self.actions = np.asarray(actions)
        if self.arithmetic:
            self.arithmetic.step_async(self.actions[:self.programs])

    def step_wait(self):
        a = self.actions[self.programs:]
        reward = 100 * self.batch.step(np.where(a >= self.sites, a - self.sites, -1))  # layers first: they do not wait
        self.age += 1
        done = (a < self.sites) | (self.age >= LONGEST)
        infos = [{} for _ in a]
        for i in np.nonzero(done)[0]:
            p, (budget, own_time) = self.batch.program(i), self.goal[i]
            infos[i] = {"layer_end": (p["ram"] <= budget * (1 + 1e-9), p["time"] / own_time)}
            self.start(i)
        obs = None
        if self.arithmetic:
            obs, r, d, i = self.arithmetic.step_wait()
            reward, done, infos = np.concatenate([r, reward]), np.concatenate([d, done]), [*i, *infos]
        return self.together(obs), reward.astype(np.float32), done, infos

    def close(self):
        if self.arithmetic:
            self.arithmetic.close()

    def get_attr(self, name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, name, value, indices=None):
        raise NotImplementedError

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper, indices=None):
        return [False] * self.num_envs


class MergedPolicy(HierarchicalMaskablePolicy):
    """The rule-then-position policy of the main agent, with three more rules: share, fold and key. Their positions
    are the choices the layer offers, any number of them, each scored from its own features and from a summary of
    the layer. The summary also joins the embedding of the arithmetic part, so that the rule and the value are
    decided by the same networks for both kinds of program."""

    def __init__(self, observation_space, action_space, lr_schedule, sizes=(80, 16, 24), width=96, **kwargs):
        plain = spaces.Dict({k: s for k, s in observation_space.spaces.items() if k not in ("choices", "layer")})
        super().__init__(plain, action_space, lr_schedule, budget_encoding="film", **kwargs)
        self.kinds = self.rule_dim + len(sizes)
        self.sites = self.rule_dim * self.max_positions
        features, state = observation_space["choices"].shape[1], observation_space["layer"].shape[0]
        self.register_buffer("kind_of", torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)))
        relu = lambda i, o: nn.Sequential(nn.Linear(i, o), nn.ReLU())  # noqa: E731
        self.each = nn.Sequential(relu(features, width), relu(width, width))
        self.all = nn.Sequential(relu(2 * width + state, width), relu(width, width))
        self.score = nn.Sequential(relu(2 * width, width), nn.Linear(width, 1))
        inside = self.encoder.features_dim + width
        self.rule_head = mlp(inside, [128, 128], self.kinds, layernorm=True)
        self.pos_head = mlp(inside + self.kinds, [128, 128], self.max_positions, layernorm=True)
        self.value_net = mlp(inside, [256, 128, 64], 1, layernorm=True)
        self.optimizer = torch.optim.Adam(self.parameters(), lr_schedule(1), eps=1e-5)

    def look(self, obs):
        """(what the rule and the value are decided from, the features and the mask of the layer's choices)"""
        mask = obs["action_mask"][:, self.sites:]
        is_layer = (obs["layer"].abs().sum(1, keepdim=True) > 0).float()
        x, m = self.on(self.each, mask > 0, obs["choices"]), mask[..., None]
        pooled = torch.cat([(x * m).sum(1) / m.sum(1).clamp(min=1), (x * m).amax(1), obs["layer"]], 1)
        summary = self.all(pooled) * is_layer
        return torch.cat([self.encoder(obs), summary], 1), x, summary, mask > 0

    @staticmethod
    def on(network, mask, *inputs):
        """The network on the choices of the mask only, zero elsewhere. An input without choices is the layer's."""
        row, choice = mask.nonzero(as_tuple=True)
        found = network(torch.cat([x[row, choice] if x.dim() == 3 else x[row] for x in inputs], 1))
        return torch.zeros(*mask.shape, found.shape[1], dtype=found.dtype).index_put((row, choice), found)

    def decide(self, obs, actions=None, deterministic=False):
        enc, x, summary, choices = self.look(obs)
        rows, low = torch.arange(len(enc), device=enc.device), torch.finfo(torch.float32).min
        sites = obs["action_mask"][:, :self.sites].bool().view(len(enc), self.rule_dim, self.max_positions)
        kinds = torch.stack([(choices & (self.kind_of == k)).any(1) for k in range(self.kinds - self.rule_dim)], 1)
        rule_dist = Categorical(logits=self.rule_head(enc).masked_fill(~torch.cat([sites.any(2), kinds], 1), low))
        if actions is None:
            rule = rule_dist.probs.argmax(1) if deterministic else rule_dist.sample()
        else:
            actions = actions.long().flatten()
            offset = (actions - self.sites).clamp(min=0)
            rule = torch.where(actions < self.sites, actions // self.max_positions, self.rule_dim + self.kind_of[offset])
        on_layer = rule >= self.rule_dim
        # One row of positions for both: a program's 16 sites, then the layer's choices of the chosen kind.
        one_hot = nn.functional.one_hot(rule, self.kinds).float()
        at = self.pos_head(torch.cat([enc, one_hot], 1))
        open_sites = sites[rows, rule.clamp(max=self.rule_dim - 1)] & ~on_layer[:, None]
        open_choices = choices & (self.kind_of == (rule - self.rule_dim)[:, None])
        scores = self.on(self.score, open_choices, x, summary)[..., 0]
        where = Categorical(logits=torch.cat([at, scores], 1).masked_fill(~torch.cat([open_sites, open_choices], 1), low))
        if actions is None:
            position = where.probs.argmax(1) if deterministic else where.sample()
            actions = torch.where(on_layer, self.sites + position - self.max_positions, rule * self.max_positions + position)
        else:
            position = torch.where(on_layer, actions - self.sites + self.max_positions, actions % self.max_positions)
        return actions, self.value_net(enc)[:, 0], rule_dist.log_prob(rule) + where.log_prob(position), rule_dist.entropy() + where.entropy()

    def forward(self, obs, deterministic=False):
        return self.decide(obs, deterministic=deterministic)[:3]

    def evaluate_actions(self, obs, actions):
        return self.decide(obs, actions)[1:]

    def predict_values(self, obs):
        return self.value_net(self.look(obs)[0])[:, 0]


# ---------------------------------------------------------------------------------------- training and test

def greedy(policy, batch, sites, end, jobs, budgets):
    """The programs the policy ends with, always taking its best action."""
    n = batch.count
    for i, (job, budget) in enumerate(zip(jobs, budgets, strict=True)):
        batch.reset(i, *job, budget)
    going = np.ones(n, bool)
    for _ in range(LONGEST):
        f, mask, state = batch.observe()
        obs = {"observation": np.zeros((n, EMBEDDING)), "budget_condition": np.zeros((n, 2)), "noise_ratio": np.zeros((n, 1)),
               "choices": f, "layer": state, "action_mask": np.concatenate([np.zeros((n, sites)), mask], 1)}
        obs["action_mask"][:, end] = 1
        with torch.no_grad():
            a = policy({k: torch.as_tensor(v, dtype=torch.float32) for k, v in obs.items()}, deterministic=True)[0].numpy()
        going &= a >= sites
        if not going.any():
            break
        batch.step(np.where(going, a - sites, -1))
    return [batch.program(i) for i in range(n)]


class Report(BaseCallback):
    """Every rollout, for each kind of program: the share of the episodes that end within their budget, and their time
    relative to the start (programs) or to the simple method without a budget (layers). Saves the model."""

    def __init__(self, path):
        super().__init__()
        self.path, self.t0 = path, time.time()

    def _on_training_start(self):
        env = self.training_env
        self.ends, self.returns, self.sums = ([], []), ([], []), np.zeros(env.num_envs)

    def _on_step(self):
        p = self.training_env.programs
        self.sums += self.locals["rewards"]
        for i in np.nonzero(self.locals["dones"])[0]:
            kind, info = int(i >= p), self.locals["infos"][i]
            self.returns[kind].append(self.sums[i])
            self.sums[i] = 0
            self.ends[kind].append(info["layer_end"] if kind else (info["is_compliant"], info["c_exec"] / max(info["initial_ops"], 1e-9)))
        return True

    def _on_rollout_end(self):
        text = f"step {self.num_timesteps:>11,} {(time.time() - self.t0) / 60:7.1f} min"
        for name, returns, ends in zip(("programs", "layers"), self.returns, self.ends):
            if returns:
                text += f" | {name}: {len(returns)} episodes, return {np.mean(returns):.1f}"
                text += f", within budget {100 * np.mean([e[0] for e in ends]):.1f}%, time x {np.exp(np.mean(np.log([e[1] for e in ends]))):.3f}"
        print(text, flush=True)
        self.returns, self.ends = ([], []), ([], [])
        self.model.save(self.path)


def train(args):
    env = Both(args.programs, args.layers, args.seed, args.dataset, args.training_layers)
    print(f"{args.programs} arithmetic programs and {args.layers} layers at a time | {len(env.names)} rules and share, "
          f"fold, key | {len(env.data.jobs)} training layers", flush=True)
    model = PPO(MergedPolicy, env, learning_rate=1e-4, n_steps=args.rollout, 
                batch_size=256 * env.num_envs // args.programs if args.programs else 2048, gamma=0.99, gae_lambda=0.98, n_epochs=args.epochs, clip_range=0.1, ent_coef=0.01, seed=args.seed, device="cpu",
                policy_kwargs=dict(rule_dim=len(env.names), max_positions=POSITIONS,
                                   sizes=(env.batch.shares, env.batch.folds, env.batch.keys)))
    model.learn(args.steps * env.num_envs // max(1, args.programs or env.num_envs), callback=Report(args.model))
    model.save(args.model)
    env.close()


def load(path):
    return PPO.load(path, device="cpu").policy


def test(policy, seed=1):
    """The policy on the layers of the real networks, which are not in its training: the rotations it needs without a
    budget, then its time within three budgets against the simple method that fits in the same budget. Each layer has
    encryption parameters drawn as in the training."""
    policy.set_training_mode(False)
    names = list(rules())
    rng = random.Random(seed)
    print(f"{'network':<10}{'layers':>7}{'rotations: simple':>19}{'agent':>7}"
          f"   budget: agent within it, its time / the time of the simple method that fits", flush=True)
    for name, (layers, fold) in real_networks().items():
        jobs = [(layer, fold == "all" or i == len(layers) - 1, context(rng, layer[2])) for i, layer in enumerate(layers)]
        batch = LayerBatch(len(jobs))
        simple = simple_methods(batch, jobs)
        run = lambda budgets: greedy(policy, batch, len(names) * POSITIONS, names.index("END") * POSITIONS, jobs, budgets)  # noqa: E731
        text = f"{name:<10}{len(jobs):>7}{sum(own['rotations'] for own, _ in simple):>19}{sum(p['rotations'] for p in run([None] * len(jobs))):>7}   "
        for label, budgets, fits in (("own keys", [own["ram"] for own, _ in simple], 0),
                                     ("between", [(own["ram"] * few["ram"]) ** 0.5 for own, few in simple], 1),
                                     ("few keys", [few["ram"] for _, few in simple], 1)):
            found = run(budgets)
            within = [p["ram"] <= b * (1 + 1e-9) for p, b in zip(found, budgets)]
            ratio = [np.log(p["time"] / s[fits]["time"]) for p, s, ok in zip(found, simple, within) if ok]
            text += f"{label}: {sum(within)}/{len(jobs)}, {np.exp(np.mean(ratio)) if ratio else float('nan'):.3f}   "
        print(text, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("model")
    p.add_argument("--steps", type=int, default=1_500_000, help="actions on arithmetic programs (on layers, without any)")
    p.add_argument("--programs", type=int, default=8)
    p.add_argument("--layers", type=int, default=56)
    p.add_argument("--rollout", type=int, default=2048, help="steps of each environment between two updates")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dataset", default=os.path.join(rotation_agent.HERE, "datasets", "final_llm_dataset.txt"))
    p.add_argument("--training_layers", type=int, default=20_000)
    p = sub.add_parser("test")
    p.add_argument("model")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())))
    train(args) if args.command == "train" else test(load(args.model))


if __name__ == "__main__":
    main()
