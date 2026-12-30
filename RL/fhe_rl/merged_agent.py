"""One agent for the arithmetic programs and the linear layers of networks, within a peak-RAM budget.

    python -m fhe_rl.merged_agent train net --steps 1500000 --programs 8 --networks 56
    python -m fhe_rl.merged_agent test  net.zip
    python -m fhe_rl.merged_agent plan  net.zip layers.txt plan.txt --network lola --budget 200

Every step of the training advances both kinds of program: `programs` environments hold an arithmetic program
(env_unified, the dataset and the rules of the main agent) and `networks` hold the linear layers of a network, in their
plain form (one rotation per non-zero diagonal). One policy acts on both. It chooses a rule, then where to apply it:

  * the rules of the arithmetic programs, at one of 16 positions;
  * share(b): take the rotation by b out of the terms and merge them (pytrs/rotation_sharing.py);
  * fold(block): add up the blocks of an unused part of the slots (the same file);
  * key(s): create the rotation key of s and compute with it, in every layer of the network, the rotations whose distance
    is s away from another one of their layer; those no longer need a key of their own. A distance that still has a
    key in one layer uses it in the others;
  * split(b): compute an activation, a polynomial, from the powers below b of its input (Paterson and Stockmeyer): fewer
    products of ciphertexts or fewer levels, hence fewer bootstraps;
  * END: the arithmetic program is final; on a network, go to the next layer or activation, and after the last one back to the
    first. The network is final once the agent has gone through all of them without changing any.

A network has one budget for its whole program, activations and bootstrapping included, and its layers
share their rotation keys: a key that one layer creates serves the others.

The peak RAM of an arithmetic program is that of the program it compiles to, and so is that of the layers
(layer_env.cpp). Its time is counted in modular multiplications for both, bootstraps included. The constraint is handled as in
feasibility_first (method D), with one score for both kinds of program:

    within the budget    ln(1 + time at the start / time now)      > 0
    over it              - ln(peak / budget)                       < 0

so that a program within the budget always ranks above one over it. An action's reward is 100 x the change of the
score. The start of a layer needs several times the RAM and the time of a good form: the logarithms keep its
rewards on the scale of those of the arithmetic programs. RL/MERGED_AGENT.md describes the rules and the data.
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

from . import network_steps, rotation_agent
from .exec_cost import work as modular_operations
from .joint_dp import Work
from .network_steps import LINEAR, POLYNOMIAL, SQUARING, SUM, Steps
from .policy import HierarchicalMaskablePolicy
from .rotation_agent import LONGEST, compile_layers, convolution_diagonals, read_layers, real_networks, slot
from .rotation_plan import layer_lines, signed, split
from .unified_memory import MB, WORD, Lattigo
from .utils import mlp

POSITIONS = 16
UNCONSTRAINED = 0.25  # share of the episodes without a budget, as in the training of the main agent
EMBEDDING = 256


# ---------------------------------------------------------------------------------------------- layers

class Context:
    """The encryption parameters a network runs with, and what they make its operations and objects cost."""

    def __init__(self, slots, q, p, bootstraps=False):
        self.slots, self.q, self.p, self.bootstraps = slots, q, p, bootstraps
        n, profile = 2 * slots, Lattigo()
        program = self.program([], 0)
        ring = profile.ring(program)
        setup = profile.setup(program, ring)
        unused = (q - 1) * (q + p) * n  # evaluator buffers no key switch writes (profiles/lattigo.yaml)
        fixed = profile.baseline(program, ring) / WORD + sum(setup.values()) - unused + ring.ciphertext(q - 1)
        one = profile.setup(self.program([], 1), ring)
        work = modular_operations(slots.bit_length(), p, q - 1).by_level
        parts = [Work.switch_parts(slots.bit_length(), p, level) for level in range(q)]
        self.sizes = np.array([
            fixed, sum(one.values()) - sum(setup.values()), ring.ciphertext(q - 1), ring.plaintext(), q * (q + p) * n,
            *(network_steps.bootstrapping() if bootstraps else [0] * 5),
            *(s["intt"] + s["decompose"] for s in parts), *(s["inner"] + s["mod_down"] for s in parts),
            *work["mul_plain"], *work["rescale"], *work["mul"], *work["square"], *work["add"]], np.float64)

    def program(self, terms, keys):
        """As the compiler exports it (chehab-program/1)."""
        return {"format": "chehab-program/1", "backend": "lattigo", "func": "layer", "slot_count": self.slots,
                "params": {"scheme": "ckks", "log_n": self.slots.bit_length(), "log_q": [40] * self.q,
                           "log_p": [50] * self.p, "log_p_boot": [], "log_scale": 40, "bootstrap": False,
                           "ring_type": "standard", "log_slots": -1},
                "rotation_steps": list(range(keys)), "terms": terms}


# The most bits of Q and P for 128-bit security (ckks_params.cpp), by log2 of the ring degree.
SECURE_BITS = {13: 218, 14: 438, 15: 881, 16: 1772}


def most_primes(slots, p):
    """Of Q, with p special ones of 60 bits, a first one of 55 bits and one of 40 per level."""
    return (SECURE_BITS[slots.bit_length()] - 60 * p - 55) // 40 + 1


# Of the compiled networks (get_orion_ckks_params, dnn_tensor_benchmarks.cpp): the primes of Q and of P.
REAL_PRIMES = {"lola": (6, 2), "mlp": (6, 2), "lenet": (8, 2), "resnet20_silu": (11, 3), "resnet20_relu": (11, 3)}
SLOTS = {name: rotation_agent.NETWORKS[name.split("_")[0]][0] for name in REAL_PRIMES}


class Network:
    """layers: (diagonals, output slots used, slots) of each; folds: whether each may fold; steps: network_steps.Steps."""

    def __init__(self, layers, folds, steps, context):
        self.layers, self.folds, self.context, self.polynomials = layers, folds, context, steps.polynomials
        self.steps = []
        for kind, a, b, c in steps.steps:
            if kind == POLYNOMIAL:  # the slots it covers: those of the layer before
                at = a
                while at >= 0 and steps.steps[at][0] != LINEAR:
                    at = steps.steps[at][1]
                c = layers[steps.steps[at][2]][1] if at >= 0 else 0
            self.steps.append((kind, a, b, c))

    def __len__(self):
        """The number of places the agent visits."""
        return len(self.layers) + len(self.polynomials)


class Networks:
    """`count` networks rewritten side by side (layer_env.cpp). One at a time: a new one replaces the last."""
    lib = None

    def __init__(self, count):
        if Networks.lib is None:
            Networks.lib = compile_layers("layer_env.cpp")
        sizes = np.zeros(6, np.int32)
        self.lib.network_sizes(self.ints(sizes))
        self.shares, self.folds, self.keys, self.splits, self.width, self.state = map(int, sizes)
        self.choices, self.count = self.shares + self.folds + self.keys + self.splits, count
        self.networks = [None] * count
        self.next = self.choices  # the action that goes to the next layer or activation
        self.lib.create_networks(count)

    ints = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    floats = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    doubles = staticmethod(lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

    def reset(self, i, network, budget=None):
        """budget: MB, None for no limit."""
        self.networks[i] = network
        about = np.array([(len(d), used, fold) for (d, used, _), fold in zip(network.layers, network.folds, strict=True)], np.int32)
        diagonals = np.concatenate([np.array(layer[0], np.int32) for layer in network.layers])
        steps, lengths = np.array(network.steps, np.int32), np.array([len(p) for p in network.polynomials] or [0], np.int32)
        coefficients = np.array([v for p in network.polynomials for v in p] or [0.0], np.float64)
        self.lib.reset_network(int(i), len(network.layers), self.ints(about), self.ints(diagonals), network.context.slots, len(steps),
                               self.ints(steps), len(network.polynomials), self.ints(lengths), self.doubles(coefficients),
                               network.context.q - 1, self.doubles(network.context.sizes),
                               ctypes.c_double(0.0 if budget is None else budget * MB / WORD))

    def observe(self):
        f = np.empty((self.count, self.choices, self.width), np.float32)
        mask, state = np.empty((self.count, self.choices), np.float32), np.empty((self.count, self.state), np.float32)
        self.lib.observe_networks(self.count, self.floats(f), self.floats(mask), self.floats(state))
        return f, mask, state

    def step(self, actions):
        """(rewards, whether each network is final). -1 does nothing."""
        reward, done, a = np.empty(self.count, np.float32), np.empty(self.count, np.int32), np.array(actions, np.int32)
        self.lib.step_networks(self.count, self.ints(a), self.floats(reward), self.ints(done))
        return reward, done > 0

    def program(self, i):
        counts, costs = np.zeros(8, np.int32), np.zeros(3)
        splits, levels = np.zeros(max(1, len(self.networks[i].polynomials)), np.int32), np.zeros(len(self.networks[i].layers), np.int32)
        self.lib.network_now(int(i), self.ints(counts), self.doubles(costs), self.ints(splits), self.ints(levels))
        names = "keys", "rotations", "decompositions", "products", "bootstraps", "multiplications", "constants", "additions"
        return {**dict(zip(names, counts.tolist())), "time": costs[0], "ram": costs[1] * WORD / MB, "outside": costs[2],
                "splits": splits.tolist()[:len(self.networks[i].polynomials)], "levels": levels.tolist()}

    def form(self, i, j, layer):
        """Layer j of network i as rotation_plan.layer_lines takes it, without the rotations no diagonal needs: its form,
        the chosen keys, usable from every rotation, and the other keys, which only make the rotation by their distance."""
        fold, lists = np.zeros(3, np.int32), []
        for what in range(4):
            v = np.zeros(self.lib.layer_now(int(i), j, what, self.ints(fold), None), np.int32)
            self.lib.layer_now(int(i), j, what, None, self.ints(v))
            lists.append(frozenset(v.tolist()))
        block, folds, low = fold.tolist()
        small, order = lists[0] | {0}, sorted(lists[1], key=lambda g: (abs(g), g))
        pairs = [next((r - g, g) for g in order if r - g in small) for _, r in split(layer[0], block, folds, low).values()]
        return (0, block, folds, low, frozenset({0, *(a for a, _ in pairs)}), frozenset({0, *(g for _, g in pairs)})), lists[2], lists[3]


def simple_methods(networks, count=64, batches=None):
    """For each network: the programs of two simple methods. On every layer both take the action that removes the most
    rotations until none does; then (first) every distance keeps its own key, or (second) the key that saves the
    network the most keys is chosen until none does. The activations stay split as the compiler does. The budgets of the training lie between their peaks. `batches`, a list, receives
    the network of the second method (for a single one)."""
    out, order = [None] * len(networks), sorted(range(len(networks)), key=lambda i: len(networks[i]))
    for start in range(0, len(order), count):
        some = order[start:start + count]
        batch, ends = Networks(len(some)), []
        for i, which in enumerate(some):
            batch.reset(i, networks[which])
        layers = batch.shares + batch.folds
        for column, first, last in ((7, 0, layers), (19, layers, layers + batch.keys)):
            going = np.ones(len(some), bool)
            for i in range(len(some)):
                batch.lib.again(i)
            while going.any():
                f, mask, _ = batch.observe()
                gain = np.where(mask[:, first:last] > 0, -f[:, first:last, column], 0.0)
                a = np.where(gain.max(1) > 1e-6, gain.argmax(1) + first, batch.next)
                going &= ~batch.step(np.where(going, a, -1))[1]
            ends.append([batch.program(i) for i in range(len(some))])
        if batches is not None:
            batches.append(batch)
        for which, pair in zip(some, zip(*ends)):
            out[which] = pair
    return out


CHANNELS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]


def pooling_diagonals(n, image, gap, kernel, channels):
    """Average pooling: each channel by itself."""
    width = image * gap
    return {signed((slot(c, gap, width) - slot(c, gap * kernel, width) + (y * width + x) * gap) % n, n)
            for c in range(channels) for y in range(kernel) for x in range(kernel)}


def used_slots(image, gap, channels):
    """The end of the last slot that holds a value."""
    width = image * gap
    return max(slot(c, gap, width) for c in range(channels)) + (image - 1) * gap * (width + 1) + 1


def random_activation(rng, net):
    """The activation of a network that bootstraps: a function that writes it. Either a polynomial like Orion's SiLU, with other
    coefficients each time, of degree 3 to 127; or one like its ReLU, the product by 1 to 3 composed polynomials of degree 3 to 31,
    the same each time. The degrees are log-uniform, drawn once per network."""
    draw = lambda most: [rng.uniform(0.1, 1) for _ in range(int(2 ** rng.uniform(2, most)))]  # noqa: E731
    if rng.random() < 0.5:
        length = len(draw(7.01))
        return lambda x: net.silu(x, [rng.uniform(0.1, 1) for _ in range(min(length, 128))])
    sign = [draw(5) for _ in range(rng.randint(1, 3))]
    return lambda x: net.relu(x, sign)


def random_network(rng, bootstraps, smallest=2, largest=2000):
    """The layers and the steps of a random network, and its encryption parameters. It has 1 to 24 linear layers, log-uniform,
    or fewer if it does not bootstrap and has no level left. A quarter of the networks are fully connected. The others chain
    convolutions, repeated half of the time, and poolings, then, if they have several layers, a full matrix (after a pooling of the
    whole image if it would have too many inputs). A third of these have shortcuts (ResNet), a third depthwise convolutions
    (MobileNet). An activation follows each layer but the last, the poolings and those that a shortcut is added to: then it
    follows the sum. A layer that cannot exist, does not fit in one ciphertext or has too few or too many diagonals is drawn again."""
    n, count = 1 << (15 if bootstraps else rng.randint(12, 15)), round(2 ** rng.uniform(0, np.log2(24)))
    p = 3 if bootstraps else rng.choice([p for p in (2, 3) if most_primes(n, p) >= 2])
    if not bootstraps:  # a layer and a square take a level each
        count = min(count, most_primes(n, p) // 2)
    out, net, x = [], Steps(), -1
    activate = random_activation(rng, net) if bootstraps else lambda x: net.add(SQUARING, x)

    def layer(diagonals, used):
        fits = smallest <= len(diagonals) <= largest and used <= n
        return (tuple(sorted(diagonals)), used, n) if fits else None

    def add(*layers, wire=None):
        """All of them, or none if one is impossible; `wire` writes their steps (default: each followed by an activation)."""
        nonlocal x
        if any(new is None for new in layers):
            return False
        out.extend(layers)
        if wire:
            x = wire(x)
        else:
            for _ in layers:
                x = net.linear(x)
                if len(out) < count:
                    x = activate(x)
        return True

    def block(x):
        """Two convolutions and a shortcut, itself a convolution if there are three layers."""
        y = net.linear(activate(net.linear(x)))
        return activate(net.add(SUM, y, net.linear(x) if changes else x))

    def finish():
        levels = 0
        depth = [0] * len(net.steps)
        for i, (kind, a, b, _) in enumerate(net.steps):
            depth[i] = max(depth[a] if a >= 0 else 0, depth[b] if kind == SUM else 0) + (kind in (LINEAR, SQUARING))
            levels = max(levels, depth[i])
        return out, net, Context(n, len(network_steps.BOOTSTRAPPING["log_q"]) if bootstraps else levels + 1, p, bootstraps)

    changes = False
    if rng.random() < 0.25:
        columns = int(2 ** rng.uniform(2, 10))  # with fewer than `largest` diagonals for some number of rows
        while len(out) < count:
            rows = int(2 ** rng.uniform(2, 10))
            if rows + columns <= n and add(layer(range(1 - rows, columns), rows)):
                columns = rows
        return finish()
    image, channels, gap, again = 0, 0, 1, None
    kind = rng.choice(["plain", "shortcuts", "depthwise"])
    while not image or used_slots(image, gap, channels) > n:
        image, channels = rng.choice([4, 7, 8, 14, 16, 28, 32, 56, 64]), rng.choice([1, 3])

    def pool(kernel):
        nonlocal image, gap, again
        if image % kernel or not add(layer(pooling_diagonals(n, image, gap, kernel, channels), used_slots(image // kernel, gap * kernel, channels)),
                                     wire=lambda x: net.linear(x, False)):
            return
        image, gap, again = image // kernel, gap * kernel, None

    def convolution(image, gap, kernel, stride, inputs, outputs, depthwise=False):
        if image % stride or image < kernel or used_slots(image // stride, gap * stride, outputs) > n:
            return None
        return layer(convolution_diagonals(n, image, gap, kernel, stride, inputs, outputs, kernel // 2, depthwise),
                     used_slots(image // stride, gap * stride, outputs))

    while len(out) < max(1, count - 1):
        room = max(1, count - 1) - len(out)
        if again and rng.random() < 0.5:
            if kind == "shortcuts" and room >= 2:
                changes = False
                add(again, again, wire=block)
            else:
                add(again)
        elif out and image > 1 and rng.random() < 0.15:
            pool(rng.choice([2, image]))
        else:
            kernel, stride, outputs = rng.choice([1, 3, 3, 3, 5, 5, 7]), rng.choice([1, 1, 2]), rng.choice(CHANNELS)
            after = image // stride, gap * stride
            if kind == "depthwise" and out and room >= 2 and image >= 3:  # each channel by itself, then 1 x 1
                kernel = max(kernel, 3)
                if not add(convolution(image, gap, kernel, stride, channels, channels, True), convolution(*after, 1, 1, channels, outputs)):
                    continue
                again = None
            elif kind == "shortcuts" and out and room >= 3 and (stride > 1 or outputs != channels):  # the block that changes the size
                changes, same = True, convolution(*after, kernel, 1, outputs, outputs)
                if not add(convolution(image, gap, kernel, stride, channels, outputs), same, convolution(image, gap, 1, stride, channels, outputs),
                           wire=block):
                    continue
                again = same
            else:
                if not add(convolution(image, gap, kernel, stride, channels, outputs)):
                    continue
                again = out[-1] if stride == 1 and channels == outputs else None
            (image, gap), channels = after, outputs
    if count > 1:
        if channels * image * image > largest // 2:
            pool(image)
        width = image * gap
        pixels = np.add.outer(np.arange(image) * width, np.arange(image)) * gap
        inputs = np.unique(np.add.outer(slot(np.arange(channels), gap, width), pixels))
        for _ in range(100):
            rows = int(2 ** rng.uniform(1, 10))
            if len(inputs) + rows <= largest and inputs[-1] + rows <= n and \
                    add(layer(np.unique(np.subtract.outer(inputs, np.arange(rows))).tolist(), rows)):
                break
    return finish()


def random_networks(count, seed):
    """Random networks without any layer of the real ones. Half of them bootstrap: they may fold in their last layer only, the
    others in every layer."""
    rng, real, out = random.Random(seed), {layer[0] for layers, _ in real_networks().values() for layer in layers}, []
    while len(out) < count:
        bootstraps = rng.random() < 0.5
        layers, steps, context = random_network(rng, bootstraps)
        if not any(layer[0] in real for layer in layers):
            out.append(Network(layers, [not bootstraps or i == len(layers) - 1 for i in range(len(layers))], steps, context))
    return out


def network_of(layers, name, steps=None):
    """These layers with the encryption parameters and the other steps of a real network."""
    q, p = REAL_PRIMES[name]
    bootstraps = name.startswith("resnet")
    return Network(layers, [not bootstraps or i == len(layers) - 1 for i in range(len(layers))], steps or network_steps.stored(name),
                   Context(layers[0][2], q, p, bootstraps))


def real_network(name):
    return network_of(real_networks()[name.split("_")[0]][0], name)


class TrainingNetworks:
    def __init__(self, count, seed):
        self.networks = random_networks(count, seed)
        ends = simple_methods(self.networks)
        self.peaks = [tuple(sorted(p["ram"] for p in pair)) for pair in ends]
        self.own_time = [own["time"] for own, _ in ends]

    def draw(self, rng):
        i = rng.randrange(len(self.networks))
        low, high = self.peaks[i]
        budget = None if rng.random() < UNCONSTRAINED else float(np.exp(rng.uniform(np.log(low), np.log(high))))
        return self.networks[i], budget, self.own_time[i]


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
    """`programs` arithmetic programs (one process each) and `networks` networks (one batch), as one VecEnv."""

    def __init__(self, programs, networks, seed, dataset, count):
        self.arithmetic = SubprocVecEnv([arithmetic_env(i, seed, dataset) for i in range(programs)], "spawn") if programs else None
        self.data, self.rng = TrainingNetworks(count, seed), random.Random(seed)
        self.batch = Networks(networks)
        self.programs, self.names = programs, list(rules())
        self.end, self.sites = self.names.index("END") * POSITIONS, len(self.names) * POSITIONS
        self.left, self.goal = np.zeros(networks, int), [None] * networks  # actions left; the budget and the simple method's time
        box = lambda *shape: spaces.Box(-np.inf, np.inf, shape, np.float32)  # noqa: E731
        super().__init__(programs + networks, spaces.Dict({
            "observation": box(EMBEDDING), "budget_condition": box(2), "noise_ratio": box(1),
            "action_mask": box(self.sites + self.batch.choices),
            "choices": box(self.batch.choices, self.batch.width), "layer": box(self.batch.state)}),
            spaces.Discrete(self.sites + self.batch.choices))

    def start(self, i):
        network, budget, own_time = self.data.draw(self.rng)
        self.goal[i] = budget or float("inf"), own_time
        self.batch.reset(i, network, budget)
        self.left[i] = LONGEST * len(network)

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
        reward, done = self.batch.step(np.where(a >= self.sites, a - self.sites, self.batch.next))  # first: they do not wait
        self.left -= 1
        done |= self.left <= 0
        infos = [{} for _ in a]
        for i in np.nonzero(done)[0]:
            p, (budget, own_time) = self.batch.program(i), self.goal[i]
            infos[i] = {"network_end": (p["ram"] <= budget * (1 + 1e-9), p["time"] / own_time)}
            self.start(i)
        obs = None
        if self.arithmetic:
            obs, r, d, i = self.arithmetic.step_wait()  # env_unified pays 100 times the change of the score, a network the change
            reward, done, infos = np.concatenate([r / 100, reward]), np.concatenate([d, done]), [*i, *infos]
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
    """The rule-then-position policy of the main agent, with four more rules: share, fold, key and split. Their positions
    are the choices the layer offers, any number of them, each scored from its own features and from a summary of
    the layer. The summary also joins the embedding of the arithmetic part, so that the rule and the value are
    decided by the same networks for both kinds of program."""

    def __init__(self, observation_space, action_space, lr_schedule, sizes=(80, 16, 24, 6), width=96, **kwargs):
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

def greedy(policy, networks, budgets):
    """The batch of networks rewritten by the policy, which always takes its best action: each is the best program it went
    through (within the budget the fastest, else the closest to it), which may not be the last one."""
    names, n, batch = list(rules()), len(networks), Networks(len(networks))
    sites, end = len(names) * POSITIONS, names.index("END") * POSITIONS
    for i, (network, budget) in enumerate(zip(networks, budgets, strict=True)):
        batch.reset(i, network, budget)
    left = np.array([LONGEST * len(network) for network in networks])
    batch.lib.remember()
    while (left > 0).any():
        f, mask, state = batch.observe()
        obs = {"observation": np.zeros((n, EMBEDDING)), "budget_condition": np.zeros((n, 2)), "noise_ratio": np.zeros((n, 1)),
               "choices": f, "layer": state, "action_mask": np.concatenate([np.zeros((n, sites)), mask], 1)}
        obs["action_mask"][:, end] = 1
        with torch.no_grad():
            a = policy({k: torch.as_tensor(v, dtype=torch.float32) for k, v in obs.items()}, deterministic=True)[0].numpy()
        done = batch.step(np.where(left <= 0, -1, np.where(a >= sites, a - sites, batch.next)))[1]
        left = np.where(done, 0, left - 1)
        batch.lib.remember()
    batch.lib.recall()
    return batch


class Report(BaseCallback):
    """Every rollout, for each kind of program: the share of the episodes that end within their budget, and their time
    relative to the start (programs) or to the simple method without a budget (networks). Saves the model."""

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
            self.ends[kind].append(info["network_end"] if kind else (info["is_compliant"], info["initial_ops"] and info["c_exec"] / info["initial_ops"]))
        return True

    def _on_rollout_end(self):
        text = f"step {self.num_timesteps:>11,} {(time.time() - self.t0) / 60:7.1f} min"
        for name, returns, ends in zip(("programs", "networks"), self.returns, self.ends):
            if returns:
                text += f" | {name}: {len(returns)} episodes, return {np.mean(returns):.3f}"
                timed = [e[1] for e in ends if e[1]]  # a program can take no operation at all: no ratio
                text += f", within budget {100 * np.mean([e[0] for e in ends]):.1f}%, time x {np.exp(np.mean(np.log(timed))) if timed else float('nan'):.3f}"
        print(text, flush=True)
        self.returns, self.ends = ([], []), ([], [])
        self.model.save(self.path)


def train(args):
    env = Both(args.programs, args.networks, args.seed, args.dataset, args.training_networks)
    print(f"{args.programs} arithmetic programs and {args.networks} networks at a time | {len(env.names)} rules and share, "
          f"fold, key, split | {len(env.data.networks)} training networks", flush=True)
    model = PPO(MergedPolicy, env, learning_rate=1e-4, n_steps=args.rollout,
                batch_size=256 * env.num_envs // args.programs if args.programs else 2048, gamma=0.99, gae_lambda=0.98, n_epochs=args.epochs, clip_range=0.1, ent_coef=0.01, seed=args.seed, device="cpu",
                policy_kwargs=dict(rule_dim=len(env.names), max_positions=POSITIONS,
                                   sizes=(env.batch.shares, env.batch.folds, env.batch.keys, env.batch.splits)))
    model.learn(args.steps * env.num_envs // max(1, args.programs or env.num_envs), callback=Report(args.model))
    model.save(args.model)
    env.close()


def load(path):
    return PPO.load(path, device="cpu").policy


def test(policy):
    """The policy on the real networks, whose layers are not in its training, without a budget and within three: the
    peaks of the two simple methods and their geometric mean."""
    policy.set_training_mode(False)
    names = list(REAL_PRIMES)
    networks = [real_network(name) for name in names]
    simple = simple_methods(networks)
    print(f"{'network':<14}{'budget':<12}{'MB':>10} |{'agent: MB':>11}{'time':>12}{'rotations':>11}{'keys':>6}{'boots':>6} |"
          f"{'simple method: MB':>19}{'time':>12}{'rotations':>11}{'keys':>6}{'boots':>6} | agent's time / its time", flush=True)
    for label in ("none", "own keys", "between", "few keys"):
        budgets = [{"none": None, "own keys": own["ram"], "between": (own["ram"] * few["ram"]) ** 0.5, "few keys": few["ram"]}[label]
                   for own, few in simple]
        batch = greedy(policy, networks, budgets)
        for i, (name, budget) in enumerate(zip(names, budgets)):
            p, s = batch.program(i), simple[i][label in ("between", "few keys")]  # the simple method that fits
            verdict = "over the budget" if budget and p["ram"] > budget * (1 + 1e-9) else f"{p['time'] / s['time']:.3f}"
            print(f"{name:<14}{label:<12}{budget or float('nan'):>10,.0f} |" + " |".join(
                f"{x['ram']:>{w},.0f}{x['time']:>12,.0f}{x['rotations']:>11}{x['keys']:>6}{x['bootstraps']:>6}" for x, w in ((p, 11), (s, 19))) + f" | {verdict}", flush=True)


def plan(args):
    """The layers of `--plain-layers`, rewritten by the policy, as a plan for `--rotation-plan`. The model "simple" is the
    second of the simple methods."""
    layers = read_layers(args.input, SLOTS[args.network])
    network, lines = network_of(layers, args.network), []
    if args.model == "simple":
        batches = []
        simple_methods([network], batches=batches)
        batch = batches[0]
    else:
        policy = load(args.model)
        policy.set_training_mode(False)
        batch = greedy(policy, [network], [args.budget])
    for j, layer in enumerate(layers):
        form, steps, own = batch.form(0, j, layer)
        lines += layer_lines(layer[0], form, steps, SLOTS[args.network], own)
    lines += [f"activation {b}" for b in batch.program(0)["splits"]]
    with open(args.out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    p = batch.program(0)
    print(f"{args.out}: {p['rotations']} rotations, {p['keys']} keys, {p['bootstraps']} bootstraps, at most {p['ram']:,.0f} MB for the whole program"
          + (f", budget {args.budget:,.0f} MB" if args.budget else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("model")
    p.add_argument("--steps", type=int, default=1_500_000, help="actions on arithmetic programs (on networks, without any)")
    p.add_argument("--programs", type=int, default=8)
    p.add_argument("--networks", type=int, default=56)
    p.add_argument("--rollout", type=int, default=2048, help="steps of each environment between two updates")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dataset", default=os.path.join(rotation_agent.HERE, "datasets", "final_llm_dataset.txt"))
    p.add_argument("--training_networks", type=int, default=5_000)
    p = sub.add_parser("test")
    p.add_argument("model")
    p = sub.add_parser("plan")
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--network", choices=list(REAL_PRIMES), required=True)
    p.add_argument("--budget", type=float, help="MB, of the whole program")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())))
    {"train": train, "plan": plan, "test": lambda a: test(load(a.model))}[args.command](args)


if __name__ == "__main__":
    main()
