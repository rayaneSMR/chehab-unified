"""An agent that picks the rotations of a layer one action after another (PPO, no search).

    python -m fhe_rl.rotation_agent train net.pt --steps 10000000 --seed 1
    python -m fhe_rl.rotation_agent test  net.pt
    python -m fhe_rl.rotation_agent plan  net.pt layers.txt plan.txt --slots 32768 --fold last

A linear layer starts in its plain form, one rotation and one product by a weight per non-zero diagonal of its
matrix, with no grouping decided in advance. The actions are the rules of pytrs/rotation_sharing.py:

  * share(b): take the rotation by b out of the terms and merge them. Offered for the 80 distances b of the
    layer with the most pairs of terms b apart;
  * fold(block): on the plain form only, for the smallest block that holds the outputs and every larger power
    of two, where the network allows it (see rotation_plan);
  * stop.

An action that leaves more rotations than the plain form is not offered. The reward is log2(rotations before /
after); without discount, an episode's return is the whole reduction. The policy scores every action from its
features and from a summary of all of them, so that it takes layers of any size.

Training layers are drawn at random: convolutions on interleaved channels (any image size, channels, kernel,
stride and gap) and full matrices. The layers of the real networks in datasets/rotation_layers are removed from
them and serve for the test. The peak RAM is not in the reward yet.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import random
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from .rotation_plan import cost, prune, signed, split, steps_for, write

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "datasets", "rotation_layers")
NETWORKS = {"lola": (8192, "all"), "mlp": (8192, "all"), "lenet": (8192, "all"), "resnet20": (32768, "last")}
LONGEST = 40  # actions in an episode


def compile_layers(source="rotation_env.cpp"):
    """The source, compiled for this machine with $CXX, the compiler of the project's build, or g++."""
    names = [os.environ.get("CXX")]
    cache = os.path.join(HERE, "..", "..", "build", "CMakeCache.txt")
    if os.path.exists(cache):
        with open(cache) as f:
            names += [line.strip().split("=", 1)[1] for line in f if line.startswith("CMAKE_CXX_COMPILER:")]
    names += ["g++", "x86_64-conda-linux-gnu-g++"]
    errors = []
    for name in filter(None, names):
        compiler = shutil.which(name)
        if compiler is None:
            errors.append(f"{name}: not found")
            continue
        with tempfile.TemporaryDirectory() as folder:
            so = os.path.join(folder, "rotation_env.so")
            done = subprocess.run([compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                                   os.path.join(HERE, source), "-o", so], capture_output=True, text=True)
            if done.returncode == 0:
                return ctypes.CDLL(so)
            errors.append(f"{compiler}: {done.stderr.strip()}")
    raise RuntimeError(f"{source} cannot be compiled:\n" + "\n".join(errors))


class Layers:
    """`count` layers rewritten side by side."""
    lib = None

    def __init__(self, count):
        if Layers.lib is None:
            Layers.lib = compile_layers()
        sizes = np.zeros(3, np.int32)
        self.lib.sizes(self.ints(sizes))
        self.shares, self.actions, self.features = map(int, sizes)
        self.stop, self.count = self.actions - 1, count
        self.lib.create(count)

    @staticmethod
    def ints(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    @staticmethod
    def floats(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def reset(self, i, layer, may_fold):
        diagonals, used, n = layer
        d = np.array(diagonals, np.int32)
        self.lib.reset(int(i), self.ints(d), len(d), used, n, int(may_fold))

    def observe(self):
        f = np.empty((self.count, self.actions, self.features), np.float32)
        mask = np.empty((self.count, self.actions), np.float32)
        self.lib.observe_all(self.count, self.floats(f), self.floats(mask))
        return torch.from_numpy(f), torch.from_numpy(mask)

    def step(self, actions):
        reward = np.empty(self.count, np.float32)
        a = np.array(actions, np.int32)
        self.lib.step_all(self.count, self.ints(a), self.floats(reward))
        return reward

    def state(self, i):
        """(block, folds, low, small rotations, big rotations)"""
        fold = np.zeros(3, np.int32)
        self.lib.fold_of(i, self.ints(fold))
        out = []
        for big in (0, 1):
            v = np.zeros(self.lib.distances(i, big, None), np.int32)
            self.lib.distances(i, big, self.ints(v))
            out.append(frozenset(v.tolist()))
        return (*fold.tolist(), *out)

    def form(self, i, layer):
        """The layer's form as rotation_plan.write takes it, without the rotations no diagonal needs."""
        block, folds, low, small, big = self.state(i)
        small, big = prune([r for _, r in split(layer[0], block, folds, low).values()], (small, big))
        return cost((small, big)) + folds, block, folds, low, small, big


class Policy(nn.Module):
    def __init__(self, features, width=96):
        super().__init__()
        self.each = nn.Sequential(nn.Linear(features, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.all = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        nn.init.zeros_(self.score[2].weight)
        nn.init.zeros_(self.score[2].bias)

    def forward(self, f, mask):
        x, m = self.each(f), mask[..., None]
        summary = self.all(torch.cat([(x * m).sum(1) / m.sum(1), (x * m).amax(1), x[:, -1]], -1))
        scores = self.score(torch.cat([x, summary[:, None].expand_as(x)], -1))[..., 0]
        return scores.masked_fill(mask == 0, -1e9), self.value(summary)[..., 0]


def slot(channel, gap, width):
    """The first slot of a channel under interleaved packing (tensor.hpp, multiplexed_slot); width = image x gap."""
    inside = channel % (gap * gap)
    return channel // (gap * gap) * width * width + inside // gap * width + inside % gap


def convolution_diagonals(n, image, gap, kernel, stride, inputs, outputs, padding, depthwise=False):
    """depthwise: each output channel reads the input channel of the same number only."""
    width, inside = image * gap, np.arange(kernel) - padding
    channels = (np.subtract if depthwise else np.subtract.outer)(slot(np.arange(inputs), gap, width), slot(np.arange(outputs), gap * stride, width))
    pixels = np.add.outer(inside * gap * width, inside * gap)
    return set(signed(np.unique(np.add.outer(np.unique(channels), pixels) % n), n).tolist())


def convolution(rng):
    n, image = 1 << rng.randint(12, 15), rng.choice([4, 7, 8, 14, 16, 28, 32, 56, 64])
    gap, kernel, stride = rng.choice([1, 1, 2, 4]), rng.choice([1, 2, 3, 3, 3, 5, 5, 7]), rng.choice([1, 1, 2])
    inputs, outputs = (rng.choice([1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]) for _ in range(2))
    padding, width, gap_out = rng.choice([0, kernel // 2]), image * gap, gap * stride
    used = -(-outputs // gap_out ** 2) * width * width
    if image % stride or image < kernel or max(used, -(-inputs // gap ** 2) * width * width) > n:
        return None
    return tuple(sorted(convolution_diagonals(n, image, gap, kernel, stride, inputs, outputs, padding))), used, n


def matrix(rng):
    n, rows, columns = 1 << rng.randint(12, 15), int(2 ** rng.uniform(2, 11)), int(2 ** rng.uniform(2, 11))
    return (tuple(range(1 - rows, columns)), rows, n) if rows + columns <= n else None


def read_layers(path, n):
    with open(path) as f:
        lines = [list(map(int, line.split())) for line in f if line.strip()]
    return [(tuple(sorted(signed(d, n) for d in ds)), used, n) for used, *ds in lines]


def real_networks():
    return {name: (read_layers(os.path.join(REAL, name + ".txt"), n), fold) for name, (n, fold) in NETWORKS.items()}


def training_layers(count, seed, smallest=8, largest=2000):
    rng = random.Random(seed)
    real = {layer[0] for layers, _ in real_networks().values() for layer in layers}
    out = set()
    while len(out) < count:
        layer = matrix(rng) if rng.random() < 0.15 else convolution(rng)
        if layer and smallest <= len(layer[0]) <= largest and layer[0] not in real:
            out.add(layer)
    return sorted(out)


def play(policy, layer, may_fold, tries=1):
    """The best form of `tries` episodes; one try takes the action with the highest score at each step."""
    env = Layers(tries)
    for i in range(tries):
        env.reset(i, layer, may_fold)
    done = np.zeros(tries, bool)
    for _ in range(LONGEST):
        f, mask = env.observe()
        with torch.no_grad():
            scores = policy(f, mask)[0]
        a = (scores.argmax(-1) if tries == 1 else torch.distributions.Categorical(logits=scores).sample()).numpy()
        a[done] = env.stop
        done |= a == env.stop
        env.step(a)
        if done.all():
            break
    return min((env.form(i, layer) for i in range(tries)), key=lambda form: form[0])


class BestImmediateGain:
    """The simple method: always the action that removes the most rotations now."""

    def __call__(self, f, mask):
        gain = -f[..., 7].masked_fill(mask == 0, float("inf"))
        gain[:, -1] = 1e-6
        return gain, None


def rewrite(policy, layers, fold, tries=1):
    known = {}
    for i, layer in enumerate(layers):
        key = layer, fold == "all" or i == len(layers) - 1
        if key not in known:
            known[key] = play(policy, *key, tries)
        yield known[key]


def test(policy, tries):
    with open(os.path.join(REAL, "search.tsv")) as f:
        search = dict(line.split() for line in f)
    print(f"{'layer':<14}{'diagonals':>10}{'plain':>8}{'immediate gain':>16}{'agent, one pass':>17}{f'agent, best of {tries}':>21}{'search':>8}")
    for name, (layers, fold) in real_networks().items():
        columns = [[len(set(layer[0]) - {0}) for layer in layers]]
        columns += [[form[0] for form in rewrite(p, layers, fold, t)]
                    for p, t in ((BestImmediateGain(), 1), (policy, 1), (policy, tries))]
        shown = set()
        for i, layer in enumerate(layers):
            if layer not in shown:
                shown.add(layer)
                print(f"{name + ' ' + str(i):<14}{len(layer[0]):>10}" + "".join(f"{c[i]:>{w}}" for c, w in zip(columns, (8, 16, 17, 21))))
        print(f"{name + ' total':<24}" + "".join(f"{sum(c):>{w}}" for c, w in zip(columns, (8, 16, 17, 21))) + f"{search[name]:>8}", flush=True)


def train(args):
    torch.manual_seed(args.seed)
    rng, data = random.Random(args.seed), training_layers(args.layers, args.seed)
    print(f"{len(data)} training layers, {min(len(d[0]) for d in data)} to {max(len(d[0]) for d in data)} diagonals", flush=True)
    env, horizon = Layers(args.envs), 16
    policy = Policy(env.features)
    optimizer = torch.optim.Adam(policy.parameters(), 3e-4, eps=1e-5)
    length, returns, finished = np.zeros(env.count, int), np.zeros(env.count), []

    def start(i):
        env.reset(i, rng.choice(data), rng.random() < 0.5)
        length[i], returns[i] = 0, 0.0

    for i in range(env.count):
        start(i)
    updates, t0 = args.steps // (env.count * horizon), time.time()
    for update in range(updates):
        left = 1 - update / updates  # learning rate and exploration go down to 0 with the training
        optimizer.param_groups[0]["lr"] = 3e-4 * left
        rollout = []
        for _ in range(horizon):
            f, mask = env.observe()
            with torch.no_grad():
                scores, value = policy(f, mask)
            chosen = torch.distributions.Categorical(logits=scores)
            a = chosen.sample()
            reward = env.step(a.numpy())
            length += 1
            returns += reward
            done = (a.numpy() == env.stop) | (length >= LONGEST)
            rollout.append((f, mask, a, chosen.log_prob(a), value, torch.from_numpy(reward), torch.from_numpy(done.astype(np.float32))))
            for i in np.nonzero(done)[0]:
                finished.append(returns[i])
                start(i)
        with torch.no_grad():
            following = policy(*env.observe())[1]
        f, mask, a, logp, value, reward, done = (torch.stack(x) for x in zip(*rollout))
        advantage, running = torch.zeros_like(reward), 0.0
        for t in reversed(range(horizon)):
            running = reward[t] + (1 - done[t]) * following - value[t] + 0.95 * (1 - done[t]) * running
            advantage[t], following = running, value[t]
        target = (advantage + value).flatten()
        f, mask, a, logp, advantage = (x.flatten(0, 1) for x in (f, mask, a, logp, advantage))
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        for _ in range(3):
            for ix in torch.randperm(len(a)).split(512):
                scores, value = policy(f[ix], mask[ix])
                chosen = torch.distributions.Categorical(logits=scores)
                ratio = (chosen.log_prob(a[ix]) - logp[ix]).exp()
                loss = -torch.min(ratio * advantage[ix], ratio.clamp(0.8, 1.2) * advantage[ix]).mean() \
                    + 0.5 * ((value - target[ix]) ** 2).mean() - 0.01 * left * chosen.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
        if (update + 1) % 10 == 0 or update + 1 == updates:
            print(f"step {(update + 1) * env.count * horizon:>10,}  {(time.time() - t0) / 60:6.1f} min  "
                  f"rotations divided by {2 ** np.mean(finished[-2000:]):.2f}", flush=True)
            torch.save(policy.state_dict(), args.model)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy(state["each.0.weight"].shape[1])
    policy.load_state_dict(state)
    return policy


def plan(args):
    layers, t0 = read_layers(args.input, args.slots), time.time()
    chosen = dict(enumerate(rewrite(load(args.model), layers, args.fold, args.tries)))
    keys = {form[1] << q for form in chosen.values() for q in range(form[2])}
    keys = steps_for([x for form in chosen.values() for x in form[4:]], keys)
    write(args.out, [(d, used) for d, used, _ in layers], chosen, keys, args.slots)
    print(f"{args.out}: {sum(form[0] for form in chosen.values())} rotations, "
          f"{len({k % args.slots for k in keys})} keys, {time.time() - t0:.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("model")
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--layers", type=int, default=20_000, help="training layers drawn")
    p = sub.add_parser("test")
    p.add_argument("model")
    p.add_argument("--tries", type=int, default=64)
    p = sub.add_parser("plan")
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--fold", choices=("all", "last"), default="last")
    p.add_argument("--tries", type=int, default=1, help="more than 1: the best of that many sampled episodes")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())))
    if args.command == "test":
        torch.manual_seed(0)
        test(load(args.model), args.tries)
    else:
        torch.manual_seed(getattr(args, "seed", 0))
        {"train": train, "plan": plan}[args.command](args)


if __name__ == "__main__":
    main()
