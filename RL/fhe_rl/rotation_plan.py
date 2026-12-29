"""The rotations of every layer of a network, searched together: which to share, where to fold, which keys to reuse.

    runner --benchmark <name>_orion --network <file> --plain-layers layers.txt
    python -m fhe_rl.rotation_plan layers.txt plan.txt --slots 32768 [--fold all|last]
    runner --benchmark <name>_orion --network <file> --rotation-plan plan.txt ...

A layer starts in its plain form, one rotation per non-zero diagonal of its matrix, and is rewritten by the
rules of pytrs/rotation_sharing.py. No learning here: this is the reference an agent choosing the same
actions is compared with.

Per layer, the forms with the fewest rotations among
  * one fold (or none) and one size for the small rotations, every size and block being tried;
  * the results of a beam search on the actions share(b), from the plain form and from each fold.
A beam search keeps the best --width states after each action; it proves no optimum. Then, over the
network, each layer's form is chosen among them with the rotation keys of the other layers in view: a key
serves every rotation by the same distance, and rot(x, a + b) can be computed from rot(x, a) with the key of b.

Folding leaves partial sums in the slots that a layer does not use. --fold last allows it in the last layer
only: a network that bootstraps needs those slots at zero, as does a polynomial that grows outside [-1, 1].
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pytrs"))
from rotation_sharing import chain, moved  # noqa: E402

# A form of a layer: (rotations, block, folds, low, small rotations, big rotations). Diagonal d is
# computed on block j as d = a + g + j block, a small and g big; low is the smallest a + g when it folds.


def signed(d: int, n: int) -> int:
    return (d + n // 2 - 1) % n - n // 2 + 1


def split(diagonals, block, folds, low) -> dict[int, tuple[int, int]]:
    """d -> (its block, the rotation left)."""
    if not folds:
        return {d: (0, d) for d in diagonals}
    return {d: ((d - low) // block % (1 << folds), (d - low) % block + low) for d in diagonals}


def cost(state) -> int:
    return len(state[0] - {0}) + len(state[1] - {0})


def step(state, b):
    """The action share(b) on (small, big)."""
    small, big = state
    m = moved(small - {0}, b)
    if not m:
        return state
    return frozenset((small - m) | {a - b for a in m}), frozenset(big | {g + b for g in big})


def prune(diagonals, state):
    """The state without the rotations that every diagonal can do without."""
    small, big = set(state[0]) | {0}, set(state[1]) | {0}
    ways = {d: sum(d - g in small for g in big) for d in diagonals}
    for one, other in ((small, big), (big, small)):
        for a in sorted(one - {0}, key=lambda a: (sum(a + g in ways for g in other), a)):
            served = [a + g for g in other if a + g in ways]
            if all(ways[d] > 1 for d in served):
                one.discard(a)
                for d in served:
                    ways[d] -= 1
    return frozenset(small), frozenset(big)


def beam(diagonals, width, actions, n) -> list:
    """States reached by share actions, the best `width` kept after each, trying for each state the
    `actions` distances b with the most pairs of diagonals b apart."""
    front = [(frozenset(diagonals), frozenset({0}))]
    seen, done = set(front), []
    while front:
        found = []
        for state in front:
            present = np.zeros(4 * n)
            present[[a + n for a in state[0]]] = 1
            f = np.fft.rfft(present)
            pairs = np.rint(np.fft.irfft(f * np.conj(f), 4 * n)).astype(int)
            for b in sorted(state[0] - {0}, key=lambda b: (-pairs[b], b))[:actions]:
                s = step(state, b)
                if s not in seen:
                    seen.add(s)
                    found.append(s)
        found.sort(key=cost)
        front = [s for s in found[:width] if not done or cost(s) < 2 * cost(done[0])]
        done = sorted(done + found[:2 * width], key=cost)[:4 * width]
    done = done or [(frozenset(diagonals), frozenset({0}))]
    return [prune(diagonals, s) for s in done if cost(s) <= cost(done[0]) + 4]


def forms(job) -> tuple[int, list]:
    index, kind, diagonals, used, n, block, folds, low, width = job
    if kind == "beam":
        left = sorted({r for _, r in split(diagonals, block, folds, low).values()})
        return index, [(cost(s) + folds, block, folds, low, *s) for s in beam(left, width, 80, n)]
    span, found, best = diagonals[-1] - diagonals[0] + 1, [], 10 ** 9
    if not folds:
        lows = [diagonals[0]]
    elif block << folds == n:
        lows = [-(block // 2), 0]
    else:  # a shift by a whole block only renames the blocks
        lows = range(max(diagonals[-1] - (block << folds) + 1, diagonals[0] - block + 1), diagonals[0] + 1)
    for low in lows:
        left = np.array(sorted({r for _, r in split(diagonals, block, folds, low).values()}))
        for size in range(1, int(min(max(2, left[-1] - left[0] + 1), 4 * int(span ** 0.5) + 2 if dense(diagonals) else 1100)) + 1):
            small = left % size
            r = folds + len(set(small.tolist()) - {0}) + len(set((left - small).tolist()) - {0})
            if r <= best + 3:
                best = min(best, r)
                found.append((r, size, low))
    out = []
    for r, size, low in sorted(found)[:6]:
        left = {x for _, x in split(diagonals, block, folds, low).values()}
        out.append((r, block, folds, low, frozenset(x % size for x in left) | {0}, frozenset(x - x % size for x in left) | {0}))
    return index, out


def dense(diagonals) -> bool:
    return len(diagonals) > 0.9 * (diagonals[-1] - diagonals[0] + 1)


def jobs(layers, n, fold, width) -> list:
    out = []
    for i, (diagonals, used) in enumerate(layers):
        if (diagonals, used) in layers[:i]:
            continue
        span = diagonals[-1] - diagonals[0] + 1
        folded = []
        if fold == "all" or i == len(layers) - 1:
            blocks = range(used, min(2 * used + 40, n // 2) + 1) if dense(diagonals) else \
                [1 << e for e in range(n.bit_length()) if used <= 1 << e < n]
            for block in blocks:
                folds = next(k for k in range(1, n.bit_length()) if block << k >= min(span, n))
                if block << folds < n or block << folds == n:
                    if not dense(diagonals):
                        while block << folds < n:
                            folds += 1
                    folded.append((block, folds))
        out += [(i, "regular", diagonals, used, n, b, k, 0, width) for b, k in [(0, 0), *folded]]
        if not dense(diagonals):
            out += [(i, "beam", diagonals, used, n, b, k, -(b // 2), width) for b, k in [(0, 0), *folded]]
    return sorted(out, key=lambda j: j[1] != "beam")


def steps_for(sets, keys) -> set[int]:
    """Keys, `keys` included, from which every rotation of the sets is computed one step at a time: the step
    that reaches the most rotations is added until all are reached."""
    keys = set(keys)

    def reach(x, extra=()):
        steps, seen, front = [*keys, *extra], {0}, [0]
        while front:
            u = front.pop()
            for s in steps:
                if u + s in x and u + s not in seen:
                    seen.add(u + s)
                    front.append(u + s)
        return seen

    while True:
        got = [reach(x) for x in sets]
        if all(x <= g for x, g in zip(sets, got)):
            return keys
        serves = defaultdict(int)
        for x, g in zip(sets, got):
            for v in x - g:
                for u in g:
                    serves[v - u] += 1
        best = sorted(serves, key=lambda s: (-serves[s], abs(s), s))[:12]
        keys.add(max(best, key=lambda s: (sum(len(reach(x, (s,))) for x in sets), -abs(s), s)))


def choose(options, direct, slack=3, states=18, tried=40) -> list:
    """[(rotations, keys, {layer: form})]: for each number of rotations, the fewest keys found, layer by layer."""
    front = [(0, frozenset(), {})]
    for i in sorted(options, key=lambda i: (-options[i][0][0], i)):
        forms_ = [o for o in options[i] if o[0] <= options[i][0][0] + slack]
        forms_ = forms_[::max(1, len(forms_) // tried)]
        found, memo = {}, {}
        for r, keys, picked in front:
            for o in forms_:
                folds = {o[1] << q for q in range(o[2])} | (o[4] - {0} if direct else set())
                wanted = (keys, o[4], o[5], frozenset(folds))
                if wanted not in memo:
                    memo[wanted] = frozenset(steps_for((o[4], o[5]), keys | folds))
                k = memo[wanted]
                found.setdefault((r + o[0], len(k), len(found)), (r + o[0], k, picked | {i: o}))
        front, fewest = [], 10 ** 9
        for r, k, _ in sorted(found):
            if k < fewest:
                fewest = k
                front.append(found[r, k, _])
        front = front[:states]
    return front


def layer_lines(diagonals, form, keys, n, own=frozenset()) -> list[str]:
    """A layer of a plan. `own`: keys that only make the rotation by their own distance."""
    _, block, folds, low, small, big = form
    out = [f"layer {len(diagonals)} {block} {folds}"]
    out += [f"small {a} {u}" for a, u in chain(set(small) - {0}, set(keys), own).items()]
    out += [f"big {g} {u}" for g, u in reversed(list(chain(set(big) - {0}, set(keys), own).items()))]
    for d, (j, r) in split(diagonals, block, folds, low).items():
        g = next(g for g in sorted(big, key=lambda g: (abs(g), g)) if r - g in small)
        out.append(f"diagonal {d % n} {j} {r - g} {g}")
    return out


def write(path, layers, chosen, keys, n):
    out = [line for i, (diagonals, _) in enumerate(layers) for line in layer_lines(diagonals, chosen[i], keys, n)]
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layers")
    ap.add_argument("out")
    ap.add_argument("--slots", type=int, required=True)
    ap.add_argument("--fold", choices=("all", "last"), default="all")
    ap.add_argument("--small", choices=("direct", "chained"), default="chained",
                    help="direct: every small rotation is made from the layer's input with its own key, so that "
                         "they share one decomposition (hoisting); chained: one from another, with fewer keys")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    n, t0 = args.slots, time.time()
    with open(args.layers) as f:
        lines = [list(map(int, line.split())) for line in f if line.strip()]
    layers = [(sorted(signed(d, n) for d in ds), used) for used, *ds in lines]
    found = defaultdict(list)
    with Pool(args.jobs) as pool:
        for i, some in pool.imap_unordered(forms, jobs(layers, n, args.fold, args.width), chunksize=1):
            found[i] += some
    options = {}
    for i, layer in enumerate(layers):
        options[i] = sorted(set(found[layers.index(layer)]), key=lambda o: (o[0], len(o[4]), sorted(o[4]), sorted(o[5]), o[1:4]))
        print(f"layer {i}: {len(layer[0])} diagonals, {options[i][0][0]} rotations", flush=True)
    r, keys, chosen = choose(options, args.small == "direct")[0]
    write(args.out, layers, chosen, keys, n)
    print(f"{args.out}: {r} rotations, {len({k % n for k in keys})} keys, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
