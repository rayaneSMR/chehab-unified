"""The agent's fast layers (rotation_env.cpp) against the Python rules, and the forms it ends with.

    python tests/test_rotation_agent.py
"""
import os
import random
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL")]
from fhe_rl.rotation_agent import Layers, training_layers  # noqa: E402
from fhe_rl.rotation_plan import split, step  # noqa: E402

COUNT = 300
layers, rng = training_layers(COUNT, 7, largest=600), random.Random(3)
env = Layers(COUNT)
expected = []
for i, layer in enumerate(layers):
    env.reset(i, layer, True)
    expected.append((0, 0, 0, frozenset(layer[0]), frozenset({0})))
steps = folds = 0
for _ in range(10):
    f, mask = (x.numpy() for x in env.observe())
    for i in range(0, COUNT, 10):  # the distances offered: those of the most pairs
        small = expected[i][3]
        pairs = sorted((-sum(a + b in small for a in small), b) for b in small if b)[:env.shares]
        assert [env.lib.chosen(i, a) for a in range(len(pairs))] == [b for _, b in pairs]
        assert np.allclose(f[i, :len(pairs), 10] * len(small - {0}), [-c for c, _ in pairs])
    actions = []
    for m in mask:
        offered = np.nonzero(m)[0].tolist()
        fold = [a for a in offered if env.shares <= a < env.stop]
        actions.append(rng.choice(fold if fold and rng.random() < 0.5 else offered))
    wanted = [env.lib.chosen(i, a) if a != env.stop else None for i, a in enumerate(actions)]
    env.step(actions)
    for i, (a, b) in enumerate(zip(actions, wanted)):
        block, k, low, small, big = expected[i]
        if b is None:
            continue
        if a >= env.shares:
            low, block = min(small), b
            k = next(k for k in range(1, 20) if block << k >= max(small) - low + 1)
            assert block >= layers[i][1] and block << k <= layers[i][2]
            small, folds = frozenset(r for _, r in split(small, block, k, low).values()), folds + 1
        else:
            small, big = step((small, big), b)
        expected[i] = block, k, low, small, big
        assert env.state(i) == expected[i], (i, b)
        steps += 1
assert folds > 20

# Every diagonal is computed: d = small + big, + a whole number of blocks when folded.
for i, layer in enumerate(layers):
    rotations, block, k, low, small, big = env.form(i, layer)
    for d, (j, r) in split(layer[0], block, k, low).items():
        assert r + j * block == d and any(r - g in small for g in big), (i, d)
    assert rotations <= len(set(layer[0]) - {0})
print(f"ok: {steps} actions, {folds} folds, {COUNT} final forms")
