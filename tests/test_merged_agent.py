"""The fast networks of the merged agent (layer_env.cpp) against the program a plan compiles to.

    python tests/test_merged_agent.py                               random networks, actions and parameters
    python tests/test_merged_agent.py plan.txt program.json         the operations of a network's first layer, with
                                                                    those the compiler generated for the same plan
    python tests/test_merged_agent.py lola layers.txt plan.txt program.json    a whole network: the bootstraps, the levels, the
                                                                    time and the peak RAM that the agent counts, with those of
                                                                    the program compiled with this plan, whose rotations are those of
                                                                    `merged_agent plan simple layers.txt plan.txt --network lola`
"""
import json
import os
import random
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL")]
from fhe_rl.bootstrap_dp import depth, from_export  # noqa: E402
from fhe_rl.exec_cost import program_cost  # noqa: E402
from fhe_rl.merged_agent import (Context, Network, Networks, SLOTS, network_of, pooling_diagonals, random_networks,  # noqa: E402
                                  simple_methods, used_slots)
from fhe_rl.network_steps import Steps  # noqa: E402  # noqa: E402
from fhe_rl.rotation_agent import convolution_diagonals, read_layers, real_networks  # noqa: E402
from fhe_rl.rotation_plan import layer_lines  # noqa: E402
from fhe_rl.unified_memory import MB, peak_memory  # noqa: E402


def terms_of(plan, slots, levels):
    """planned_matmul (matmul.cpp) on the layers of a plan one after another, each at its level, sorted as Expr::topological_sort does, with the buffers of
    gen_op_terms_go (gen_func_lattigo.cpp)."""
    nodes, level_of = [("input", [], 0)], {}

    def add(op, operands, steps=0):
        nodes.append((op, operands, steps))
        level_of[len(nodes) - 1] = level - (op == "rescale")
        return len(nodes) - 1

    rotated = lambda c, k: c if k % slots == 0 else add("rotate", [c], k % slots)  # noqa: E731
    out = 0
    for lines, level in zip(plan, levels):
        _, block, folds = map(int, lines[0].split()[1:])
        items = {k: [tuple(map(int, line.split()[1:])) for line in lines if line.startswith(k + " ")] for k in ("small", "big", "diagonal")}
        small, sums = {0: out}, {}
        for a, u in items["small"]:
            small[a] = rotated(small[u], a - u)

        def add_to(g, c):
            sums[g] = add("add", [sums[g], c]) if g in sums else c

        for g, a in sorted({(g, a) for _, _, a, g in items["diagonal"]}):
            add_to(g, add("mul", [small[a], add("const", [])]))
        for g, u in items["big"]:
            add_to(u, rotated(sums[g], g - u))
        out = sums[0]
        for i in range(folds):
            out = add("add", [out, rotated(out, block << i)])
        out = add("rescale", [out])

    order, seen, todo = [], set(), [(out, False)]
    while todo:
        i, processed = todo.pop()
        if processed:
            order.append(i)
        elif i not in seen:
            seen.add(i)
            todo += [(i, True), *((o, False) for o in reversed(nodes[i][1]))]
    readers, rotations = {}, {}
    for i in order:
        for o in nodes[i][1]:
            readers[o] = readers.get(o, 0) + 1
        if nodes[i][0] == "rotate":
            rotations[nodes[i][1][0]] = rotations.get(nodes[i][1][0], 0) + 1
    terms, buffers = [], {}  # term -> [its object, its readers left]
    for i in order:
        op, operands, steps = nodes[i]
        t = {"id": i, "role": "op", "type": "cipher", "operands": operands}
        if op == "input":
            t.update(role="input", label="x", object=i)
        elif op == "const":
            terms.append({"id": i, "role": "const", "type": "plain", "scalar": False})
            continue
        else:
            t.update(op=op, level=level_of[i])
            if op == "rotate":
                t["steps"] = steps
            mine = i
            for o in operands:
                if o in buffers:
                    buffers[o][1] -= 1
                    if mine == i and buffers[o][1] == 0:
                        mine = buffers.pop(o)[0]
            if mine == i:
                for o in [o for o in buffers if buffers[o][1] == 0][:1]:
                    mine = buffers.pop(o)[0]
            buffers[i] = [mine, readers.get(i, 1)]
            t["object"] = mine
            if i == out:
                t["output"] = True
        if rotations.get(i, 0) > 1:
            t["hoisted"] = True
        terms.append(t)
    return terms


def first_layer(plan, program):
    with open(plan) as f:
        lines = f.read().splitlines()
    ends = [i for i, line in enumerate(lines) if line.startswith("layer")] + [len(lines)]
    with open(program) as f:
        program = json.load(f)
    mine = [t for t in terms_of([lines[:ends[1]]], program["slot_count"], [5]) if t["role"] == "op"]
    theirs = [t for t in program["terms"] if t["role"] == "op"][:len(mine)]
    show = lambda ts: [(t["op"], t.get("steps"), bool(t.get("hoisted"))) for t in ts]  # noqa: E731
    assert show(mine)[:-1] == show(theirs)[:-1], next((i, a, b) for i, (a, b) in enumerate(zip(show(mine), show(theirs))) if a != b)
    print(f"ok: the {len(mine)} operations of the first layer are those of the compiler")


def whole(name, layers, plan, program):
    with open(program) as f:
        program = json.load(f)
    with open(plan) as f:
        splits = [int(line.split()[1]) for line in f if line.startswith("activation")]
    network, batches = network_of(read_layers(layers, SLOTS[name]), name), []
    simple_methods([network], batches=batches)
    batch, polynomials = batches[0], [i for i, s in enumerate(k for k, *_ in network.steps if k in (0, 2)) if s == 2]
    while splits and batch.program(0)["splits"] != splits:  # go through the network and split as the plan says
        mask, action = batch.observe()[1][0], batch.next
        if batch.lib.place(0) in polynomials:
            j = polynomials.index(batch.lib.place(0))
            if batch.program(0)["splits"][j] != splits[j]:
                action = batch.choices - batch.splits + splits[j].bit_length() - 2
                assert mask[action]
        batch.step([action])
    found = batch.program(0)
    ops, compiled = [t for t in program["terms"] if t["role"] == "op"], from_export(program)
    by_id = {t["id"]: t for t in program["terms"]}
    products = sum(t["op"] == "square" or t["op"] == "mul" and all(by_id[o]["type"] == "cipher" for o in t["operands"]) for t in ops)
    assert found["bootstraps"] == compiled.placed and found["multiplications"] == products, (found, compiled.placed, products)
    level, boots = {}, set(compiled.compiled)
    for i in compiled.order:
        level[i] = compiled.l_eff if compiled.op[i] == "input" else min(level[o] for o in compiled.cipher_operands[i]) - depth(compiled, i)
        level[i] = compiled.l_eff if i in boots else level[i]
    rotated = {level[i] for i in compiled.order if compiled.op[i] == "rotate"}
    assert rotated == set(found["levels"]), (rotated, found["levels"])
    # The time outside the layers: that of the program without what has a rotation, a product by a weight or their rescale.
    whole_time, work = program_cost(program), network.context.sizes[10:].reshape(7, -1)
    rotations = sum(t["op"] == "rotate" for t in ops)
    peak = peak_memory(program).total / MB
    # Two layers that read the same ciphertext compute their common rotations once: the program can have fewer.
    assert found["keys"] == len(program["rotation_steps"]) and found["rotations"] >= rotations, (found, rotations)
    assert found["ram"] >= peak * (1 - 1e-9), (found, peak)
    # exec_cost counts a decomposition per rotation, the agent shares them.
    each = sum(work[0][level[i]] + work[1][level[i]] for i in compiled.order if compiled.op[i] == "rotate")
    in_layers, sums = weights_of(by_id)
    weights = sum(work[2][level[t["id"]]] for t in ops if t["id"] in in_layers)
    ends = sum(work[3][level] for level in found["levels"])
    added = sum(work[6][min(level[o] for o in t["operands"])] for t in ops if t["id"] in sums)
    assert found["additions"] == len(sums), (found, len(sums))
    outside = whole_time - each - weights - added - ends
    assert abs(outside / found["outside"] - 1) < 1e-9 if found["outside"] else abs(outside) < 1e-6 * whole_time, (outside, found["outside"])
    print(f"ok: {name}, {found['keys']} keys, {found['rotations']} rotations (compiled: {rotations}), {found['bootstraps']} bootstraps, "
          f"{products} products, time {found['time']:,.0f}; at most {found['ram']:,.0f} MB, the estimator {peak:,.0f} "
          f"(+{100 * (found['ram'] / peak - 1):.2f}%)")


def weights_of(by_id):
    """The products and the additions of the linear layers: those from which a rescale is reached by sums and rotations, one rotation at least."""
    found, added = set(), set()
    for t in by_id.values():
        if t.get("op") != "rescale":
            continue
        products, additions, rotates, todo = set(), set(), False, [(t["operands"][0], False)]
        seen = set()
        while todo:
            i, input_side = todo.pop()
            u = by_id[i]
            if i in seen or u["role"] != "op":
                continue
            seen.add(i)
            ciphers = [o for o in u["operands"] if by_id[o]["type"] == "cipher"]
            if u["op"] == "rotate":
                rotates = True
                todo += [(o, input_side) for o in ciphers]
            elif not input_side and u["op"] == "mul" and len(ciphers) == 1:
                products.add(i)
                todo += [(o, True) for o in ciphers]
            elif not input_side and u["op"] == "add" and len(ciphers) == 2:
                additions.add(i)
                todo += [(o, False) for o in ciphers]
        if rotates:
            found |= products
            added |= additions
    return found, added


def generator():
    """Layers of ResNet-20 (3 x 3 convolutions on 16, 32 and 64 channels, its average pooling), as the compiler wrote them."""
    real, n = [layer[:2] for layer in real_networks()["resnet20"][0]], 32768
    for i, (image, gap, channels) in ((1, (32, 1, 16)), (8, (16, 2, 32)), (15, (8, 4, 64))):
        assert real[i] == (tuple(sorted(convolution_diagonals(n, image, gap, 3, 1, channels, channels, 1))), used_slots(image, gap, channels)), i
    assert real[21] == (tuple(sorted(pooling_diagonals(n, 8, 4, 8, 64))), used_slots(1, 32, 64))
    print("ok: the generator gives ResNet-20's layers")


def main(count=48):
    rng = random.Random(3)
    networks = []
    for w in random_networks(4 * count, 11):  # their linear layers one after another, each at the level the one before leaves
        if sum(len(layer[0]) for layer in w.layers) < 4000 and len(networks) < count:
            steps, x = Steps(), -1
            for _ in w.layers:
                x = steps.linear(x, False)
            networks.append(Network(w.layers, w.folds, steps, Context(w.context.slots, len(w.layers) + rng.randint(1, 3), w.context.p)))
    batch = Networks(count)
    for i, network in enumerate(networks):
        batch.reset(i, network)
    checked = folds = steps = shared = 0
    above = []
    for turn in range(60):
        _, mask, _ = batch.observe()
        actions = []
        for m in mask:
            offered = [a for a in range(batch.choices) if m[a]]
            keys = [a for a in offered if a >= batch.shares + batch.folds]
            fold = [a for a in offered if batch.shares <= a < batch.shares + batch.folds]
            pick = fold if fold and rng.random() < 0.3 else keys if keys and rng.random() < 0.3 else offered
            actions.append(rng.choice(pick) if pick and rng.random() < 0.75 else batch.next)
            folds += actions[-1] in fold
            steps += actions[-1] in keys
        batch.step(actions)
        for i in range(turn % 12, count, 12):
            network, found = networks[i], batch.program(i)
            slots, plan, used, each = network.context.slots, [], set(), 0
            for j, layer in enumerate(network.layers):
                form, chosen, own = batch.form(i, j, layer)
                plan.append(layer_lines(layer[0], form, chosen, slots, own))
                used |= {k % slots for k in chosen | own} | {form[1] << q for q in range(form[2])}
                each += len(own)
            shared += len(used - {k % slots for k in chosen}) < each
            assert found["keys"] == len(used), i
            terms = terms_of(plan, slots, [network.context.q - 1 - j for j in range(len(network))])
            peak = peak_memory(network.context.program(terms, len(used))).total / MB
            ops = [t for t in terms if t["role"] == "op"]
            assert found["rotations"] == sum(t["op"] == "rotate" for t in ops), i
            assert found["products"] == sum(t["op"] == "mul" for t in ops), i
            assert found["additions"] == sum(t["op"] == "add" for t in ops), i
            by_id, last, split = {t["id"]: t for t in terms}, None, 0
            for t in ops:
                if t["op"] == "rotate":
                    source = t["operands"][0]
                    split += not by_id[source].get("hoisted") or source != last
                    last = source if by_id[source].get("hoisted") else last
            assert found["decompositions"] == split, (i, found, split)
            assert found["ram"] >= peak * (1 - 1e-9), (i, found, peak)
            above.append(found["ram"] / peak - 1)
            checked += 1
    assert folds > 20 and steps > 50 and shared > 50
    print(f"ok: {checked} networks of 1 to {max(map(len, networks))} layers ({folds} folds, {steps} keys chosen, {shared} with keys that layers "
          f"share), peak RAM never below the estimator's, above it by "
          f"{100 * sorted(above)[len(above) // 2]:.2f}% (median) and {100 * max(above):.2f}% (most)")


if __name__ == "__main__":
    {1: lambda: (generator(), main()), 3: first_layer, 5: whole}[len(sys.argv)](*sys.argv[1:])
