"""The fast layers of the merged agent (layer_env.cpp) against the program a plan compiles to.

    python tests/test_merged_agent.py                               random layers, actions and parameters
    python tests/test_merged_agent.py plan.txt program.json         the operations of a network's first layer, with
                                                                    those the compiler generated for the same plan
"""
import json
import os
import random
import sys
import tempfile

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL")]
from fhe_rl.merged_agent import LayerBatch, context  # noqa: E402
from fhe_rl.rotation_agent import training_layers  # noqa: E402
from fhe_rl.rotation_plan import write  # noqa: E402
from fhe_rl.unified_memory import MB, peak_memory  # noqa: E402


def terms_of(lines, slots, level):
    """planned_matmul (matmul.cpp) on one layer of a plan, sorted as Expr::topological_sort does, with the buffers of
    gen_op_terms_go (gen_func_lattigo.cpp)."""
    nodes = [("input", [], 0)]

    def add(op, operands, steps=0):
        nodes.append((op, operands, steps))
        return len(nodes) - 1

    rotated = lambda c, k: c if k % slots == 0 else add("rotate", [c], k % slots)  # noqa: E731
    _, block, folds = map(int, lines[0].split()[1:])
    items = {k: [tuple(map(int, line.split()[1:])) for line in lines if line.startswith(k + " ")] for k in ("small", "big", "diagonal")}
    small, sums = {0: 0}, {}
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
            t.update(op=op, level=level - (op == "rescale"))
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
    mine = [t for t in terms_of(lines[:ends[1]], program["slot_count"], 5) if t["role"] == "op"]
    theirs = [t for t in program["terms"] if t["role"] == "op"][:len(mine)]
    show = lambda ts: [(t["op"], t.get("steps"), bool(t.get("hoisted"))) for t in ts]  # noqa: E731
    assert show(mine)[:-1] == show(theirs)[:-1], next((i, a, b) for i, (a, b) in enumerate(zip(show(mine), show(theirs))) if a != b)
    print(f"ok: the {len(mine)} operations of the first layer are those of the compiler")


def main(count=200):
    rng, batch = random.Random(3), LayerBatch(count)
    layers = training_layers(count, 11, largest=500)
    contexts = [context(rng, layer[2]) for layer in layers]
    for i, layer in enumerate(layers):
        batch.reset(i, layer, True, contexts[i])
    checked = folds = steps = 0
    worst = 0.0
    for turn in range(9):
        _, mask, _ = batch.observe()
        actions = []
        for m in mask:
            offered = [a for a in range(batch.choices) if m[a]]
            keys = [a for a in offered if a >= batch.shares + batch.folds]
            fold = [a for a in offered if batch.shares <= a < batch.shares + batch.folds]
            pick = fold if fold and rng.random() < 0.3 else keys if keys and rng.random() < 0.3 else offered
            actions.append(rng.choice(pick) if pick else -1)
            folds += actions[-1] in fold
            steps += actions[-1] in keys
        batch.step(actions)
        for i in range(turn % 3, count, 3):
            layer, ctx, found = layers[i], contexts[i], batch.program(i)
            block, k, low, small, big = batch.form(i)
            keys, own = batch.key_steps(i)
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "plan.txt")
                write(path, [layer[:2]], {0: (0, block, k, low, *batch.used(i, layer))}, keys, layer[2], own)
                with open(path) as f:
                    terms = terms_of(f.read().splitlines(), layer[2], ctx.level)
            program = ctx.program(terms, len(keys | own))
            peak = peak_memory(program).total / MB
            ops = [t for t in terms if t["role"] == "op"]
            assert found["rotations"] == sum(t["op"] == "rotate" for t in ops), i
            assert found["products"] == sum(t["op"] == "mul" for t in ops), i
            by_id, last, split = {t["id"]: t for t in terms}, None, 0
            for t in ops:
                if t["op"] == "rotate":
                    source = t["operands"][0]
                    split += not by_id[source].get("hoisted") or source != last
                    last = source if by_id[source].get("hoisted") else last
            assert found["decompositions"] == split, (i, found, split)
            assert found["ram"] >= peak * (1 - 1e-9), (i, found, peak)
            worst = max(worst, found["ram"] / peak - 1)
            checked += 1
    assert folds > 20 and steps > 50
    print(f"ok: {checked} programs ({folds} folds, {steps} keys chosen), peak RAM at most {100 * worst:.2f}% above the estimator's")


if __name__ == "__main__":
    first_layer(*sys.argv[1:]) if len(sys.argv) > 1 else main()
