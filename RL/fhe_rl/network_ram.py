"""What a compiled network needs in RAM besides its linear layers: activations, shortcuts, bootstrapping.

    python -m fhe_rl.network_ram name=program.json ...     adds the networks to datasets/rotation_layers/outside.json

`program.json` is what the compiler exports (--export-program), with any rotations: nothing here depends on them. The
merged agent adds these numbers to the RAM of the linear layers, so that its budget is one for the whole program.
"""
import json
import os
import sys

from .unified_memory import Lattigo, load

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "rotation_layers", "outside.json")


def outside(program):
    """constants: the plaintexts that are not weights of the linear layers. live: the most ciphertexts in use at once
    outside the linear layers. carried: the most that wait during a linear layer (a shortcut). twins: for each layer, the
    one before that reads the same ciphertext, or -1. A linear layer is a rescale and what leads to it: sums and rotations
    of products by weights, then rotations of the layer's input. Activations have no rotation."""
    terms = program["terms"]
    by_id, ops = {t["id"]: t for t in terms}, [t for t in terms if t["role"] == "op"]
    cipher = {t["id"]: [o for o in t["operands"] if by_id[o]["type"] == "cipher"] for t in ops}
    at, last = {t["id"]: i for i, t in enumerate(ops)}, {}
    for i, t in enumerate(ops):
        last.update({o: i for o in cipher[t["id"]] if o in at})
    last.update({t["id"]: len(ops) for t in ops if t.get("output")})
    inside, layers, weights = set(), [], set()
    for t in ops:
        if t["op"] != "rescale":
            continue
        found, source, todo = {t["id"]}, None, [(o, False) for o in cipher[t["id"]]]
        while todo:
            i, input_side = todo.pop()
            op = by_id[i].get("op")
            product = op == "mul" and len(cipher[i]) == 1
            if op == "rotate" or not input_side and (product or op == "add" and len(cipher[i]) == 2):
                if i not in found:
                    found.add(i)
                    todo += [(o, input_side or product) for o in cipher[i]]
            elif input_side:
                source = i
        if any(by_id[i]["op"] == "rotate" for i in found):
            inside |= found - {t["id"]}
            layers.append((t["id"], source, min(at[i] for i in found), at[t["id"]]))
            weights |= {o for i in found if by_id[i]["op"] == "mul" for o in by_id[i]["operands"] if by_id[o]["type"] != "cipher"}
    layers.sort()  # as the network was written
    results = [(at[i], end) for i, end in last.items() if i not in inside]
    # In use at an operation: what was made before it and is read by it or later, and its result if none of them ends there.
    change, ends = [0] * (len(ops) + 2), [0] * (len(ops) + 1)
    for first, end in results:
        change[first + 1] += 1
        change[end + 1] -= 1
        ends[end] += 1
    live = most = 0
    for i, t in enumerate(ops):
        live += change[i]
        if t["id"] not in inside:
            most = max(most, live + (not ends[i]))
    seen, twins = {}, []
    for j, (_, source, _, _) in enumerate(layers):
        twins.append(seen.get(source, -1))
        seen[source] = j
    return {"constants": sum(t["role"] == "const" for t in terms) - len(weights), "live": most,
            "carried": max((sum(first < start and end > stop for first, end in results) for _, _, start, stop in layers), default=0),
            "twins": twins, "params": program["params"] if program["params"]["bootstrap"] else None}


_boot = {}


def words(about, plaintext):
    """`outside` as layer_env.cpp takes it, `plaintext` being the words of one: what is held during the whole program, the
    size of a ciphertext's buffer (a bootstrap returns a larger one), what a bootstrap adds while it runs, what only the
    setup needs, and the numbers of ciphertexts carried and in use."""
    params = about["params"]
    key = json.dumps(params)
    if params and key not in _boot:
        terms = [{"id": 0, "role": "input", "type": "cipher", "label": "x", "object": 0, "operands": []},
                 {"id": 1, "role": "op", "type": "cipher", "op": "bootstrap", "operands": [0], "object": 1, "output": True}]
        program = {"format": "chehab-program/1", "backend": "lattigo", "slot_count": 1 << (params["log_n"] - 1),
                   "params": params, "rotation_steps": [], "terms": terms}
        profile = Lattigo()
        ring = profile.ring(program)
        with_boot = sum(profile.setup(program, ring).values())
        setup = profile.setup_transient(program, ring)
        out, during = profile.operation(terms[1], {t["id"]: t for t in terms}, ring, ring.max_level, {0: ring.max_level},
                                        None, {0: ring.ciphertext(ring.max_level)})
        plain = Lattigo()
        without = sum(plain.setup({**program, "terms": terms[:1]}, ring).values())
        _boot[key] = with_boot - without, out, during, setup
    held, out, during, setup = _boot[key] if params else (0, 0, 0, 0)
    # The constants stay encoded during the whole circuit, but are not there yet during the setup.
    return [held, out, during + about["constants"] * plaintext, setup, about["carried"], about["live"]]


def stored():
    with open(FILE) as f:
        return json.load(f)


if __name__ == "__main__":
    found = stored() if os.path.exists(FILE) else {}
    for item in sys.argv[1:]:
        name, path = item.split("=", 1)
        found[name] = outside(load(path))
        print(name, {k: v for k, v in found[name].items() if k != "params"})
    with open(FILE, "w", newline="\n") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in found.items()) + "\n}\n")
