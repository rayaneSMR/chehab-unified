"""A network as the merged agent sees it: the steps between its input and its output, and the RAM of its bootstrapping.

    python -m fhe_rl.network_steps resnet20_silu=network.txt ...     adds networks to datasets/rotation_layers/networks.json

`network.txt` is the file the compiler reads (benchmarks/dnn_tensor/real_nets/orion_export.py). A step is (kind, a, b, c), a and b
being the numbers of the steps it reads (-1: the input):

    LINEAR      a, the number of the layer, whether it adds a bias      convolution, full matrix or average pooling
    SCALING     a, 0, whether it adds a constant                        brings the values into [-1, 1]
    POLYNOMIAL  a, its number, the slots it covers                      a Chebyshev polynomial
    SQUARING    a
    PRODUCT     a, b, the whole number that multiplies it by additions  of two ciphertexts
    SUM         a, b                                                    a shortcut
"""
import json
import os
import sys

from .exec_cost import bootstrap_cost
from .unified_memory import Lattigo

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "rotation_layers", "networks.json")
LINEAR, SCALING, POLYNOMIAL, SQUARING, PRODUCT, SUM = range(6)
# The compiler's parameters for the networks that bootstrap (get_orion_ckks_params, dnn_tensor_benchmarks.cpp).
BOOTSTRAPPING = {"scheme": "ckks", "log_n": 16, "log_q": [55] + [40] * 10, "log_p": [60] * 3, "log_p_boot": [60] * 8, "log_scale": 40,
                 "bootstrap": True, "ring_type": "standard", "log_slots": -1}


class Steps:
    """The steps of a network, written one after another."""

    def __init__(self):
        self.steps, self.polynomials, self.layers = [], [], 0

    def add(self, kind, a, b=0, c=0):
        self.steps.append((kind, a, b, c))
        return len(self.steps) - 1

    def linear(self, x, bias=True):
        self.layers += 1
        return self.add(LINEAR, x, self.layers - 1, int(bias))

    def polynomial(self, x, coefficients):
        self.polynomials.append(list(coefficients))
        return self.add(POLYNOMIAL, x, len(self.polynomials) - 1)

    def relu(self, x, sign, bound=2):
        """x times the sign of x, a composition of polynomials; x is divided by `bound`, a whole number, before, and the
        result multiplied by it after (orion_relu, matmul.cpp)."""
        x = y = self.add(SCALING, x) if bound != 1 else x
        for coefficients in sign:
            y = self.polynomial(y, coefficients)
        return self.add(PRODUCT, x, y, bound)

    def silu(self, x, coefficients):
        return self.polynomial(self.add(SCALING, x, 0, 1), coefficients)


def read(path):
    net, at, sign = Steps(), {}, []
    with open(path) as f:
        for line in f:
            name, _, rest = line.partition(" ")
            if name == "sign":
                sign.append([float(v) for v in rest.split()])
            if not (name[0] == "t" and name[1:].isdigit()):
                continue
            op, *args = rest.split()
            x = at.get(args[0])
            if op == "input":
                at[name] = -1
            elif op in ("conv", "linear", "avgpool"):
                at[name] = net.linear(x, op != "avgpool")
            elif op == "relu":
                at[name] = net.relu(x, sign, int(args[1]))
            elif op == "chebyshev":
                if float(args[1]) == 1 or float(args[2]) == 0:
                    raise ValueError(f"{path}: a polynomial without scaling or constant: {name}")
                at[name] = net.silu(x, [float(v) for v in next(f).split()])
            elif op == "quad":
                at[name] = net.add(SQUARING, x)
            elif op == "add":
                at[name] = net.add(SUM, x, at[args[1]])
            else:
                raise ValueError(f"{path}: unknown operation {op}")
    return net


def stored(name):
    with open(FILE) as f:
        found = json.load(f)[name]
    net = Steps()
    net.steps, net.polynomials = [tuple(s) for s in found["steps"]], [found["coefficients"][i] for i in found["polynomials"]]
    net.layers = sum(s[0] == LINEAR for s in net.steps)
    return net


_boot = None


def bootstrapping():
    """What it needs: the words held during the whole program, those of the ciphertext it returns, those it adds while it runs, those
    that only its setup needs; and its cost in modular multiplications."""
    global _boot
    if _boot is None:
        terms = [{"id": 0, "role": "input", "type": "cipher", "label": "x", "object": 0, "operands": []},
                 {"id": 1, "role": "op", "type": "cipher", "op": "bootstrap", "operands": [0], "object": 1, "output": True}]
        program = {"format": "chehab-program/1", "backend": "lattigo", "slot_count": 1 << (BOOTSTRAPPING["log_n"] - 1),
                   "params": BOOTSTRAPPING, "rotation_steps": [], "terms": terms}
        profile = Lattigo()
        ring = profile.ring(program)
        held = sum(profile.setup(program, ring).values())
        setup = profile.setup_transient(program, ring)
        out, during = profile.operation(terms[1], {t["id"]: t for t in terms}, ring, ring.max_level, {0: ring.max_level},
                                        None, {0: ring.ciphertext(ring.max_level)})
        held -= sum(Lattigo().setup({**program, "terms": terms[:1]}, ring).values())
        _boot = [held, out, during, setup, bootstrap_cost(program)]
    return _boot


if __name__ == "__main__":
    found = {}
    if os.path.exists(FILE):
        with open(FILE) as f:
            found = json.load(f)
    for item in sys.argv[1:]:
        name, path = item.split("=", 1)
        net, different = read(path), []
        for p in net.polynomials:
            if p not in different:
                different.append(p)
        found[name] = {"steps": net.steps, "coefficients": different, "polynomials": [different.index(p) for p in net.polynomials]}
        print(f"{name}: {len(net.steps)} steps, {net.layers} linear layers, {len(net.polynomials)} polynomials")
    with open(FILE, "w", newline="\n") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in found.items()) + "\n}\n")
