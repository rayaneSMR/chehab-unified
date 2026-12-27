"""Export one of Orion's trained networks (FHE-DNN-Bench, data/models/<id>-<hash>.npz) to the text form
the dnn_tensor benchmark reads (--network <file>).

What it does, in order:
1. Folds each BatchNorm into the convolution before it: w' = w * g / sqrt(v + eps), and a bias
   b' = beta - g * mu / sqrt(v + eps) (eps = 1e-5, PyTorch's default).
2. Runs the network in cleartext on the stored input with the exact ReLU, and checks that it gives the
   stored outputs (the reference of the benchmark). The largest |input| of each ReLU there sets its scale
   P = ceil(margin * max|x|) (Orion, orion/nn/activation.py ReLU.fit, margin 2 from configs/resnet.yml).
3. Runs it again with Orion's ReLU, x * step(x / P), step the composite of the three Chebyshev
   polynomials of utils/models/orion_sign_coeffs.json (degrees 15, 15, 27, minimax on [-1, 1]): these are
   the outputs the compiled program must give.
4. Writes the network: one line per tensor, then the weights.

Only ResNet-20 (CIFAR-10, BasicBlock) is described here.

    python orion_export.py <model.npz> <orion_sign_coeffs.json> <out.txt>
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

EPS = 1e-5  # PyTorch BatchNorm2d default
MARGIN = 2  # Orion configs/resnet.yml


def conv2d(x, w, stride, pad):
    """x (Ci, H, W), w (Co, Ci, k, k) -> (Co, Ho, Wo), cross-correlation as in PyTorch."""
    ci, h, wd = x.shape
    co, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    ho, wo = (h + 2 * pad - k) // stride + 1, (wd + 2 * pad - k) // stride + 1
    out = np.zeros((co, ho, wo))
    for i in range(k):
        for j in range(k):
            patch = xp[:, i:i + stride * ho:stride, j:j + stride * wo:stride]  # (Ci, Ho, Wo)
            out += np.einsum("oc,chw->ohw", w[:, :, i, j], patch)
    return out


def fold(z, conv, bn):
    w = z[f"w/{conv}.weight"].astype(np.float64)
    g, beta = z[f"w/{bn}.weight"].astype(np.float64), z[f"w/{bn}.bias"].astype(np.float64)
    mu, var = z[f"w/{bn}.running_mean"].astype(np.float64), z[f"w/{bn}.running_var"].astype(np.float64)
    s = g / np.sqrt(var + EPS)
    return w * s[:, None, None, None], beta - s * mu


class Net:
    """The ResNet-20 graph as a list of nodes: (name, op, inputs, attrs)."""

    def __init__(self, z):
        self.nodes, self.z = [], z
        x = self.node("input", [], shape=(3, 32, 32))
        x = self.relu(self.conv(x, "conv1", "bn1", 1, 1))
        chans = 16
        for stage, co in enumerate((16, 32, 64)):
            for block in range(3):
                stride = 2 if stage > 0 and block == 0 else 1
                p = f"layers.{stage}.{block}"
                out = self.relu(self.conv(x, f"{p}.conv1", f"{p}.bn1", stride, 1))
                out = self.conv(out, f"{p}.conv2", f"{p}.bn2", 1, 1)
                short = x
                if stride != 1 or chans != co:
                    short = self.conv(x, f"{p}.shortcut.0", f"{p}.shortcut.1", stride, 0)
                x = self.relu(self.node("add", [out, short]))
                chans = co
        x = self.node("avgpool", [x])
        w, b = z["w/linear.weight"].astype(np.float64), z["w/linear.bias"].astype(np.float64)
        x = self.node("linear", [x], weight=w, bias=b)
        self.output = x

    def node(self, op, inputs, **attrs):
        name = f"t{len(self.nodes)}"
        self.nodes.append((name, op, inputs, attrs))
        return name

    def conv(self, x, conv, bn, stride, pad):
        w, b = fold(self.z, conv, bn)
        return self.node("conv", [x], weight=w, bias=b, stride=stride, pad=pad)

    def relu(self, x):
        return self.node("relu", [x])

    def run(self, image, relu):
        """Values of every node; relu(name, x) gives the activation's output."""
        val = {}
        for name, op, inputs, a in self.nodes:
            args = [val[i] for i in inputs]
            if op == "input":
                v = image
            elif op == "conv":
                v = conv2d(args[0], a["weight"], a["stride"], a["pad"]) + a["bias"][:, None, None]
            elif op == "relu":
                v = relu(name, args[0])
            elif op == "add":
                v = args[0] + args[1]
            elif op == "avgpool":
                v = args[0].mean(axis=(1, 2))
            elif op == "linear":
                v = a["weight"] @ args[0] + a["bias"]
            val[name] = v
        return val


def step(x, coeffs):
    """Orion's composite: p3(p2(p1(x))), each a Chebyshev series on [-1, 1]."""
    for c in coeffs:
        x = np.polynomial.chebyshev.chebval(x, c)
    return x


def main(argv):
    npz, sign_json, out = argv
    z = np.load(npz, allow_pickle=False)
    with open(sign_json) as f:
        sign = json.load(f)
    coeffs = [np.array([float(c) for c in cs]) for cs in sign["coeffs"]]
    image, reference = z["inputs"][0].astype(np.float64), z["outputs"][0].astype(np.float64)
    net = Net(z)

    absmax = {}

    def exact(name, x):
        absmax[name] = float(np.abs(x).max())
        return np.maximum(x, 0)

    clear = net.run(image, exact)[net.output]
    err = float(np.abs(clear - reference).max())
    print(f"exact ReLU vs stored outputs: max |diff| = {err:.3g} (outputs up to {np.abs(reference).max():.3g})")
    if err > 1e-3 * max(1.0, float(np.abs(reference).max())):
        raise SystemExit("the cleartext network does not reproduce the stored outputs")
    scale = {n: (math.ceil(MARGIN * m) if MARGIN * m > 1 else 1) for n, m in absmax.items()}

    def orion(name, x):
        p = scale[name]
        return p * (x / p) * step(x / p, coeffs)

    approx = net.run(image, orion)[net.output]
    print(f"Orion ReLU vs exact: max |diff| = {float(np.abs(approx - clear).max()):.3g}; "
          f"class {int(approx.argmax())} vs {int(reference.argmax())}")

    with open(out, "w") as f:
        f.write("# network exported by orion_export.py\n")
        for cs in coeffs:
            f.write("sign " + " ".join(repr(float(c)) for c in cs) + "\n")
        for name, op, inputs, a in net.nodes:
            if op == "input":
                f.write(f"{name} input {' '.join(map(str, a['shape']))}\n")
            elif op == "conv":
                w = a["weight"]
                f.write(f"{name} conv {inputs[0]} {w.shape[0]} {w.shape[1]} {w.shape[2]} {a['stride']} {a['pad']}\n")
                f.write(" ".join(repr(float(v)) for v in w.ravel()) + "\n")
                f.write(" ".join(repr(float(v)) for v in a["bias"]) + "\n")
            elif op == "relu":
                f.write(f"{name} relu {inputs[0]} {scale[name]}\n")
            elif op == "add":
                f.write(f"{name} add {inputs[0]} {inputs[1]}\n")
            elif op == "avgpool":
                f.write(f"{name} avgpool {inputs[0]}\n")
            elif op == "linear":
                w = a["weight"]
                f.write(f"{name} linear {inputs[0]} {w.shape[0]} {w.shape[1]}\n")
                f.write(" ".join(repr(float(v)) for v in w.ravel()) + "\n")
                f.write(" ".join(repr(float(v)) for v in a["bias"]) + "\n")
        f.write(f"output {net.output}\n")
        f.write("image " + " ".join(repr(float(v)) for v in image.ravel()) + "\n")
        f.write("expected " + " ".join(repr(float(v)) for v in approx) + "\n")
    print(f"wrote {out}: {len(net.nodes)} nodes, ReLU scales {sorted(set(scale.values()))}")


if __name__ == "__main__":
    main(sys.argv[1:])
