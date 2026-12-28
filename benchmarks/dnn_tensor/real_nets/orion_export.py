"""Export one of Orion's trained networks (FHE-DNN-Bench, data/models/<id>-<hash>.npz, or data/weights/<id>.pt
for those without a stored input) to the text form the dnn_tensor benchmark reads (--network <file>).

What it does, in order:
1. Recognises the network from its weight names: ResNet-20, AlexNet, VGG-16 (CIFAR-10), MobileNet, ResNet-18
   (Tiny ImageNet), MLP, LeNet-5 or LoLa (MNIST), as defined in Orion's orion/models (resnet.py, alexnet.py,
   vgg.py, mobilenet.py, mlp.py, lenet.py, lola.py).
2. Folds each BatchNorm into the convolution or linear layer before it: w' = w * s and
   b' = beta + s * (b - mu), s = g / sqrt(v + eps), b the layer's own bias (0 if it has none),
   eps = 1e-5 (PyTorch's default).
3. Runs the network in cleartext on the stored input with the exact activation, and checks that it gives
   the stored outputs (the reference of the benchmark). A .pt file has no input: --image takes the one of
   another network of the same data set, and there is no stored output to compare with. This run also gives each activation the range of
   its inputs, which Orion's fit takes from data (here: the one stored input):
   - ReLU: P = ceil(margin * max|x|) (orion/nn/activation.py ReLU.fit, margin 2 from configs/resnet.yml);
     Orion's ReLU is x * step(x / P), step the composite of the three Chebyshev polynomials of
     utils/models/orion_sign_coeffs.json (degrees 15, 15, 27, minimax on [-1, 1]);
   - SiLU: Orion's Chebyshev.fit with degree 127 (the SiLU networks of Orion's Table 2): the interval is
     [low, high] = center -+ margin * half_range of [min x, max x]; if it leaves [-1, 1], the input is
     mapped onto it by x * prescale + constant, prescale = 2 / (high - low),
     constant = -prescale * (low + high) / 2, and the series interpolates SiLU at the degree + 1
     Chebyshev nodes of the first kind (np.polynomial.Chebyshev.fit);
   - x^2 (Orion's Quad): exact, nothing to fit.
4. Runs it again with the activations as the compiled program computes them: these are the outputs the
   compiled program must give.
5. Writes the network: one line per tensor, then the weights.

    python orion_export.py <model.npz | weights.pt> <out.txt> [--sign <orion_sign_coeffs.json>] [--silu]
                           [--image <model.npz>]

--sign is needed for ReLU networks; --silu makes a network that is not one of the MNIST ones use SiLU (the
weights do not say which).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

EPS = 1e-5  # PyTorch BatchNorm default
MARGIN = 2  # Orion configs/resnet.yml, configs/mlp.yml, configs/lola.yml
SILU_DEGREE = 127  # Orion Table 2, SiLU networks


def conv2d(x, w, stride, pad, groups=1):
    """x (Ci, H, W), w (Co, Ci / groups, k, k) -> (Co, Ho, Wo), cross-correlation as in PyTorch."""
    if groups > 1:
        return np.concatenate([conv2d(xg, wg, stride, pad) for xg, wg in zip(np.split(x, groups), np.split(w, groups))])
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


def fold(z, layer, bn):
    """The weights and bias of `layer` with BatchNorm `bn` folded in."""
    w = z[f"w/{layer}.weight"].astype(np.float64)
    b = z[f"w/{layer}.bias"].astype(np.float64) if f"w/{layer}.bias" in z.files else np.zeros(w.shape[0])
    if bn is None:
        return w, b
    g, beta = z[f"w/{bn}.weight"].astype(np.float64), z[f"w/{bn}.bias"].astype(np.float64)
    mu, var = z[f"w/{bn}.running_mean"].astype(np.float64), z[f"w/{bn}.running_var"].astype(np.float64)
    s = g / np.sqrt(var + EPS)
    return w * s.reshape((-1,) + (1,) * (w.ndim - 1)), beta + s * (b - mu)


def architecture(z):
    k = set(z.files)
    if "w/layers.0.0.conv1.weight" in k and "w/layers.0.0.conv3.weight" not in k:
        shape = z["w/conv1.weight"].shape
        if shape == (16, 3, 3, 3):
            return "resnet20"
        if shape == (64, 3, 7, 7) and z["w/linear.weight"].shape == (200, 512):
            return "resnet18"
    if "w/layers.0.conv2.weight" in k:
        return "mobilenet"
    if "w/features.0.conv.0.weight" in k:
        return "alexnet"
    if "w/features.0.weight" in k and "w/classifier.weight" in k:
        return "vgg"
    if "w/fc3.weight" in k:
        return "mlp"
    if "w/conv2.weight" in k and "w/fc1.weight" in k:
        return "lenet"
    if "w/conv1.weight" in k and "w/fc1.weight" in k:
        return "lola"
    raise SystemExit("unknown network: not ResNet-20, ResNet-18 (Tiny ImageNet), AlexNet, VGG, MobileNet, MLP, "
                     "LeNet-5 or LoLa")


class Weights(dict):
    """A .pt state dict under the names of the .npz files."""

    @property
    def files(self):
        return list(self)


def load(path):
    if not path.endswith(".pt"):
        return np.load(path, allow_pickle=False)
    import torch

    # Tensors only, and the version label these files carry (a string).
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    return Weights({f"w/{k}": v.numpy() for k, v in state.items()})


class Net:
    """The network as a list of nodes: (name, op, inputs, attrs)."""

    def __init__(self, z, arch, act):
        self.nodes, self.z, self.act_op = [], z, act
        getattr(self, arch)()

    def resnet20(self):
        self.resnet((3, 32, 32), 1, (16, 32, 64), 3)

    def resnet18(self):  # ResNet18('tiny')
        self.resnet((3, 64, 64), 3, (64, 128, 256, 512), 2)

    def resnet(self, shape, pad, channels, blocks):
        x = self.node("input", [], shape=shape)
        x = self.act(self.conv(x, "conv1", "bn1", 1, pad))
        chans = channels[0]
        for stage, co in enumerate(channels):
            for block in range(blocks):
                stride = 2 if stage > 0 and block == 0 else 1
                p = f"layers.{stage}.{block}"
                out = self.act(self.conv(x, f"{p}.conv1", f"{p}.bn1", stride, 1))
                out = self.conv(out, f"{p}.conv2", f"{p}.bn2", 1, 1)
                short = x
                if stride != 1 or chans != co:
                    short = self.conv(x, f"{p}.shortcut.0", f"{p}.shortcut.1", stride, 0)
                x = self.act(self.node("add", [out, short]))
                chans = co
        x = self.node("avgpool", [x])
        self.output = self.linear(x, "linear", None)

    def alexnet(self):  # orion/models/alexnet.py
        x = self.node("input", [], shape=(3, 32, 32))
        for i, layer in enumerate((64, "M", 192, "M", 384, 256, 256, "A")):
            if layer == "M":
                x = self.node("avgpool", [x], k=2)
            elif layer == "A":  # AdaptiveAvgPool2d((2, 2)) of an 8 x 8 image
                x = self.node("avgpool", [x], k=4)
            else:
                x = self.act(self.conv(x, f"features.{i}.conv.0", f"features.{i}.conv.1", 1, 1))
        for i in range(2):
            x = self.act(self.linear(x, f"classifier.{i}.linear.0", f"classifier.{i}.linear.1"))
        self.output = self.linear(x, "classifier.2", None)

    def vgg(self):  # orion/models/vgg.py, VGG16: a pool is one module, a convolution three
        x, i = self.node("input", [], shape=(3, 32, 32)), 0
        for channels, convs in ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3)):
            for _ in range(convs):
                x = self.act(self.conv(x, f"features.{i}", f"features.{i + 1}", 1, 1))
                i += 3
            x, i = self.node("avgpool", [x], k=2), i + 1
        self.output = self.linear(x, "classifier", None)

    def mobilenet(self):  # orion/models/mobilenet.py
        x = self.node("input", [], shape=(3, 64, 64))
        x = self.act(self.conv(x, "conv1", "bn1", 1, 1))
        channels = 32
        for i, (out, stride) in enumerate(((64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1), (512, 1),
                                           (512, 1), (512, 1), (512, 1), (1024, 2), (1024, 1))):
            x = self.act(self.conv(x, f"layers.{i}.conv1", f"layers.{i}.bn1", stride, 1, groups=channels))
            x = self.act(self.conv(x, f"layers.{i}.conv2", f"layers.{i}.bn2", 1, 0))
            channels = out
        self.output = self.linear(self.node("avgpool", [x]), "linear", None)

    def mlp(self):  # orion/models/mlp.py
        x = self.node("input", [], shape=(1, 28, 28))
        x = self.act(self.linear(x, "fc1", "bn1"))
        x = self.act(self.linear(x, "fc2", "bn2"))
        self.output = self.linear(x, "fc3", None)

    def lenet(self):  # orion/models/lenet.py
        x = self.node("input", [], shape=(1, 28, 28))
        x = self.act(self.conv(x, "conv1", "bn1", 2, 2))
        x = self.act(self.conv(x, "conv2", "bn2", 2, 2))
        x = self.act(self.linear(x, "fc1", "bn3"))
        self.output = self.linear(x, "fc2", None)

    def lola(self):  # orion/models/lola.py
        x = self.node("input", [], shape=(1, 28, 28))
        x = self.act(self.conv(x, "conv1", "bn1", 2, 0))
        x = self.act(self.linear(x, "fc1", "bn2"))
        self.output = self.linear(x, "fc2", None)

    def node(self, op, inputs, **attrs):
        name = f"t{len(self.nodes)}"
        self.nodes.append((name, op, inputs, attrs))
        return name

    def conv(self, x, conv, bn, stride, pad, groups=1):
        w, b = fold(self.z, conv, bn)
        return self.node("conv", [x], weight=w, bias=b, stride=stride, pad=pad, groups=groups)

    def linear(self, x, layer, bn):
        w, b = fold(self.z, layer, bn)
        return self.node("linear", [x], weight=w, bias=b)

    def act(self, x):
        return self.node(self.act_op, [x])

    def run(self, image, act):
        """Values of every node; act(name, x) gives the activation's output."""
        val = {}
        for name, op, inputs, a in self.nodes:
            args = [val[i] for i in inputs]
            if op == "input":
                v = image
            elif op == "conv":
                v = conv2d(args[0], a["weight"], a["stride"], a["pad"], a["groups"]) + a["bias"][:, None, None]
            elif op in ("relu", "silu", "quad"):
                v = act(name, args[0])
            elif op == "add":
                v = args[0] + args[1]
            elif op == "avgpool":
                c, h, w = args[0].shape
                k = a.get("k", h)  # the whole image by default
                v = args[0].reshape(c, h // k, k, w // k, k).mean(axis=(2, 4))
            elif op == "linear":
                v = a["weight"] @ args[0].ravel() + a["bias"]  # ravel: PyTorch's flatten, (c, h, w) order
            val[name] = v
        return val


def step(x, coeffs):
    """Orion's composite: p3(p2(p1(x))), each a Chebyshev series on [-1, 1]."""
    for c in coeffs:
        x = np.polynomial.chebyshev.chebval(x, c)
    return x


def silu(x):
    return x / (1 + np.exp(-x))


def fit_silu(lo, hi):
    """Orion's Chebyshev.fit for SiLU on the inputs' range [lo, hi]: (prescale, constant, coefficients)."""
    center, half = (lo + hi) / 2, (hi - lo) / 2
    low, high = center - MARGIN * half, center + MARGIN * half
    nodes = np.polynomial.chebyshev.chebpts1(SILU_DEGREE + 1)
    prescale, constant, evals = 1.0, 0.0, nodes
    if low < -1 or high > 1:
        prescale = 2 / (high - low)
        constant = -prescale * (low + high) / 2
        evals = (nodes + 1) * (high - low) / 2 + low
    return prescale, constant, np.polynomial.Chebyshev.fit(nodes, silu(evals), SILU_DEGREE).coef


def numbers(values):
    return " ".join(repr(float(v)) for v in np.ravel(values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--sign", help="orion_sign_coeffs.json (ReLU networks)")
    ap.add_argument("--silu", action="store_true", help="the network uses SiLU")
    ap.add_argument("--image", help="for a .pt file: the .npz whose stored input is the test image")
    args = ap.parse_args()
    z = load(args.npz)
    arch = architecture(z)
    act = "quad" if arch in ("mlp", "lenet", "lola") else ("silu" if args.silu else "relu")
    coeffs = []
    if act == "relu":
        if not args.sign:
            raise SystemExit("a ReLU network needs --sign <orion_sign_coeffs.json>")
        with open(args.sign) as f:
            coeffs = [np.array([float(c) for c in cs]) for cs in json.load(f)["coeffs"]]
    if "inputs" in z.files:
        image, reference = z["inputs"][0].astype(np.float64), z["outputs"][0].astype(np.float64)
    elif args.image:
        image, reference = np.load(args.image, allow_pickle=False)["inputs"][0].astype(np.float64), None
    else:
        raise SystemExit("this file has no stored input: give one with --image")
    export(Net(z, arch, act), arch, act, coeffs, image, reference, args.out)


def export(net, arch, act, coeffs, image, reference, out):
    lo, hi = {}, {}

    def exact(name, x):
        lo[name], hi[name] = float(x.min()), float(x.max())
        if act == "relu":
            return np.maximum(x, 0)
        return silu(x) if act == "silu" else x * x

    clear = net.run(image, exact)[net.output]
    if reference is None:
        print(f"{arch} {act}: no stored outputs to compare with")
    else:
        err = float(np.abs(clear - reference).max())
        print(f"{arch} {act}, exact activation vs stored outputs: max |diff| = {err:.3g} "
              f"(outputs up to {np.abs(reference).max():.3g})")
        if err > 1e-3 * max(1.0, float(np.abs(reference).max())):
            raise SystemExit("the cleartext network does not reproduce the stored outputs")

    scale = {n: (math.ceil(MARGIN * max(-lo[n], hi[n])) if MARGIN * max(-lo[n], hi[n]) > 1 else 1) for n in lo}
    fits = {n: fit_silu(lo[n], hi[n]) for n in lo} if act == "silu" else {}

    def compiled(name, x):
        if act == "relu":
            p = scale[name]
            return p * (x / p) * step(x / p, coeffs)
        if act == "silu":
            prescale, constant, c = fits[name]
            return np.polynomial.chebyshev.chebval(x * prescale + constant, c)
        return x * x

    approx = net.run(image, compiled)[net.output]
    print(f"activation as compiled vs exact: max |diff| = {float(np.abs(approx - clear).max()):.3g}; "
          f"class {int(approx.argmax())} vs {int(clear.argmax())}")

    with open(out, "w", newline="\n") as f:
        f.write("# network exported by orion_export.py\n")
        for cs in coeffs:
            f.write("sign " + numbers(cs) + "\n")
        for name, op, inputs, a in net.nodes:
            if op == "input":
                f.write(f"{name} input {' '.join(map(str, a['shape']))}\n")
            elif op == "conv":
                w = a["weight"]
                f.write(f"{name} conv {inputs[0]} {w.shape[0]} {w.shape[1]} {w.shape[2]} {a['stride']} {a['pad']}"
                        + (f" {a['groups']}" if a["groups"] > 1 else "") + "\n")
                f.write(numbers(w) + "\n" + numbers(a["bias"]) + "\n")
            elif op == "relu":
                f.write(f"{name} relu {inputs[0]} {scale[name]}\n")
            elif op == "silu":
                prescale, constant, c = fits[name]
                f.write(f"{name} chebyshev {inputs[0]} {prescale!r} {constant!r}\n{numbers(c)}\n")
            elif op == "quad":
                f.write(f"{name} quad {inputs[0]}\n")
            elif op == "add":
                f.write(f"{name} add {inputs[0]} {inputs[1]}\n")
            elif op == "avgpool":
                f.write(f"{name} avgpool {inputs[0]}" + (f" {a['k']}" if "k" in a else "") + "\n")
            elif op == "linear":
                w = a["weight"]
                f.write(f"{name} linear {inputs[0]} {w.shape[0]} {w.shape[1]}\n")
                f.write(numbers(w) + "\n" + numbers(a["bias"]) + "\n")
        f.write(f"output {net.output}\n")
        f.write("image " + numbers(image) + "\n")
        f.write("expected " + numbers(approx) + "\n")
    extra = f", ReLU scales {sorted(set(scale.values()))}" if act == "relu" else ""
    if act == "silu":
        extra = ", SiLU prescales " + " ".join(f"{fits[n][0]:.3g}" for n in fits)
    print(f"wrote {out}: {len(net.nodes)} nodes{extra}")


if __name__ == "__main__":
    main()
