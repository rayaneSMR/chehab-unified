"""Layers over several ciphertexts: small random networks whose tensors do not fit one ciphertext are exported
as orion_export.py does, compiled, and evaluated in plain arithmetic slot by slot (fhe_rl.program_eval)
against the network itself.

    python tests/test_multi_ciphertext.py [--runner <dnn_tensor_benchmarks_runner_bin>]
"""
import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "RL"), str(ROOT / "benchmarks" / "dnn_tensor" / "real_nets")]
import orion_export  # noqa: E402
from fhe_rl.program_eval import evaluate, read_network_io  # noqa: E402

# The composite sign is long; two short polynomials exercise the same code.
SIGN = [np.array([0.0, 1.2, 0.0, -0.2]), np.array([0.5, 0.6, 0.0, -0.1])]


class Small(orion_export.Net):
    """The networks of this test, with random weights."""

    def __init__(self, arch, act):
        self.random = np.random.default_rng(sum(map(ord, arch)))
        super().__init__(None, arch, act)

    def conv(self, x, co, ci, k, stride, pad, groups=1):
        w = self.random.uniform(-1, 1, (co, ci // groups, k, k)) / (ci // groups * k * k)
        return self.node("conv", [x], weight=w, bias=self.random.uniform(-0.2, 0.2, co), stride=stride, pad=pad,
                         groups=groups)

    def linear(self, x, out, inputs):
        return self.node("linear", [x], weight=self.random.uniform(-1, 1, (out, inputs)) / inputs ** 0.5,
                         bias=self.random.uniform(-0.2, 0.2, out))

    def depthwise(self):  # 8,192 slots: 1 -> 2 -> 1 ciphertexts, a stride and groups
        x = self.act(self.conv(self.node("input", [], shape=(3, 32, 32)), 16, 3, 3, 1, 1))
        x = self.act(self.conv(x, 16, 16, 3, 2, 1, groups=16))
        self.output = self.linear(x, 10, 16 * 16 * 16)

    def residual(self):  # 8,192 slots: 1 -> 2 -> 4 -> 1, a sum of tensors of 4, a pool with a stride
        x = self.act(self.conv(self.node("input", [], shape=(3, 32, 32)), 16, 3, 3, 1, 1))
        y = self.node("add", [self.conv(x, 32, 16, 1, 1, 0), self.conv(x, 32, 16, 3, 1, 1)])
        x = self.act(self.node("avgpool", [y], k=2))
        self.output = self.linear(x, 10, 32 * 16 * 16)

    def bootstrapped(self):  # 32,768 slots: activations and bootstraps on 2 ciphertexts
        x = self.act(self.conv(self.node("input", [], shape=(3, 32, 32)), 64, 3, 3, 1, 1))
        x = self.act(self.conv(x, 64, 64, 3, 1, 1, groups=64))
        x = self.act(self.conv(x, 64, 64, 1, 2, 0, groups=32))
        self.output = self.linear(self.node("avgpool", [x]), 10, 64)


# network, activation, benchmark whose parameters it takes, bootstrap placement
CASES = [("depthwise", "quad", "lola", None), ("residual", "quad", "lenet", None),
         ("bootstrapped", "relu", "resnet20", "orion"), ("bootstrapped", "silu", "resnet20", "orion"),
         ("bootstrapped", "relu", "resnet20", "optimal"), ("bootstrapped", "relu", "resnet20", "lazy")]


def export(case, work: Path):
    name, act = case[:2]
    work.mkdir()
    net = Small(name, act)
    image = np.random.default_rng(0).uniform(-1, 1, (3, 32, 32))
    with contextlib.redirect_stdout(io.StringIO()):
        orion_export.export(net, name, act, SIGN if act == "relu" else [], image, None, str(work / "net.txt"))


def run(case, runner: Path, work: Path):
    bench, placement = case[2:4]
    args = [str(runner), "--benchmark", f"{bench}_orion", "--network", "net.txt", "--optimizer", "none", "--backend",
            "lattigo", "--export-program", "p.json", "--export-values"]
    if placement:
        args += ["--bootstrap-placement", placement]
    done = subprocess.run(args, cwd=work, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{case}: {done.stdout[-500:]}{done.stderr[-500:]}")
    image, expected = read_network_io(str(work / "net.txt"))
    with open(work / "p.json") as f:
        program = json.load(f)
    (out,) = evaluate(program, str(work / "p.json.values"), {"image": image}).values()
    error = float(np.abs(out[:len(expected)] - expected).max() / np.abs(expected).max())
    ops = [t["op"] for t in program["terms"] if t["role"] == "op"]
    return error, ops.count("bootstrap"), ops.count("rotate"), sum(t["role"] == "const" for t in program["terms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", type=Path,
                    default=ROOT / "build" / "benchmarks" / "dnn_tensor" / "dnn_tensor_benchmarks_runner_bin")
    args = ap.parse_args()
    failed = 0
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(3) as pool:
        for i, case in enumerate(CASES):
            export(case, Path(tmp) / str(i))
        jobs = [pool.submit(run, case, args.runner, Path(tmp) / str(i)) for i, case in enumerate(CASES)]
        for case, job in zip(CASES, jobs):
            error, boots, rotations, weights = job.result()
            ok = error < 1e-4  # the exported constants are float32
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {case[0]} {case[1]} {case[3] or ''}: error {error:.1e}, {boots} bootstraps, "
                  f"{rotations} rotations, {weights} constants", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
