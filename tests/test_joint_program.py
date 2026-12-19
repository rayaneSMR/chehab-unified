"""Joint plans on real ciphertexts: random small networks (tests/joint_program_network.py, insecure small
parameters, real bootstraps) are rewritten by fhe_rl.joint_program, built, run, and compared with the same
network on plain numbers. Needs Go and the Lattigo module.

    python tests/test_joint_program.py [networks, default 6]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COSTS = ROOT / "benchmarks" / "memory_costs"
TOLERANCE = 2.0 ** -10  # a wrong level, scale or ciphertext gives errors of the order of the values or far above


def run(network: int, work: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "RL"), GOFLAGS="-mod=mod")
    he = work / "he"
    he.mkdir()
    for name in ("go.mod", "go.sum"):
        shutil.copy(COSTS / name, he)
    subprocess.run([sys.executable, ROOT / "tests" / "joint_program_network.py", str(network), work], check=True, env=env)
    subprocess.run([sys.executable, "-m", "fhe_rl.joint_program", work / "mini.json", work / "mini.go",
                    COSTS / "oplatency" / "latency_resnet20_relu.tsv", he / "main.go"],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    program = he / "prog.exe"
    subprocess.run([shutil.which("go") or "go", "build", "-o", program, "."], check=True, env=env, cwd=he)
    out = subprocess.run([program], check=True, capture_output=True, text=True).stdout
    return json.loads(out.split("METRICS ")[1])


if __name__ == "__main__":
    worst = 0.0
    for network in range(1, int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 7):
        with tempfile.TemporaryDirectory() as work:
            got = run(network, Path(work))
        print(f"network {network}: {got['bootstrap_count']} bootstraps, error {got['max_error']:.2g}")
        assert got["bootstrap_count"] > 0 and got["max_error"] < TOLERANCE, network
        worst = max(worst, got["max_error"])
    print(f"worst error {worst:.2g}")
