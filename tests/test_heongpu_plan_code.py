"""The generated HEonGPU program that follows a memory plan, compiled against a stand-in for the library
(tests/heongpu_stub) and run on the CPU: right result, data on the GPU when it is used, memory as planned.
It shows that the plan is followed, not that the real library accepts the code: this needs a GPU."""
import gzip
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "RL"))
from fhe_rl import memory_planner as mp                      # noqa: E402
from fhe_rl.heongpu_plan_code import _with_known_inputs, planned_code            # noqa: E402

GXX = shutil.which("g++")
CASES = sorted(ROOT.glob("tests/heongpu_plan_programs/*.json.gz"))      # generated programs with their exports
pytestmark = pytest.mark.skipif(GXX is None, reason="needs g++")


def read(path):
    return gzip.open(path, "rt", encoding="utf-8").read()


def run(code, folder, name, repetitions=2):
    constants = folder / "constants.bin"
    if not constants.exists():               # any values do: the program checks itself against the same ones
        count, per = 6000, 40
        slots = [(7 * k + 13 * j) % 4096 for k in range(count) for j in range(per)]
        values = [((k * 31 + j * 17) % 19 - 9) / 19 for k in range(count) for j in range(per)]
        constants.write_bytes(struct.pack("<Q", count) + struct.pack(f"<{count + 1}Q", *range(0, per * (count + 1), per))
                              + struct.pack(f"<{len(slots)}I", *slots) + struct.pack(f"<{len(values)}d", *values))
    code = re.sub(r'const char\* path = "[^"]*";', lambda m: f'const char* path = "{constants.as_posix()}";', code)
    # the real sampler polls; here the pool keeps its exact peak
    code = code.replace("sampler.peak_used.exchange(0)", "heongpu::MemoryPool::instance().peak; heongpu::MemoryPool::instance().peak = heongpu::MemoryPool::instance().used")
    code = code.replace("    cudaDeviceSynchronize();\n    auto t_dec_start", '    std::cout << "circuit_peak " << heongpu::MemoryPool::instance().peak << "\\n";\n    auto t_dec_start')
    # a program without a reference to check itself against: its whole outputs are compared with the original's
    code = code.replace("        encoder.decode(out, pt_out);\n", """        encoder.decode(out, pt_out);
        { double sum = 0; for (std::size_t i = 0; i < out.size(); ++i) sum += out[i] * static_cast<double>(i % 97 + 1);
          std::cout << "OUT " << name << " " << std::setprecision(12) << sum << "\\n"; }
""")
    source, program = folder / f"{name}.cpp", folder / f"{name}.exe"
    source.write_text(code, encoding="utf-8")
    subprocess.run([GXX, "-std=c++17", "-O0", "-w", "-static", "-I", str(ROOT / "tests/heongpu_stub"), str(source), "-o", str(program)],
                   check=True, capture_output=True, text=True)
    done = subprocess.run([str(program), "-repetitions", str(repetitions)], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-300:]
    metrics = json.loads(re.search(r"BENCHMARK_METRICS (\{.*\})", done.stdout)[1])
    outputs = {n: float(v) for n, v in re.findall(r"OUT (\S+) (\S+)", done.stdout)}
    assert outputs
    return metrics["max_abs_error"] or 0.0, outputs, int(re.search(r"circuit_peak (\d+)", done.stdout)[1]) / mp.MB


@pytest.mark.parametrize("techniques", ["", "cut,order,store,prefetch", "cut,order,store,group,prefetch"],
                         ids=["simple", "all", "group"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name.split(".")[0])
def test_follows_the_plan(case, techniques, tmp_path):
    source, program = read(str(case).replace(".json.gz", ".cu.gz")), json.loads(read(case))
    prepared = mp.prepare(program, techniques=techniques)
    fixed = mp.prepare(program, techniques="order,group").model.fixed / mp.MB      # not counted by the stand-in
    error, expected, _ = run(_with_known_inputs(source, program), tmp_path, "before", 1)
    assert error < 1e-6                      # it overwrites its inputs: it can only run once
    for n, budget in enumerate((prepared.m_min, 1.5 * prepared.m_min)):
        plan = mp.make_plan(prepared, budget, with_actions=True)
        if plan.schedule is None:
            continue                         # the program as it is fits
        error, outputs, peak = run(planned_code(source, program, prepared, plan), tmp_path, f"plan{n}")
        assert error < 1e-6
        assert outputs == pytest.approx(expected, rel=1e-6, abs=1e-6)
        print(f"budget {budget:.2f} planned {plan.peak:.2f} counted {fixed + peak:.2f} MB")
        assert fixed + peak <= budget * 1.001
