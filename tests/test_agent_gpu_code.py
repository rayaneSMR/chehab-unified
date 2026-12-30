"""The plan of an agent, written in the HEonGPU program and run on the CPU with a stand-in for the library (tests/heongpu_stub):
same results as without a plan, every data on the GPU when it is used, the transfers and the memory that the plan announces.
It shows that the plan is followed, not that the real library accepts the code: this needs a GPU."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts"), str(ROOT / "tests")]
from test_heongpu_plan_code import GXX, run                                       # noqa: E402
from fhe_rl import memory_planner                                                 # noqa: E402
from fhe_rl.agent_baselines import keep_rule                                      # noqa: E402
from fhe_rl.agent_gpu_code import compile_for_gpu, gpu_code, plan_of, steps_of    # noqa: E402
from fhe_rl.agent_plan import Plan                                                # noqa: E402
from fhe_rl.heongpu_plan_code import _with_known_inputs                           # noqa: E402
from fhe_rl.compiled_memory import MB, RUNNER                                     # noqa: E402

pytestmark = pytest.mark.skipif(GXX is None or not Path(os.environ.get("VECLANG_RUNNER") or RUNNER).exists(), reason="needs g++ and the compiler")
PROGRAMS = {
    "dot_product_3": "(Vec (+ (+ (* a0 b0) (* a1 b1)) (* a2 b2)))",
    "packed": "(VecAdd (VecMul (Vec a b c d) (Vec e f g h)) (<< (VecMul (Vec a b c d) (Vec e f g h)) 1))",
    "two keys and a constant": "(VecAdd (VecMul (Vec a b c d) (Vec 2 3 4 5)) (VecAdd (<< (VecMul (Vec a b c d) (Vec a b c d)) 1) (<< (Vec a b c d) 2)))",
    "no product of ciphertexts": "(VecAdd (Vec e f g h) (VecAdd (Vec 2 2 2 2) (VecMul (Vec a b c d) (Vec 5 5 5 5))))",
    "results used later": "(VecMul (VecAdd (<< (VecMul (Vec a b c d) (Vec e f g h)) 1) (Vec i j k l)) (VecAdd (VecMul (Vec a b c d) (Vec e f g h)) (<< (Vec a b c d) 2)))"}


def plans(program, rng):
    """Everything outside, everything inside, the simple rule at two limits, and random decisions in a random order."""
    out, kept = (Plan(program, program.first_order, {}, x) for x in (True, False))
    found = {"outside": out, "inside": kept, "rule, tight": keep_rule(out, out.peak * 1.05 + 1), "rule": keep_rule(out, (out.peak + kept.peak) / 2)}
    for i in range(3):
        plan = Plan(program, program.first_order, {}, bool(i % 2))
        for _ in range(6):
            k = int(rng.integers(len(plan.order)))
            first, last = plan.places(k)
            plan = plan.move(k, int(rng.integers(first, last + 1)))
        found[f"random {i}"] = Plan(program, plan.order, {x.name: bool(rng.random() < 0.5) for x in plan.intervals}, False)
    return found


@pytest.mark.parametrize("name", PROGRAMS)
def test_the_gpu_program_follows_the_plan(name, tmp_path):
    source, export = compile_for_gpu(PROGRAMS[name], tmp_path / "compiler")
    fixed = memory_planner.prepare(export, techniques="order,group").model.fixed      # what the stand-in does not count
    _, expected, _ = run(_with_known_inputs(source, export), tmp_path, "before", 1)                              # it overwrites its inputs: once only
    program = plan_of(export).program
    for label, plan in plans(program, np.random.default_rng(0)).items():
        steps, resident = steps_of(plan)
        size = {d: b for at in plan.layout.at for d, b in at.items()}
        assert sum(size[d] for kind, d in steps if kind in ("load", "store")) == plan.moved, label
        assert [d for kind, d in steps if kind == "run"] == list(plan.order), label
        saved = [[list(x.data), x.start, x.end, x.wraps] for x, out in zip(plan.intervals, plan.out) if out]
        assert plan_of(export, plan.order, saved).out == plan.out                     # the same plan, read from a file
        code = gpu_code(source, export, plan)
        assert "precision_checked = true" in code                                    # it compares its results with those without encryption
        error, outputs, peak = run(code, tmp_path, "plan", 3)  # the stand-in stops if a data is missing
        assert error < 1e-6 and outputs == pytest.approx(expected, rel=1e-6, abs=1e-6), label
        print(f"{name}, {label}: announced {plan.peak / MB:.2f} MB, counted {fixed / MB + peak:.2f} MB, resident {len(resident)}")
        assert fixed / MB + peak <= plan.peak / MB * 1.001, label
