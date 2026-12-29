"""The final program of an agent, with its memory plan, as a program of HEonGPU that runs on a GPU.

    source, export = compile_for_gpu(expression, folder)          # the compiler's program, everything on the GPU
    code = gpu_code(source, export, order, out)                   # the same program, following the agent's plan

The agent's plan (agent_plan.py) says, for each piece of data and each time between two uses, whether it stays on the GPU. Here it
becomes a list of steps: load, run, copy out, free. heongpu_plan_code.py writes them in the generated program. A key or a plaintext that
the plan keeps from one run to the next is resident: loaded before the time of each run starts.

Needs HEonGPU v1.1.4 with scripts/patch_heongpu_cut_keys.py, which moves the keys one by one."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from . import memory_planner
from .agent_plan import CompiledProgram, Plan
from .compiled_memory import MB, RUNNER


def compile_for_gpu(expr: str, folder: Path, runner: Path | None = None, timeout: int = 300) -> tuple:
    """(text of the .cu file, its export): the program that the estimator measures, written this time."""
    from veclang_runner.generator import write_compiler_inputs
    folder = Path(folder).resolve()
    run = folder / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_compiler_inputs(expr, folder)
    shutil.move(folder / "fhe_io_example.txt", run / "fhe_io_example.txt")
    code, export = run / "generated_fhe.cu", folder / "program.json"
    code.unlink(missing_ok=True)
    done = subprocess.run([str(runner or os.environ.get("VECLANG_RUNNER") or RUNNER), "1", "1", "2", str(export)], cwd=run,
                          capture_output=True, text=True, timeout=timeout)
    if "heongpu_output: generated_fhe.cu" not in done.stdout or not code.exists():     # a crash after this line changes nothing
        raise RuntimeError(f"the compiler failed (exit {done.returncode}): {done.stderr[-300:]}")
    return code.read_text(encoding="utf-8"), json.loads(export.read_text(encoding="utf-8"))


def steps_of(plan: Plan) -> tuple:
    """([(load | run | store | evict | free, data or operation)], data resident on the GPU between two runs)."""
    n, at, made = len(plan.order), plan.layout.at, plan.layout.made
    uses, spent_out = defaultdict(list), {(x.data, x.start, x.wraps): out for x, out in zip(plan.intervals, plan.out)}
    for k in range(n):
        for data in at[k]:
            uses[data].append(k)
    movable = lambda d: d[0] in ("key", "pt") and plan.program.repeated
    # An interval that covers no operation does not exist: the data stays.
    resident = {d for d, ks in uses.items() if movable(d) and not spent_out.get((d, ks[-1], True), False)}
    here, copied, steps = set(resident), set(), []
    for k, op in enumerate(plan.order):
        steps += [("load", d) for d in at[k] if d not in here]
        here.update(at[k])
        steps.append(("run", op))
        touched = list(at[k])
        if made[k]:
            touched.append(made[k][0])
            here.add(made[k][0])
        for d in touched:
            if any(j > k for j in uses[d]):
                if spent_out.get((d, k, False), False):
                    if d[0] == "res" and d not in copied:
                        steps.append(("store", d))
                        copied.add(d)
                    steps.append(("evict", d))
                    here.discard(d)
            elif d not in resident:
                steps.append(("evict" if movable(d) else "free", d))
                here.discard(d)
    return steps, resident


def gpu_code(source: str, export: dict, plan: Plan) -> str:
    """The generated program ``source`` (its ``export``: chehab-program/1), following an agent's plan of the same program."""
    from .heongpu_plan_code import planned_code
    prepared = memory_planner.prepare(export, techniques=("store", "group", "prefetch"))
    if tuple(prepared.orders["compiler"].ops) != plan.program.first_order:
        raise ValueError("the plan is that of another program")
    steps, resident = steps_of(plan)
    found = memory_planner.Plan(True, prepared.m_min, plan.peak / MB, "agent", plan.moved / MB, time_ms=plan.time_ms, actions=steps, schedule=plan.layout)
    found.resident = resident
    return planned_code(source, export, prepared, found)


def plan_of(export: dict, order=None, out=None) -> Plan:
    """The plan of a saved result: ``order`` (operations) and ``out`` (rows [data, start, end, wraps] of the intervals spent outside),
    as in info["best"] of env_agent.py. Without ``out``: everything stays on the GPU."""
    program = CompiledProgram(export)
    plan = Plan(program, order or program.first_order, {}, False)
    asked = {(tuple(d), a, b, bool(w)) for d, a, b, w in out or ()}
    if asked - {tuple(x[:4]) for x in plan.intervals}:
        raise ValueError("some decisions do not belong to this program")
    return Plan(program, plan.order, {x.name: tuple(x[:4]) in asked for x in plan.intervals}, False, plan.layout)
