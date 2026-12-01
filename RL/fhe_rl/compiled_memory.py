"""Peak RAM of an RL state, from the program the compiler actually generates for it.

The estimator of program_memory.py works on the program the C++ compiler emits (after CSE,
constant folding, scale management, rotation-key selection and buffer reuse), not on the
expression. Instead of re-implementing those passes in Python, which could drift from the
compiler, this module runs the compiler itself on each state: it writes the compiler's three
input files (veclang_runner.generator.write_compiler_inputs) into a private directory, runs
veclang_runner with the program export, and predicts the peak RSS of the exported program.
The compiler takes about 0.12 s per state; the result is cached per expression.

    estimator = CompiledMemoryEstimator()          # same interface as memory.MemoryEstimator
    estimator.estimate("(Vec (+ a b) (* c d))")    # MB

``value`` selects the bound over every GC phase ("bound", the default) or the simulation
("simulation"); ``margin`` multiplies it (the conformal factor q, 1.0 until it is calibrated).
A state the compiler cannot compile raises CompileError.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

from .program_memory import MB, default_costs, predict_rss

RUNNER = Path(__file__).resolve().parents[2] / "build" / "RL" / "veclang_runner" / "veclang_runner"


class CompileError(RuntimeError):
    pass


class CompiledMemoryEstimator:
    def __init__(self, value: str = "bound", margin: float = 1.0, runner: Path = RUNNER,
                 timeout: float = 10.0, cache_size: int = 20_000):
        if value not in ("bound", "simulation"):
            raise ValueError(f"value must be 'bound' or 'simulation', not {value!r}")
        if not Path(runner).exists():
            raise FileNotFoundError(f"{runner} not found: build it with cmake --build build --target veclang_runner")
        self.value, self.margin, self.runner, self.timeout = value, margin, Path(runner), timeout
        # veclang_runner reads ../vectorized_code.txt, ../inputs.txt and ./fhe_io_example.txt and
        # writes ./generated_fhe.go: one private directory per estimator, so that environments
        # running in parallel do not overwrite each other's files.
        self._dir = Path(tempfile.mkdtemp(prefix="chehab_compile_"))
        (self._dir / "run").mkdir()
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._cache_size = cache_size

    def program(self, expr: str) -> dict:
        """The program the compiler generates for the expression (chehab-program/1)."""
        from veclang_runner.generator import write_compiler_inputs

        run_dir = self._dir / "run"
        write_compiler_inputs(expr, self._dir)
        shutil.move(self._dir / "fhe_io_example.txt", run_dir / "fhe_io_example.txt")
        export = self._dir / "program.json"
        export.unlink(missing_ok=True)
        try:
            res = subprocess.run([str(self.runner), "1", "1", "1", str(export)], cwd=run_dir,
                                 capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise CompileError(f"compilation took more than {self.timeout} s") from None
        # The program is complete once "lattigo_output" is printed; the statistics pass that runs
        # after it may abort without affecting it (see scripts/measure_expression_memory.py).
        if "lattigo_output: generated_fhe.go" not in res.stdout or not export.exists():
            raise CompileError(f"veclang_runner failed (exit {res.returncode}): {res.stderr.strip()[-300:]}")
        return json.loads(export.read_text())

    def estimate(self, expr) -> float:
        if not isinstance(expr, str):
            from pytrs import expr_to_str
            expr = expr_to_str(expr)
        if expr in self._cache:
            self._cache.move_to_end(expr)
            return self._cache[expr]
        program = self.program(expr)
        r = predict_rss(program, default_costs(program))
        mb = self.margin * (r["rss_bound"] if self.value == "bound" else r["rss"])
        self._cache[expr] = mb
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return mb

    def __del__(self):
        shutil.rmtree(getattr(self, "_dir", ""), ignore_errors=True)


__all__ = ["CompiledMemoryEstimator", "CompileError", "MB"]
