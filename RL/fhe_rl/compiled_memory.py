"""Peak memory of an RL state, from the program the compiler actually generates for it.

The memory of a state depends on the program the C++ compiler emits (after CSE, constant folding,
parameter selection, scale management, rotation-key selection and buffer reuse), not on the
expression alone. Instead of re-implementing those passes in Python, which could drift from the
compiler, this module runs the compiler itself on each state and predicts the peak of the program
it exports (unified_memory.py).

The compiler runs as a server (``veclang_runner --serve``), started once per estimator: for each
state it forks a child that compiles the state exactly as a fresh process would and writes only the
program export. That saves starting a process per state (about 1.5 ms of the ~5 ms of a compilation).
The result is cached per expression.

    estimator = CompiledMemoryEstimator()                    # Lattigo, unified model
    estimator.estimate("(Vec (+ a b) (* c d))")              # MB
    CompiledMemoryEstimator(backend="heongpu").estimate(...)

``margin`` multiplies the prediction (the conformal factor q, 1.0 until it is calibrated). A state the
compiler cannot compile raises CompileError.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

from .unified_memory import MB, PROFILES, peak_memory

RUNNER = Path(__file__).resolve().parents[2] / "build" / "RL" / "veclang_runner" / "veclang_runner"
BACKEND_ARG = {"lattigo": "1", "heongpu": "2"}


class CompileError(RuntimeError):
    pass


class CompilerServer:
    """A ``veclang_runner --serve`` process: one request per state, answered by "@@veclang ok" or
    "@@veclang error <reason>" after the compiler's own output. Restarted if it dies."""

    def __init__(self, runner: Path, backend: str):
        self.cmd = [str(runner), "--serve", "1", "1", BACKEND_ARG[backend]]
        self.proc: subprocess.Popen | None = None

    def _start(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def compile(self, run_dir: Path, export: Path) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write(f"{run_dir} {export}\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise BrokenPipeError
                if line.startswith("@@veclang"):
                    break
        except (BrokenPipeError, OSError):
            self.close()
            raise CompileError("the compiler server stopped; it restarts at the next state") from None
        if not line.startswith("@@veclang ok"):
            raise CompileError(line.strip()[len("@@veclang "):])

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
            self.proc = None


class CompiledMemoryEstimator:
    def __init__(self, backend: str = "lattigo", margin: float = 1.0, runner: Path = RUNNER,
                 model: str = "unified", cache_size: int = 20_000):
        if backend not in BACKEND_ARG:
            raise ValueError(f"backend must be one of {sorted(BACKEND_ARG)}, not {backend!r}")
        # "bound" and "simulation" are the previous Lattigo model (program_memory.py: GC simulation
        # of programs run with Go's default GC), kept for comparison.
        if model not in ("unified", "bound", "simulation"):
            raise ValueError(f"model must be 'unified', 'bound' or 'simulation', not {model!r}")
        if model != "unified" and backend != "lattigo":
            raise ValueError("the previous model only covers Lattigo")
        if not Path(runner).exists():
            raise FileNotFoundError(f"{runner} not found: build it with cmake --build build --target veclang_runner")
        self.backend, self.margin, self.model = backend, margin, model
        self.profile = PROFILES[backend]()
        self.server = CompilerServer(Path(runner), backend)
        # veclang_runner reads ../vectorized_code.txt and ../inputs.txt relative to its run
        # directory, and ./fhe_io_example.txt: one private directory per estimator, so that
        # environments running in parallel do not overwrite each other's files.
        self._dir = Path(tempfile.mkdtemp(prefix="chehab_compile_"))
        (self._dir / "run").mkdir()
        self._cache: OrderedDict[str, float | CompileError] = OrderedDict()
        self._cache_size = cache_size

    def program(self, expr: str) -> dict:
        """The program the compiler generates for the expression (chehab-program/1)."""
        from veclang_runner.generator import write_compiler_inputs

        run_dir = self._dir / "run"
        write_compiler_inputs(expr, self._dir)
        shutil.move(self._dir / "fhe_io_example.txt", run_dir / "fhe_io_example.txt")
        export = self._dir / "program.json"
        export.unlink(missing_ok=True)
        self.server.compile(run_dir, export)
        if not export.exists():
            raise CompileError("the compiler wrote no program export")
        return json.loads(export.read_text())

    def predict(self, program: dict) -> float:
        """Predicted peak of an exported program, in MB, before the margin."""
        if self.model == "unified":
            return peak_memory(program, self.profile).total / MB
        from .program_memory import default_costs, predict_rss

        r = predict_rss(program, default_costs(program))
        return r["rss_bound"] if self.model == "bound" else r["rss"]

    def estimate(self, expr) -> float:
        if not isinstance(expr, str):
            from pytrs import expr_to_str
            expr = expr_to_str(expr)
        if expr in self._cache:
            self._cache.move_to_end(expr)
            cached = self._cache[expr]
            if isinstance(cached, CompileError):  # a state that does not compile is not retried
                raise cached
            return cached
        try:
            mb = self.margin * self.predict(self.program(expr))
        except CompileError as e:
            mb = e
        self._cache[expr] = mb
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        if isinstance(mb, CompileError):
            raise mb
        return mb

    def close(self):
        self.server.close()
        shutil.rmtree(self._dir, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def make_memory_estimator(backend: str | None = None, model: str | None = None):
    """The memory estimator of training and evaluation (one place, so that both use the same).

    backend: "lattigo" or "heongpu" (default: $FHE_RL_MEMORY_BACKEND, else "lattigo").
    model: "compiled", the unified model on the program the compiler generates (default:
    $FHE_RL_MEMORY_MODEL, else "compiled"), or "legacy", the previous estimator (memory.py) on the
    expression alone, Lattigo only.
    """
    import os

    backend = backend or os.environ.get("FHE_RL_MEMORY_BACKEND", "lattigo")
    model = model or os.environ.get("FHE_RL_MEMORY_MODEL", "compiled")
    if model == "compiled":
        return CompiledMemoryEstimator(backend=backend)
    if model == "legacy":
        if backend != "lattigo":
            raise ValueError("the legacy memory estimator only covers Lattigo")
        from .memory import MemoryEstimator
        return MemoryEstimator(margin=False)
    raise ValueError(f"memory model must be 'compiled' or 'legacy', not {model!r}")


__all__ = ["CompiledMemoryEstimator", "CompileError", "MB", "make_memory_estimator"]
