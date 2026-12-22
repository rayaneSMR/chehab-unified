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
                 cache_size: int = 20_000):
        if backend not in BACKEND_ARG:
            raise ValueError(f"backend must be one of {sorted(BACKEND_ARG)}, not {backend!r}")
        if not Path(runner).exists():
            raise FileNotFoundError(f"{runner} not found: build it with cmake --build build --target veclang_runner")
        self.backend, self.margin = backend, margin
        self.profile = PROFILES[backend]()
        self.server = CompilerServer(Path(runner), backend)
        # veclang_runner reads ../vectorized_code.txt and ../inputs.txt relative to its run
        # directory, and ./fhe_io_example.txt: one private directory per estimator, so that
        # environments running in parallel do not overwrite each other's files.
        self._dir = Path(tempfile.mkdtemp(prefix="chehab_compile_"))
        (self._dir / "run").mkdir()
        self._cache: OrderedDict[str, dict | CompileError] = OrderedDict()
        self._cache_size = cache_size
        # Also compute C_exec of the compiled program (exec_cost.program_cost) into details()["exec"]:
        # set before the first estimate, the cache holding it from then on.
        self.with_exec = False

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
        return peak_memory(program, self.profile).total / MB

    def details(self, expr) -> dict:
        """The compiled program's parameters, its number of rotation keys and the model's peak by
        component (MB, before the margin). Cached per expression; raises CompileError."""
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
            program = self.program(expr)
            params = program["params"]
            peak = peak_memory(program, self.profile)
            found = {"N": 1 << params["log_n"], "Q": len(params["log_q"]), "P": len(params["log_p"]),
                     "bootstrap": bool(params.get("bootstrap")),
                     "rotation_keys": len(program["rotation_steps"]),
                     "components": {k: v for k, v in peak.as_mb().items() if k != "total"},
                     "total": peak.total / MB}
            if self.with_exec:
                from .exec_cost import program_cost
                found["exec"] = program_cost(program)
        except CompileError as e:
            found = e
        self._cache[expr] = found
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        if isinstance(found, CompileError):
            raise found
        return found

    def estimate(self, expr) -> float:
        return self.margin * self.details(expr)["total"]

    def close(self):
        self.server.close()
        shutil.rmtree(self._dir, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def make_memory_estimator(backend: str | None = None):
    """The memory estimator of training and evaluation (one place, so that both use the same): the
    unified model on the program the compiler generates.

    backend: "lattigo" or "heongpu" (default: $FHE_RL_MEMORY_BACKEND, else "lattigo").
    """
    import os

    return CompiledMemoryEstimator(backend=backend or os.environ.get("FHE_RL_MEMORY_BACKEND", "lattigo"))


_shared: CompiledMemoryEstimator | None = None


def _estimator(estimator):
    """The given estimator, or one shared by the process (made on first use)."""
    global _shared
    if isinstance(estimator, CompiledMemoryEstimator):
        return estimator
    if _shared is None:
        _shared = make_memory_estimator()
    return _shared


def rotation_steps(expr, estimator=None) -> int:
    """Number of rotation keys of the program compiled for the expression; -1 if it does not compile."""
    try:
        return _estimator(estimator).details(expr)["rotation_keys"]
    except Exception:
        return -1


def extra_metrics(initial_expr, final_expr, initial_mb, final_mb, budget, prefix="", estimator=None):
    """Evaluation columns of a memory-constrained run beyond the plain ones. Never raises."""
    unconstrained = budget >= 1_000_000                   # MB: 1_000_000 or more = unconstrained
    started_infeasible = (not unconstrained) and initial_mb > budget
    feasible = unconstrained or final_mb <= budget
    out = {
        "RAM Expansion (%)": round(100.0 * (final_mb - initial_mb) / initial_mb, 2) if initial_mb > 0 else 0.0,
        "Feasibility": "FEASIBLE" if feasible else "VIOLATED (OOM)",
        "Started Infeasible": bool(started_infeasible),
        "Recovered": bool(started_infeasible and feasible),
    }
    try:
        est = _estimator(estimator)
        i, f = est.details(initial_expr), est.details(final_expr)
        out.update({"Initial G": i["rotation_keys"], "Final N": f["N"], "Final L": f["Q"], "Final K": f["P"],
                    "Final G": f["rotation_keys"]})
        out.update({f"Final {name} (est MB)": round(mb, 2) for name, mb in f["components"].items()})
    except Exception as e:                      # diagnostics must never break an evaluation run
        out["Metrics Error"] = f"{type(e).__name__}: {e}"[:120]
    if prefix:      # secondary view (e.g. the rollback-picked expression): shorter, every column prefixed
        for k in ("Started Infeasible", "Initial G"):
            out.pop(k, None)
        out = {prefix + k: v for k, v in out.items()}
    return out


__all__ = ["CompiledMemoryEstimator", "CompileError", "MB", "extra_metrics", "make_memory_estimator",
           "rotation_steps"]
