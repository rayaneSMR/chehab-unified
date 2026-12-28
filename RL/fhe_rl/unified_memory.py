"""Peak memory of a compiled CHEHAB program: one model for every FHE library.

The model has three parts.

1. Shared: the program the compiler generates (a ``chehab-program/1`` export, written by
   ``--export-program`` or ``veclang_runner``), the ring (N, Q, P), the level of every term, and
   one sweep over the operations that tracks which ciphertext buffers are alive. A buffer lives
   from its first write to its last use; input and output ciphertexts live for the whole call.
   The peak is the largest sum, over the sweep, of everything alive.

2. Shared: sizes from the RNS-CKKS representation, which every RNS-CKKS library uses. In 64-bit
   words, with N the ring degree:
     polynomial over k primes            k * N
     ciphertext of c polynomials, level l c * (l + 1) * N
     plaintext at level l                (l + 1) * N
     key-switching key                   2 * digits * (Q + P) * N

3. Per library, a profile: the few choices the representation leaves open, written as a data file
   of formulas in N, Q and P (profiles/<library>.yaml, read by ``DeclarativeProfile``), each with
   the library source it comes from:
     * how many digits key switching uses;
     * where the level drops (which operations rescale);
     * how a buffer's size follows the operations written into it;
     * what each operation allocates for the time it runs (temporaries);
     * the objects created before the circuit (keys, evaluator buffers);
     * when memory counts: once allocated (a GPU memory pool counts allocations) or once written
       (the RSS of a CPU process only counts pages that were written);
     * a fixed baseline (runtime, context tables).
   A formula is arithmetic only, checked when the file is loaded. Nothing is fitted; the one
   measured value is Lattigo's Go runtime (GO_RUNTIME in profiles/lattigo.yaml). Bootstrapping is a
   routine, not a formula: the file names a model that replays the library's own
   (lattigo_bootstrap.py, with counts Lattigo itself reports; heongpu_bootstrap.py, call by call).
   Supporting another library means writing its file, not changing the estimator.

The generated Lattigo programs run with the garbage collector forced (GOGC=1, see
gen_func_lattigo.cpp), so no garbage is modelled. See RL/PEAK_MEMORY_ESTIMATOR.md.
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

try:  # a module of the fhe_rl package, or imported from its folder
    from . import heongpu_bootstrap, lattigo_bootstrap
except ImportError:
    import heongpu_bootstrap
    import lattigo_bootstrap

bootstrap_counts = lattigo_bootstrap.bootstrap_counts  # Lattigo's own counts for its bootstrapper

WORD = 8  # bytes per 64-bit coefficient
MB = 1024 * 1024


# ----------------------------------------------------------------------------------------------
# Shared: program, ring, levels
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ring:
    log_n: int
    q: int  # primes of Q, of the whole context
    p: int  # key-switching primes
    # Primes of the circuit's ciphertexts, when the context holds more above them (HEonGPU's
    # bootstrapping primes); 0: all of Q.
    levels: int = 0

    @property
    def n(self) -> int:
        return 1 << self.log_n

    @property
    def max_level(self) -> int:
        """The top level of the circuit's ciphertexts."""
        return (self.levels or self.q) - 1

    def poly(self, primes: int) -> int:
        return primes * self.n

    def ciphertext(self, level: int, polys: int = 2) -> int:
        return polys * self.poly(level + 1)

    def plaintext(self, level: int | None = None) -> int:
        return self.poly((self.max_level if level is None else level) + 1)

    def switching_key(self, digits: int) -> int:
        return 2 * digits * self.poly(self.q + self.p)


def load(path: str | Path) -> dict:
    with open(path) as f:
        program = json.load(f)
    if program.get("format") != "chehab-program/1":
        raise ValueError(f"{path}: not a chehab-program/1 export")
    return program


def ring_of(program: dict) -> Ring:
    params = program["params"]
    if params is None:
        raise ValueError("program has no CKKS parameters")
    return Ring(params["log_n"], len(params["log_q"]), len(params["log_p"]))


def has_bootstrap(program: dict) -> bool:
    return any(t.get("op") == "bootstrap" for t in program["terms"])


def is_cipher_mul(term: dict, by_id: dict) -> bool:
    return term["op"] == "mul" and sum(by_id[o]["type"] == "cipher" for o in term["operands"]) == 2


@dataclass
class Peak:
    """Peak bytes, by component, and where it happens."""

    components: dict[str, int] = field(default_factory=dict)
    at_term: int | None = None  # id of the operation at the peak (None: before the circuit)

    @property
    def total(self) -> int:
        return sum(self.components.values())

    def as_mb(self) -> dict[str, float]:
        out = {k: v / MB for k, v in self.components.items() if v}
        out["total"] = self.total / MB
        return out


# ----------------------------------------------------------------------------------------------
# Per-library profiles
# ----------------------------------------------------------------------------------------------

class Profile:
    """What a library decides that RNS-CKKS does not. Sizes are in 64-bit words."""

    name = "abstract"
    residency = "allocated"  # or "written": when a buffer starts to count
    lazy: tuple[str, ...] = ()  # setup objects that count only once written ("written" residency)
    frees_after_last_use = True  # a ciphertext buffer is freed after its last use, not when the circuit returns

    def digits(self, r: Ring) -> int:
        """Number of digits of the key-switching decomposition."""
        return math.ceil(r.q / r.p)

    def level_drop(self, term: dict, by_id: dict, unrescaled: set[int]) -> int:
        """Levels the term's result is below its lowest operand. ``unrescaled``: the terms before it
        that hold a ciphertext product not rescaled yet, or a value computed from one."""
        raise NotImplementedError

    def setup(self, program: dict, r: Ring) -> dict[str, int]:
        """Objects alive during the whole circuit, created before it (keys, evaluator buffers)."""
        raise NotImplementedError

    def written_by(self, term: dict, by_id: dict, r: Ring, levels: dict) -> dict[str, dict[str, int | None]]:
        """Parts of setup objects the operation writes ("written" residency): {object: {region:
        words written, or None for the whole object}}. An object holds the largest write of each
        of its regions so far."""
        return {}

    def operation(self, term: dict, by_id: dict, r: Ring, level: int, levels: dict, buffer: int | None,
                  sizes: dict) -> tuple[int, int]:
        """(words the term's buffer holds afterwards, words the operation adds while it runs).

        While the operation runs, its buffer still holds ``buffer`` words (None: a new buffer, 0);
        the second number is everything on top of that: the buffer's growth, a new output, the
        temporaries. ``sizes`` maps each operand id to the words of the buffer holding it.
        """
        raise NotImplementedError

    def ring(self, program: dict) -> Ring:
        """The ring the library's context is built on."""
        return ring_of(program)

    def input_words(self, r: Ring) -> int:
        """Words of the buffer of an encrypted input."""
        return r.ciphertext(r.max_level)

    def setup_transient(self, program: dict, r: Ring) -> int:
        """Words the setup holds only while it builds its objects, before any input is encrypted.
        Freed afterwards: a process that keeps their pages (Go) reuses them for what comes next, so
        they count only at the setup's own peak."""
        return 0

    def input_encryption(self, r: Ring) -> int | None:
        """Words the encryption of the last input adds on top of the setup and the other inputs,
        before any plaintext is encoded (None: not a peak candidate of this library's model)."""
        return None

    def outputs_copied(self) -> bool:
        """Whether the outputs are copied into the result map (one more ciphertext each)."""
        return False

    def baseline(self, program: dict, r: Ring) -> int:
        """Bytes of the runtime and of the setup objects that are not keys."""
        return 0


# ----------------------------------------------------------------------------------------------
# Declarative profiles: a library's profile is a data file (profiles/<library>.yaml) of formulas
# ----------------------------------------------------------------------------------------------

PROFILE_DIR = Path(__file__).resolve().parent / "profiles"

# What a formula may contain: arithmetic, comparisons, conditionals, names, numbers, and calls to the
# functions below. Nothing else (no attribute, subscript, lambda, comprehension) is accepted.
_FORMULA_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
                  ast.Name, ast.Load, ast.Constant, ast.keyword, ast.Add, ast.Sub, ast.Mult, ast.Div,
                  ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq,
                  ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_FORMULA_FUNCTIONS = {"ceil": math.ceil, "max": max, "min": min, "int": int}
_RING_FUNCTIONS = ("ct", "pt")  # bound to the ring: words of a ciphertext / plaintext at a level


class Formula:
    """An arithmetic expression of a profile, checked when the profile is loaded."""

    def __init__(self, text, where: str):
        self.text = str(text)
        try:
            tree = ast.parse(self.text, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"{where}: not a formula: {self.text!r} ({e.msg})") from None
        for node in ast.walk(tree):
            if not isinstance(node, _FORMULA_NODES):
                raise ValueError(f"{where}: {type(node).__name__} is not allowed in a formula: {self.text!r}")
            if isinstance(node, ast.Call) and not (
                    isinstance(node.func, ast.Name) and node.func.id in (*_FORMULA_FUNCTIONS, *_RING_FUNCTIONS)):
                raise ValueError(f"{where}: unknown function in {self.text!r}")
        self.names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.where = where
        self.code = compile(tree, where, "eval")

    def __call__(self, env: dict):
        try:
            return eval(self.code, {"__builtins__": {}}, env)  # noqa: S307 (checked above)
        except NameError as e:
            raise NameError(f"{self.where}: {e} in {self.text!r}") from None


def _formulas(table: dict | None, where: str) -> dict[str, Formula]:
    return {k: Formula(v, f"{where}.{k}") for k, v in (table or {}).items()}


# Bootstrapping models: the replay of a library's own bootstrapping routine, which a profile names
# (bootstrapping.model). They give the profile's formulas their counts (variables), the objects they
# size themselves, and the bootstrap's output and work at a bootstrap.

class LattigoV5Bootstrap:
    """Lattigo v5.0.7 (lattigo_bootstrap.py): counts from Lattigo itself, sizes from RNS-CKKS."""

    def context_variables(self, program: dict) -> dict:
        return {}

    def variables(self, program: dict, r: Ring) -> dict:
        return {}

    def objects(self, program: dict, r: Ring, profile: "DeclarativeProfile") -> dict[str, int]:
        def buffers(n: int, q: int, p: int) -> int:
            return profile.define_on(Ring(n.bit_length() - 1, q, p), "evaluator_buffers")
        return lattigo_bootstrap.bootstrapper(program, buffers)

    def setup_transient(self, program: dict, r: Ring) -> int:
        return lattigo_bootstrap.setup_transient(program)

    def operation(self, program: dict, r: Ring, src: int, level: int) -> tuple[int | None, int]:
        return None, lattigo_bootstrap.bootstrap_work(program)


class HEonGPURegularBootstrap:
    """HEonGPU 1.1.4's regular_bootstrapping (heongpu_bootstrap.py), replayed call by call."""

    def context_variables(self, program: dict) -> dict:
        return {"boot_primes": heongpu_bootstrap.BOOT_PRIMES}

    def variables(self, program: dict, r: Ring) -> dict:
        return {"boot_keys": heongpu_bootstrap.structure(r.log_n).keys,
                "boot_matrices": heongpu_bootstrap.matrix_words(r.log_n, r.levels, r.p),
                "boot_matrix_generation": heongpu_bootstrap.matrix_generation_words(r.log_n, r.q, r.p)}

    def objects(self, program: dict, r: Ring, profile: "DeclarativeProfile") -> dict[str, int]:
        return {}

    def setup_transient(self, program: dict, r: Ring) -> int | None:
        return None  # the profile's formula

    def operation(self, program: dict, r: Ring, src: int, level: int) -> tuple[int | None, int]:
        p = program["params"]
        return heongpu_bootstrap.bootstrap_work(r.log_n, p["log_q"], r.p, p["log_scale"], src, level)


BOOTSTRAP_MODELS = {"lattigo_v5": LattigoV5Bootstrap, "heongpu_regular": HEonGPURegularBootstrap}


def term_kind(term: dict, by_id: dict) -> str:
    """The operation as profiles name it: add, sub and mul with a plaintext operand are add_cp, sub_cp
    and mul_cp; with ciphertext operands only, add_cc, sub_cc and mul_cc (a ciphertext product)."""
    op = term["op"]
    if op == "mul":
        return "mul_cc" if is_cipher_mul(term, by_id) else "mul_cp"
    if op in ("add", "sub"):
        plain = any(by_id[o]["type"] != "cipher" for o in term["operands"])
        return op + ("_cp" if plain else "_cc")
    return op


class DeclarativeProfile(Profile):
    """A library profile read from a data file (profiles/<library>.yaml): the choices RNS-CKKS leaves
    open, each a formula from the library's source. The file's comments list the names a formula
    can use."""

    def __init__(self, spec: dict, source: str = "<profile>"):
        self.spec = spec
        self.source = source
        self.name = spec["library"]
        self.residency = spec.get("residency", "allocated")
        if self.residency not in ("allocated", "written"):
            raise ValueError(f"{source}: residency is 'allocated' or 'written', not {self.residency!r}")
        self.lazy = tuple(spec.get("lazy", ()))
        self.frees_after_last_use = bool(spec.get("frees_after_last_use", True))
        self._outputs_copied = bool(spec.get("outputs_copied", False))
        self._digits = Formula(spec["key_switching"]["digits"], f"{source}: key_switching.digits")
        self._define = _formulas(spec.get("define"), f"{source}: define")
        self._level_drop = _formulas(spec.get("level_drop"), f"{source}: level_drop")
        self._setup = _formulas(spec.get("setup"), f"{source}: setup")
        self._writes = []
        for i, rule in enumerate(spec.get("writes", [])):
            where = f"{source}: writes[{i}]"
            regions = {k: None if str(v) == "whole" else Formula(v, f"{where}.regions.{k}")
                       for k, v in rule["regions"].items()}
            cond = Formula(rule["if"], f"{where}.if") if "if" in rule else None
            self._writes.append((set(rule["ops"]), cond, rule["object"], regions))
        self._input_words = Formula(spec["input_words"], f"{source}: input_words")
        self._align = _formulas(spec.get("align"), f"{source}: align")
        self._op_define = _formulas(spec.get("operations_define"), f"{source}: operations_define")
        self._operations = {k: _formulas(v, f"{source}: operations.{k}") for k, v in spec["operations"].items()}
        if "default" not in self._operations:
            raise ValueError(f"{source}: operations needs a default")
        enc = spec.get("input_encryption")
        self._input_encryption = None if enc is None else Formula(enc, f"{source}: input_encryption")
        self._baseline = Formula(spec.get("baseline", 0), f"{source}: baseline")
        self._baseline_define = _formulas(spec.get("baseline_define"), f"{source}: baseline_define")
        boot = spec.get("bootstrapping") or {}
        self._boot_model = BOOTSTRAP_MODELS[boot["model"]]() if boot.get("model") else None
        self._boot_context = _formulas(boot.get("context"), f"{source}: bootstrapping.context")
        self._boot_setup = _formulas(boot.get("setup"), f"{source}: bootstrapping.setup")
        bt = boot.get("setup_transient")
        self._boot_transient = None if bt is None else Formula(bt, f"{source}: bootstrapping.setup_transient")
        self._program: dict | None = None
        self._env: dict = {}
        self._env_ring: Ring | None = None

    _loaded: dict[str, "DeclarativeProfile"] = {}

    @classmethod
    def load(cls, library: str, directory: Path = PROFILE_DIR) -> "DeclarativeProfile":
        """The profile of a library, parsed and checked once per process; each call returns its own
        instance (the formulas are shared, the per-program state is not)."""
        import copy
        path = str(Path(directory) / f"{library}.yaml")
        if path not in cls._loaded:
            import yaml
            with open(path) as f:
                cls._loaded[path] = cls(yaml.safe_load(f), path)
        profile = copy.copy(cls._loaded[path])
        profile._program, profile._env, profile._env_ring = None, {}, None
        return profile

    # -- environments --------------------------------------------------------------------------

    @staticmethod
    def _ring_env(r: Ring) -> dict:
        n = r.n
        return {"N": n, "Q": r.q, "P": r.p, "top": r.max_level, "MB": MB, **_FORMULA_FUNCTIONS,
                "ct": lambda level, polys=2: polys * (level + 1) * n,
                "pt": lambda level: (level + 1) * n}

    def _defines(self, env: dict, skip_missing: bool = False) -> dict:
        env["digits"] = self._digits(env)
        for name, f in self._define.items():
            try:
                env[name] = f(env)
            except NameError:
                if not skip_missing:
                    raise
        return env

    def define_on(self, r: Ring, name: str) -> int:
        """A name of `define` evaluated on another ring (a bootstrapping model's)."""
        return self._defines(self._ring_env(r), skip_missing=True)[name]

    def _static_env(self, program: dict, r: Ring) -> dict:
        params = program["params"]
        env = self._ring_env(r)
        env.update(keys=len(program["rotation_steps"]),
                   hoisted=any(t.get("hoisted") for t in program["terms"]),
                   conjugate_invariant=params.get("ring_type") == "conjugate_invariant",
                   bootstrap=has_bootstrap(program))
        self._defines(env)
        if env["bootstrap"] and self._boot_model:
            env.update(self._boot_model.context_variables(program))
            env.update(self._boot_model.variables(program, r))
        return env

    def _env_for(self, r: Ring) -> dict:
        """The program's environment if r is its ring, else the ring's alone."""
        if self._env and self._env_ring == r:
            return self._env
        return self._defines(self._ring_env(r), skip_missing=True)

    # -- the Profile interface -----------------------------------------------------------------

    def ring(self, program):
        r = ring_of(program)
        if not (self._boot_model and self._boot_context and has_bootstrap(program)):
            return r
        env = self._ring_env(r) | self._boot_model.context_variables(program)
        env["P_boot"] = len(program["params"]["log_p_boot"])
        c = {k: f(env) for k, f in self._boot_context.items()}
        return Ring(r.log_n, c["Q"], c["P"], c.get("circuit_primes", 0))

    def digits(self, r):
        return self._digits(self._ring_env(r))

    def level_drop(self, term, by_id, unrescaled):
        kind = term_kind(term, by_id)
        f = self._level_drop.get(kind) or self._level_drop.get(term["op"])
        if f is None:
            return 0
        ops = term["operands"]
        return f({"operand_unrescaled": bool(ops) and ops[0] in unrescaled})

    def setup(self, program, r):
        self._program, self._env_ring = program, r
        self._env = self._static_env(program, r)
        objects = {}
        if self._env["bootstrap"] and self._boot_model:
            objects |= self._boot_model.objects(program, r, self)
        objects |= {k: f(self._env) for k, f in self._setup.items()}
        if self._env["bootstrap"]:
            objects |= {k: f(self._env) for k, f in self._boot_setup.items()}
        return objects

    def _op_env(self, term, by_id, levels, buffer=None, sizes=None, level=None) -> dict:
        env = dict(self._env)
        ops = term["operands"] or []
        first = by_id[ops[0]] if ops else {}
        env.update(l=level, lo=levels.get(ops[0], env["top"]) if ops else env["top"],
                   old=buffer or 0, new_buffer=buffer is None,
                   same_object=bool(ops) and first.get("object") == term.get("object"),
                   operand_hoisted=bool(first.get("hoisted")))
        if sizes is not None:
            env["src"] = sizes.get(ops[0], self._input_words(env)) if ops else 0
        return env

    def written_by(self, term, by_id, r, levels):
        if not self._writes:
            return {}
        kind = term_kind(term, by_id)
        env = self._op_env(term, by_id, levels)
        written = {}
        for ops, cond, obj, regions in self._writes:
            if obj in written or (kind not in ops and term["op"] not in ops):
                continue
            if cond is not None and not cond(env):
                continue
            written[obj] = {k: None if f is None else f(env) for k, f in regions.items()}
        return written

    def _align_words(self, term, by_id, levels, env) -> int:
        """at_same_level: the copies of the operands above the operand the result is written over."""
        if not self._align:
            return 0
        ops = term["operands"]
        ciphers = [o for o in ops if by_id[o]["type"] == "cipher"]
        x = next((o for o in ciphers if by_id[o].get("object") == term.get("object")),
                 ciphers[0] if ciphers else None)
        top = env["top"]
        x_level = levels.get(x, top)
        words = 0
        for y in ops:
            if y == x:
                continue
            if by_id[y]["type"] == "cipher":
                if levels.get(y, top) > x_level:
                    words += self._align["cipher_above"](env | {"ly": levels[y]})
            elif x_level < top:
                words += self._align["plain_below_top"](env)
        return words

    def operation(self, term, by_id, r, level, levels, buffer, sizes):
        env = self._op_env(term, by_id, levels, buffer, sizes, level)
        env["align"] = self._align_words(term, by_id, levels, env)
        if term["op"] == "bootstrap" and self._boot_model:
            env["boot_out"], env["boot_work"] = self._boot_model.operation(
                self._program, r, env["src"], env["lo"])
        for name, f in self._op_define.items():
            env[name] = f(env)
        kind = term_kind(term, by_id)
        spec = self._operations.get(kind) or self._operations.get(term["op"]) or self._operations["default"]
        return spec["size"](env), spec["transient"](env)

    def input_words(self, r):
        return self._input_words(self._env_for(r))

    def setup_transient(self, program, r):
        if not (has_bootstrap(program) and self._boot_model):
            return 0
        if self._boot_transient is not None:
            env = self._env if self._program is program and self._env_ring == r else self._static_env(program, r)
            return self._boot_transient(env)
        return self._boot_model.setup_transient(program, r) or 0

    def input_encryption(self, r):
        return None if self._input_encryption is None else self._input_encryption(self._env_for(r))

    def outputs_copied(self):
        return self._outputs_copied

    def baseline(self, program, r):
        env = dict(self._env) if self._program is program and self._env_ring == r else self._static_env(program, r)
        for name, f in self._baseline_define.items():
            env[name] = f(env)
        return self._baseline(env)


def Lattigo() -> DeclarativeProfile:
    """Lattigo v5.0.7 (CPU, Go), profiles/lattigo.yaml. Measured as the peak RSS of the process."""
    return DeclarativeProfile.load("lattigo")


def HEonGPU() -> DeclarativeProfile:
    """HEonGPU 1.1.4 (GPU, CUDA), profiles/heongpu.yaml. Measured as the peak of its memory pool."""
    return DeclarativeProfile.load("heongpu")


PROFILES = {"lattigo": Lattigo, "heongpu": HEonGPU}



# ----------------------------------------------------------------------------------------------
# Shared: the sweep
# ----------------------------------------------------------------------------------------------

def term_levels(program: dict, r: Ring, profile: Profile) -> dict[int, int]:
    by_id = {t["id"]: t for t in program["terms"]}
    level: dict[int, int] = {}
    # A ciphertext product before its relinearisation, and what is computed from one before a
    # rescale (the rule of gen_func_heongpu; Lattigo's profile does not use it).
    unrescaled: set[int] = set()
    for t in program["terms"]:
        if t["type"] != "cipher":
            continue
        if t["role"] == "input":
            level[t["id"]] = r.max_level
            continue
        if t["role"] != "op":
            continue
        if "level" in t:  # a program whose levels are placed term by term (joint_program)
            level[t["id"]] = t["level"]
            continue
        if t["op"] == "bootstrap":
            level[t["id"]] = r.max_level
            continue
        cipher_ops = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
        lv = min(level[o] for o in cipher_ops) if cipher_ops else r.max_level
        drop = profile.level_drop(t, by_id, unrescaled)
        if is_cipher_mul(t, by_id) or (t["op"] not in ("mul", "square", "relin", "rescale")
                                       and any(o in unrescaled for o in cipher_ops)):
            unrescaled.add(t["id"])
        level[t["id"]] = lv - drop
    return level


def plaintext_words(program: dict, r: Ring) -> int:
    """Words of the encoded plaintexts, alive during the whole circuit: each at the top level, or as the
    program's plan of its weights says (weight_plan): {"kept": {constant: level}, "buffer": level or None},
    the constants kept encoded, each at its level, and the one plaintext into which the others are encoded
    just before each use. A plan's constants are read through buffers of one constant: the slot numbers
    (4 bytes), the values (8 bytes) and the vector to encode (8 bytes), per slot."""
    n_plain = sum(1 for t in program["terms"] if t["role"] == "const") + len(
        {t["label"] for t in program["terms"] if t["role"] == "input" and t["type"] == "plain"})
    weights = program.get("weights")
    if weights is None:
        return n_plain * r.plaintext()
    stored = sum(1 for t in program["terms"] if t["role"] == "const" and not t["scalar"])
    words = (n_plain - stored) * r.plaintext() + sum(r.plaintext(level) for level in weights["kept"].values())
    if weights["buffer"] is not None:
        words += r.plaintext(weights["buffer"])
    return words + math.ceil(20 * int(program["slot_count"]) / WORD)


def peak_memory(program: dict, profile: Profile | None = None, curve: list | None = None) -> Peak:
    """Peak bytes of the program under the library's profile, by component.

    ``curve``, if a list, receives (term id, bytes while the operation runs, of which the operation's
    own work buffers and new output) for every operation.
    """
    profile = profile or PROFILES[program["backend"]]()
    r = profile.ring(program)
    terms = program["terms"]
    by_id = {t["id"]: t for t in terms}
    level = term_levels(program, r, profile)
    ops = [t for t in terms if t["role"] == "op"]

    # Objects alive for the whole circuit.
    setup = profile.setup(program, r)
    pending = set(profile.lazy) if profile.residency == "written" else set()  # not written yet
    inputs = [t for t in terms if t["role"] == "input" and t["type"] == "cipher"]
    fixed = dict(setup)
    fixed["plaintexts"] = plaintext_words(program, r)

    # Buffer lifetimes: first write to last use, or to the end of the circuit if the library frees
    # them only then; inputs and outputs are pinned.
    input_objects = {t["object"] for t in inputs}
    pinned = input_objects | {t["object"] for t in ops if t.get("output")}
    if not profile.frees_after_last_use:
        pinned |= {t["object"] for t in ops}
    last_use: dict[int, int] = {}
    for i, t in enumerate(ops):
        last_use[t["object"]] = i
        for o in t["operands"]:
            if by_id[o]["type"] == "cipher" and "object" in by_id[o]:
                last_use[by_id[o]["object"]] = i
    dies_after: dict[int, list[int]] = {}
    for obj, i in last_use.items():
        if obj not in pinned:
            dies_after.setdefault(i, []).append(obj)

    held = {obj: profile.input_words(r) for obj in input_objects}  # words per buffer
    term_size = {t["id"]: profile.input_words(r) for t in inputs}  # words of the buffer of each term
    base = profile.baseline(program, r)

    def components(transient: int) -> dict[str, int]:
        c = {k: WORD * v for k, v in fixed.items() if k not in pending}
        c["input_ciphertexts"] = WORD * sum(v for o, v in held.items() if o in input_objects)
        c["ciphertext_buffers"] = WORD * sum(v for o, v in held.items() if o not in input_objects)
        c["op_transient"] = WORD * transient
        c["baseline"] = base
        return c

    best = Peak(components(0), None)
    built = profile.setup_transient(program, r)
    if built:
        # While the setup builds its objects: no input nor plaintext yet.
        comps = components(built)
        comps["plaintexts"] = 0
        comps["input_ciphertexts"] = 0
        if sum(comps.values()) > best.total:
            best = Peak(comps, None)
    regions: dict[str, dict[str, int]] = {}  # high-water words of each written region
    encryption = profile.input_encryption(r)
    if encryption is not None and inputs:
        # While the last input is encrypted: the setup, the other inputs, no plaintext yet.
        comps = components(encryption)
        comps["plaintexts"] = 0
        comps["input_ciphertexts"] -= WORD * profile.input_words(r)
        if sum(comps.values()) > best.total:
            best = Peak(comps, None)
    for i, t in enumerate(ops):
        for name, parts in profile.written_by(t, by_id, r, level).items():
            pending.discard(name)
            high = regions.setdefault(name, {})
            for region, words in parts.items():
                high[region] = max(high.get(region, 0), setup[name] if words is None else words)
            fixed[name] = sum(high.values())
        obj = t["object"]
        size, transient = profile.operation(t, by_id, r, level[t["id"]], level, held.get(obj), term_size)
        comps = components(transient)  # the buffer still holds its old content
        if sum(comps.values()) > best.total:
            best = Peak(comps, t["id"])
        if curve is not None:
            curve.append((t["id"], sum(comps.values()), WORD * transient))
        held[obj] = size
        term_size[t["id"]] = size
        for o in dies_after.get(i, ()):
            held.pop(o, None)

    if profile.outputs_copied():
        out_words = sum(term_size[t["id"]] for t in ops if t.get("output"))
        comps = components(out_words)
        if sum(comps.values()) > best.total:
            best = Peak(comps, None)
    return best


def predict(program: dict, profile: Profile | None = None) -> float:
    """Predicted peak, in MB."""
    return peak_memory(program, profile).total / MB


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        program = load(path)
        p = peak_memory(program)
        parts = ", ".join(f"{k} {v:.1f}" for k, v in p.as_mb().items())
        print(f"{Path(path).stem} ({program['backend']}): {parts} | at term {p.at_term}")
