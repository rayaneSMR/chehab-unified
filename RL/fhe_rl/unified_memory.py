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

3. Per library, a ``Profile``: the few choices the representation leaves open. They are written as
   formulas in N, Q and P where the library's code allows it, each with the source it comes from:
     * how many digits key switching uses;
     * where the level drops (which operations rescale);
     * how a buffer's size follows the operations written into it;
     * what each operation allocates for the time it runs (temporaries);
     * the objects created before the circuit (keys, evaluator buffers);
     * when memory counts: once allocated (a GPU memory pool counts allocations) or once written
       (the RSS of a CPU process only counts pages that were written);
     * a fixed baseline (runtime, context tables), the only part measured instead of derived.

The generated programs run with the garbage collector forced (GOGC=1, see gen_func_lattigo.cpp),
so no garbage is modelled: freed memory is reused at once, as in a GPU memory pool.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

WORD = 8  # bytes per 64-bit coefficient
MB = 1024 * 1024


# ----------------------------------------------------------------------------------------------
# Shared: program, ring, levels
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ring:
    log_n: int
    q: int  # ciphertext primes (max level + 1)
    p: int  # key-switching primes

    @property
    def n(self) -> int:
        return 1 << self.log_n

    @property
    def max_level(self) -> int:
        return self.q - 1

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

    def digits(self, r: Ring) -> int:
        """Number of digits of the key-switching decomposition."""
        return math.ceil(r.q / r.p)

    def level_drop(self, term: dict, by_id: dict, rescaled: set[int]) -> int:
        """Levels the term's result is below its lowest operand."""
        raise NotImplementedError

    def setup(self, program: dict, r: Ring) -> dict[str, int]:
        """Objects alive during the whole circuit, created before it (keys, evaluator buffers)."""
        raise NotImplementedError

    def written_by(self, term: dict, by_id: dict) -> set[str]:
        """Setup objects (by name) the operation writes for the first time ("written" residency)."""
        return set()

    def operation(self, term: dict, by_id: dict, r: Ring, level: int, levels: dict, buffer: int | None,
                  sizes: dict) -> tuple[int, int]:
        """(words the term's buffer holds afterwards, words the operation adds while it runs).

        While the operation runs, its buffer still holds ``buffer`` words (None: a new buffer, 0);
        the second number is everything on top of that: the buffer's growth, a new output, the
        temporaries. ``sizes`` maps each operand id to the words of the buffer holding it.
        """
        raise NotImplementedError

    def outputs_copied(self) -> bool:
        """Whether the outputs are copied into the result map (one more ciphertext each)."""
        return False

    def baseline(self, program: dict, r: Ring) -> int:
        """Bytes of the runtime and context: measured, not derived."""
        return 0


class Lattigo(Profile):
    """Lattigo v5 (CPU, Go). Measured as the peak RSS of the process."""

    name = "lattigo"
    residency = "written"
    lazy = ("evaluator_buffers", "hoisting_buffer")

    # Fixed objects with no formula yet: the parameters' ring tables, the encoder, the encryptor and
    # decryptor, the evaluator without its work buffers. Measured by the cost profiler
    # (benchmarks/memory_costs) on 16 standard-ring parameter sets (N = 2^9 .. 2^16, Q = 2 .. 14,
    # P = 2, 3) and fitted as 8 * N * (a*Q + b*P + c) bytes: every table within 6.5%.
    FIXED_PER_N = (9.797, 7.360, 17.374)
    RUNTIME = int(8.20 * MB)  # Go runtime: RSS of an empty program minus its heap (median of the tables)

    def __init__(self, baseline_bytes: dict | None = None):
        # Optional {(log_n, q, p, ring_type): bytes} measured for a parameter set, replacing the fit.
        self.baseline_bytes = baseline_bytes or {}

    # gen_func_lattigo emits MulRelin + Rescale for cipher x cipher products and squares, and an
    # explicit rescale / mod_switch term otherwise.
    def level_drop(self, term, by_id, rescaled):
        op = term["op"]
        if op == "square" or is_cipher_mul(term, by_id) or op in ("rescale", "mod_switch"):
            return 1
        return 0

    def setup(self, program, r):
        n_keys = len(program["rotation_steps"])
        key = r.switching_key(self.digits(r))  # rlwe.NewGadgetCiphertext: dnum x 2 QP polynomials
        qp = r.poly(r.q + r.p)
        return {
            "secret_public_key": 3 * qp,  # GenSecretKeyNew: 1 QP polynomial, GenPublicKeyNew: 2
            "relin_key": key,
            "galois_keys": n_keys * key,
            "automorphism_index": n_keys * r.n,  # rlwe.NewEvaluator: an N-entry table per Galois key
            # rlwe.NewEvaluatorBuffers + ckks evaluatorBuffers: a degree-2 ciphertext, 6 QP
            # polynomials, the decomposition buffer (Q QP polynomials), N words, 4 Q polynomials.
            # Only key switching and products write them: until then they hold no page of RSS.
            "evaluator_buffers": r.ciphertext(r.max_level, 3) + 6 * qp + r.q * qp + r.n + 4 * r.poly(r.q),
            # Hoisted rotations of an input rotated several times share one decomposition buffer
            # (BaseRNSDecompositionVectorSize: Q QP polynomials), allocated in the generated function.
            "hoisting_buffer": r.q * qp if any(t.get("hoisted") for t in program["terms"]) else 0,
        }

    def written_by(self, term, by_id):
        written = set()
        if term["op"] in ("rotate", "SumVec", "square") or is_cipher_mul(term, by_id):
            written.add("evaluator_buffers")
        if term["op"] == "rotate" and by_id[term["operands"][0]].get("hoisted"):
            written.add("hoisting_buffer")
        return written

    def operation(self, term, by_id, r, level, levels, buffer, sizes):
        op = term["op"]
        old = buffer or 0
        if op == "bootstrap":
            # Bootstrap returns a new ciphertext allocated at MaxLevel + 3 (SlotsToCoeffs depth); the
            # old one is dropped once it returns.
            new = r.ciphertext(r.max_level + 3)
            return new, new
        size = max(r.ciphertext(level), old)  # ring.Poly.Resize keeps the rows of the highest level
        transient = size - old
        if op in ("SumVec", "negate"):
            transient += r.ciphertext(level)  # RotateNew / MulNew temporary
        return size, transient

    def baseline(self, program, r):
        key = (r.log_n, r.q, r.p, program["params"]["ring_type"])
        if key in self.baseline_bytes:
            return self.baseline_bytes[key]
        a, b, c = self.FIXED_PER_N
        return self.RUNTIME + int(WORD * r.n * (a * r.q + b * r.p + c))


class HEonGPU(Profile):
    """HEonGPU 1.1.4 (GPU, CUDA). Measured as the peak usage of its device memory pool."""

    name = "heongpu"
    residency = "allocated"  # the pool counts what is allocated from it

    def __init__(self, baseline_bytes: dict | None = None):
        self.baseline_bytes = baseline_bytes or {}

    def digits(self, r):
        # context.cu: one P prime selects KEYSWITCHING_METHOD_I (one digit per Q prime), more select
        # METHOD_II with d digits (KeySwitchParameterGenerator), d = ceil(Q / P).
        return r.q if r.p == 1 else math.ceil(r.q / r.p)

    # gen_func_heongpu emits rescale_inplace after relinearize, after multiply_plain and after a
    # square; an explicit rescale term only rescales an operand not rescaled yet.
    def level_drop(self, term, by_id, rescaled):
        op = term["op"]
        if op in ("relin", "square", "mod_switch"):
            return 1
        if op == "mul" and not is_cipher_mul(term, by_id):
            return 1  # multiply_plain_inplace + rescale_inplace
        if op == "rescale":
            return 0 if term["operands"][0] in rescaled else 1
        return 0

    def setup(self, program, r):
        n_keys = len(program["rotation_steps"])
        key = r.switching_key(self.digits(r))  # evaluationkey.cu: 2 * d * Q' * N (method II)
        qp = r.poly(r.q + r.p)
        # keygenerator.cu, generate_galois_key: one key per rotation step plus the conjugation key
        # (galois_elt_zero). The generated main generates them only when there is a rotation.
        return {
            "secret_public_key": 3 * qp,
            "relin_key": key,
            "galois_keys": (n_keys + 1) * key if n_keys else 0,
        }

    def operation(self, term, by_id, r, level, levels, buffer, sizes):
        op = term["op"]
        ops = term["operands"]
        cur = level + 1  # Q - depth: primes of the result
        src = sizes.get(ops[0], r.ciphertext(r.max_level)) if ops else 0
        transient = 0
        if buffer is None:
            # `heongpu::Ciphertext cX(context)` allocates a full ciphertext, then `cX = cY` copies.
            transient += r.ciphertext(r.max_level)
        qp = r.q + r.p
        if op == "mul" and is_cipher_mul(term, by_id):
            # multiply_ckks: a new 3-polynomial output while the operands are alive.
            out = r.ciphertext(level, 3)
            return out, transient + out
        if op in ("relin", "square"):
            # relinearize: temp_relin N*Q*Q' + 2*N*Q', the buffer keeps its 3 polynomials;
            # then rescale_inplace: temp_rescale 4*N*Q'.
            size = src if op == "relin" else r.ciphertext(level + 1, 3)
            temp = r.n * r.q * qp + 2 * r.n * qp + 4 * r.n * qp
            return size, transient + temp + (size if op == "square" else 0)
        if op == "rescale":
            return src, transient + 4 * r.n * qp
        if op == "mod_switch":
            return src, transient + r.n * r.q  # temp_mod_drop_ N*Q, buffer kept
        if op == "rotate":
            # apply_galois method II: output 2*N*(Q-depth) and temp_rotation
            # 4*N*Q + N*Q + 2*N*d*Q' + 2*N*Q'.
            out = r.ciphertext(level)
            d = self.digits(r)
            temp = 5 * r.n * r.q + 2 * r.n * d * qp + 2 * r.n * qp
            return out, transient + out + temp
        if op == "negate":
            return src, transient
        # add, sub, multiply_plain, add_plain...: a new 2*N*(Q-depth) output swapped in
        # (memory_set); multiply_plain is followed by rescale_inplace.
        out = r.ciphertext(level)
        extra = 4 * r.n * qp if op == "mul" else 0
        # at_same_level copies an operand that must be brought down to the other's level.
        lv = [levels.get(o) for o in ops if by_id[o]["type"] == "cipher" and o in levels]
        if len(lv) == 2 and lv[0] != lv[1]:
            extra += r.ciphertext(max(lv)) + r.n * r.q
        return out, transient + out + extra

    def outputs_copied(self):
        return True  # encryptedOutputs["c.."] = cX copies the ciphertext

    def baseline(self, program, r):
        return self.baseline_bytes.get((r.log_n, r.q, r.p), 0)


PROFILES = {"lattigo": Lattigo, "heongpu": HEonGPU}


# ----------------------------------------------------------------------------------------------
# Shared: the sweep
# ----------------------------------------------------------------------------------------------

def term_levels(program: dict, r: Ring, profile: Profile) -> dict[int, int]:
    by_id = {t["id"]: t for t in program["terms"]}
    level: dict[int, int] = {}
    rescaled: set[int] = set()
    for t in program["terms"]:
        if t["type"] != "cipher":
            continue
        if t["role"] == "input":
            level[t["id"]] = r.max_level
            continue
        if t["role"] != "op":
            continue
        if t["op"] == "bootstrap":
            level[t["id"]] = r.max_level
            continue
        cipher_ops = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
        lv = min(level[o] for o in cipher_ops) if cipher_ops else r.max_level
        drop = profile.level_drop(t, by_id, rescaled)
        if drop or (t["op"] == "rescale" and t["operands"][0] in rescaled):
            rescaled.add(t["id"])
        level[t["id"]] = lv - drop
    return level


def peak_memory(program: dict, profile: Profile | None = None, curve: list | None = None) -> Peak:
    """Peak bytes of the program under the library's profile, by component.

    ``curve``, if a list, receives (term id, bytes while the operation runs, of which the operation's
    own work buffers and new output) for every operation.
    """
    profile = profile or PROFILES[program["backend"]]()
    r = ring_of(program)
    terms = program["terms"]
    by_id = {t["id"]: t for t in terms}
    level = term_levels(program, r, profile)
    ops = [t for t in terms if t["role"] == "op"]

    # Objects alive for the whole circuit.
    setup = profile.setup(program, r)
    pending = set(profile.lazy) if profile.residency == "written" else set()  # not written yet
    n_plain = sum(1 for t in terms if t["role"] == "const") + len(
        {t["label"] for t in terms if t["role"] == "input" and t["type"] == "plain"})
    inputs = [t for t in terms if t["role"] == "input" and t["type"] == "cipher"]
    fixed = dict(setup)
    fixed["plaintexts"] = n_plain * r.plaintext()

    # Buffer lifetimes: first write to last use; inputs and outputs are pinned.
    input_objects = {t["object"] for t in inputs}
    pinned = input_objects | {t["object"] for t in ops if t.get("output")}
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

    held = {obj: r.ciphertext(r.max_level) for obj in input_objects}  # words per buffer
    term_size = {t["id"]: r.ciphertext(r.max_level) for t in inputs}  # words of the buffer of each term
    base = profile.baseline(program, r)

    def components(transient: int) -> dict[str, int]:
        c = {k: WORD * v for k, v in fixed.items() if k not in pending}
        c["input_ciphertexts"] = WORD * sum(v for o, v in held.items() if o in input_objects)
        c["ciphertext_buffers"] = WORD * sum(v for o, v in held.items() if o not in input_objects)
        c["op_transient"] = WORD * transient
        c["baseline"] = base
        return c

    best = Peak(components(0), None)
    for i, t in enumerate(ops):
        pending -= profile.written_by(t, by_id)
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
