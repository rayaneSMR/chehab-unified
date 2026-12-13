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
     * a fixed baseline (runtime, context tables).
   Only what has no formula is measured, and fitted as a formula in N, Q and P: for Lattigo the
   setup's RSS beyond its keys and ciphertexts, and the part of the evaluator's work buffers that
   key switching writes. Lattigo's bootstrapper is sized by the same formulas, with counts (keys,
   matrix vectors, the bootstrapping modulus) that Lattigo itself reports (bootstrap_counts).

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


def has_bootstrap(program: dict) -> bool:
    return any(t.get("op") == "bootstrap" for t in program["terms"])


# Counts that size Lattigo's bootstrapper (benchmarks/memory_costs/btpcounts), one file per set of
# parameters: computed once (about 20 s) by asking Lattigo, then read from here.
BOOTSTRAP_COUNTS_DIR = Path(__file__).resolve().parent / "bootstrap_counts"
BTPCOUNTS_SRC = Path(__file__).resolve().parents[2] / "benchmarks" / "memory_costs"
_bootstrap_counts: dict[str, dict] = {}


def bootstrap_counts(program: dict) -> dict:
    p = program["params"]
    key = "logn{}_q{}_p{}_pboot{}_slots{}".format(
        p["log_n"], "-".join(map(str, p["log_q"])), "-".join(map(str, p["log_p"])),
        "-".join(map(str, p.get("log_p_boot", []))), p.get("log_slots", -1))
    if key in _bootstrap_counts:
        return _bootstrap_counts[key]
    path = BOOTSTRAP_COUNTS_DIR / f"{key}.json"
    if not path.exists():
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"params": p}, f)
        try:
            run = subprocess.run(["go", "run", "./btpcounts", f.name], cwd=BTPCOUNTS_SRC,
                                 capture_output=True, text=True)
        finally:
            Path(f.name).unlink(missing_ok=True)
        if run.returncode != 0:
            raise RuntimeError(f"btpcounts failed (in {BTPCOUNTS_SRC}, needs Go and the module of "
                               f"benchmarks/memory_costs): {run.stderr.strip()[-800:]}")
        out = run.stdout
        BOOTSTRAP_COUNTS_DIR.mkdir(exist_ok=True)
        path.write_text(out)
    _bootstrap_counts[key] = json.loads(path.read_text())
    return _bootstrap_counts[key]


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

    def input_encryption(self, r: Ring) -> int | None:
        """Words the encryption of the last input adds on top of the setup and the other inputs,
        before any plaintext is encoded (None: not a peak candidate of this library's model)."""
        return None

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
    lazy = ("evaluator_buffers", "hoisting_buffer", "bootstrap_buffers")

    # The evaluator's work buffers (rlwe.NewEvaluatorBuffers + ckks evaluatorBuffers: a degree-2
    # ciphertext, 6 QP polynomials, a decomposition buffer of Q QP polynomials, 4 Q polynomials) are
    # allocated with the evaluator but hold no RSS until written, and the first key switch writes
    # only part of them. What it adds was measured instead (RSS probes before and after the first
    # product or rotation of 462 programs, N = 2^14 and 2^15, Q = 4..14, P = 2, its output
    # ciphertext taken out) and fitted as a + 8N(bQ + c) bytes: within 3.3 MB of every program,
    # RSS growing by 2 MB steps.
    WRITTEN_BUFFERS = (3.325 * MB, 5.3408, 18.3881)

    @classmethod
    def evaluator_buffers(cls, r: Ring) -> int:
        a, b, c = cls.WRITTEN_BUFFERS
        return int(a / WORD + r.n * (b * r.q + c))

    @staticmethod
    def bootstrapper(program: dict) -> dict[str, int]:
        """The bootstrapper (bootstrapping.NewEvaluator and its keys), built on the bootstrapping
        parameters: Lattigo extends Q with the levels of the bootstrap and uses log_p_boot for P.
        The counts come from Lattigo (bootstrap_counts); the sizes are the RNS-CKKS formulas."""
        b = bootstrap_counts(program)
        rb = Ring(b["log_n"], b["q_count"], b["p_count"])
        n_keys = b["galois_keys"] + b["relin_keys"] + b["ring_switch_keys"]
        return {
            # GenEvaluationKeys: each key 2 * digits * (Q+P) * N; the two encapsulation keys only
            # span Q[:1] and P[:1] (one digit, two primes).
            "bootstrap_keys": n_keys * 2 * b["digits"] * rb.poly(rb.q + rb.p) + b["encapsulation_keys"] * 2 * rb.poly(2),
            # NewDFTMatrixFromLiteral: one QP plaintext per vector, at the level of its matrix.
            "bootstrap_matrices": sum(m["vectors"] * rb.poly(m["level"] + 1 + rb.p) for m in b["matrices"]),
            # hefloat.NewEvaluator on the bootstrapping parameters: written by the first bootstrap.
            "bootstrap_buffers": Lattigo.evaluator_buffers(rb),
            # The matrices' values as Lattigo generates them before encoding (big-number complex
            # diagonals), measured by btpcounts: freed after setup, but their pages stay in the RSS.
            "bootstrap_dft_generation": b["dft_generation_bytes"] // WORD,
        }

    # The setup's RSS beyond the formulas of its keys, ciphertexts and plaintexts: Go runtime, the
    # parameters' ring tables, the work buffers of the key generator and of the encryptor, the
    # encoder and decryptor. Measured (RSS probes after each setup step of 462 programs, N = 2^14
    # and 2^15, Q = 4..14, P = 2, GOGC=1) and fitted as a + 8N(bQ + c) bytes: median miss 1 MB,
    # 95% within 5.6 MB. P is 2 in every program measured, so its share is inside c.
    SETUP_OVERHEAD = (6.18 * MB, 10.663, 75.528)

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
        bootstrapper = self.bootstrapper(program) if has_bootstrap(program) else {}
        return bootstrapper | {
            "secret_public_key": 3 * qp,  # GenSecretKeyNew: 1 QP polynomial, GenPublicKeyNew: 2
            "relin_key": key,
            "galois_keys": n_keys * key,
            "automorphism_index": n_keys * r.n,  # rlwe.NewEvaluator: an N-entry table per Galois key
            # Only key switching and products write them: until then they hold no page of RSS.
            "evaluator_buffers": self.evaluator_buffers(r),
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
        if term["op"] == "bootstrap":
            written.add("bootstrap_buffers")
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
        a, b, c = self.SETUP_OVERHEAD
        return int(a + WORD * r.n * (b * r.q + c))


class HEonGPU(Profile):
    """HEonGPU 1.1.4 (GPU, CUDA). Measured as the peak usage of its device memory pool."""

    name = "heongpu"
    residency = "allocated"  # the pool counts what is allocated from it
    # gen_func_heongpu declares every ciphertext as a local of the circuit function
    # (`heongpu::Ciphertext<SCHEME> cX(context)`) and never releases one: C++ frees them all when the
    # function returns, so every buffer stays allocated until the end of the circuit.
    frees_after_last_use = False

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
        primes = r.q + r.p
        return {
            # HEContext::generate (context.cu): ntt_table_ and intt_table_, N words per prime of Q
            # and P each; its other tables (base changes, rescaling constants) are a few KB.
            "context": 2 * r.n * primes,
            # HEEncoder: special_fft_roots_table_ and special_ifft_roots_table_ (N/2 Complex64 each)
            # and reverse_order (N/2 int), 18N bytes = 2.25N words. HEEncryptor and HEDecryptor keep
            # a device copy of the public key (2 polynomials) and of the secret key (1), over Q and P.
            # HEArithmeticOperator: two int tables of a few hundred bytes.
            "encoder_encryptor_ops": int(r.n * (3 * primes + 2.25)),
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
            # relinearize: temp_relin N*Q*Q' + 2*N*Q', the buffer keeps its 3 polynomials; then
            # rescale_inplace: temp_rescale 4*N*Q', once temp_relin is freed. The probes measure
            # N*Q'^2 = N*Q'*(Q + 2) with P = 2, the larger of the two.
            size = src if op == "relin" else r.ciphertext(level + 1, 3)
            temp = max(r.n * r.q * qp + 2 * r.n * qp, 4 * r.n * qp)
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
            # negate_inplace computes into a new ciphertext swapped in (measured: one ciphertext).
            return src, transient + r.ciphertext(level)
        plain = [o for o in ops if by_id[o]["type"] != "cipher"]
        # add, sub, multiply_plain: a new 2*N*(Q-depth) output swapped in (memory_set);
        # multiply_plain is followed by rescale_inplace. add_plain and sub_plain work in place.
        out = 0 if plain and op in ("add", "sub") else r.ciphertext(level)
        extra = 4 * r.n * qp if op == "mul" else 0
        # at_same_level(x, y): x, the buffer of the result, is brought down in place; y is copied
        # first if it is above x (a ciphertext, or a plaintext, encoded at the top level).
        obj = term.get("object")
        ciphers = [o for o in ops if by_id[o]["type"] == "cipher"]
        x = next((o for o in ciphers if by_id[o].get("object") == obj), ciphers[0] if ciphers else None)
        x_level = levels.get(x, r.max_level)
        for y in ops:
            if y == x:
                continue
            if by_id[y]["type"] == "cipher":
                if levels.get(y, r.max_level) > x_level:
                    extra += r.ciphertext(levels[y]) + r.n * r.q
            elif x_level < r.max_level:
                extra += r.plaintext()
        return out, transient + out + extra

    def input_encryption(self, r):
        # The generated main encrypts each input in its own block: `Plaintext pt(context)`, encode
        # (pt: N*Q), `Ciphertext ct(context)` (2*N*Q), encrypt (encrypt_ckks: a new 2*N*Q output and
        # gpu_space, 5*N*(Q+P) for u, the two errors and pk*u), then a copy into encryptedInputs;
        # pt and ct are freed at the end of the block. The peak is at the encryption of the last
        # input, before any plaintext is encoded.
        return r.poly(r.q) + 2 * r.ciphertext(r.max_level) + 5 * r.poly(r.q + r.p)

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
    encryption = profile.input_encryption(r)
    if encryption is not None and inputs:
        # While the last input is encrypted: the setup, the other inputs, no plaintext yet.
        comps = components(encryption)
        comps["plaintexts"] = 0
        comps["input_ciphertexts"] -= WORD * r.ciphertext(r.max_level)
        if sum(comps.values()) > best.total:
            best = Peak(comps, None)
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
