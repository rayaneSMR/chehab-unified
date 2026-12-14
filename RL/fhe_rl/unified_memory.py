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
   Every term is a formula from the library's source, with the function it comes from; nothing is
   fitted. The one measured value is Lattigo's Go runtime (Lattigo.GO_RUNTIME). Lattigo's
   bootstrapper is sized by the same formulas, with counts (keys, matrix vectors and baby steps,
   the bootstrapping modulus, EvalMod's degree) that Lattigo itself reports (bootstrap_counts).

The generated Lattigo programs run with the garbage collector forced (GOGC=1, see
gen_func_lattigo.cpp), so no garbage is modelled. See RL/PEAK_MEMORY_ESTIMATOR.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

try:  # a module of the fhe_rl package, or imported from its folder
    from . import heongpu_bootstrap
except ImportError:
    import heongpu_bootstrap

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


# Counts that size Lattigo's bootstrapper (benchmarks/memory_costs/btpcounts), one file per set of
# parameters: computed once (about 20 s) by asking Lattigo, then read from here.
BOOTSTRAP_COUNTS_DIR = Path(__file__).resolve().parent / "bootstrap_counts"
BTPCOUNTS_SRC = Path(__file__).resolve().parents[2] / "benchmarks" / "memory_costs"
_bootstrap_counts: dict[str, dict] = {}
BOOTSTRAP_COUNTS_FIELDS = {"cts_level_start", "stc_level_start", "imag_part", "mod1"}


def bootstrap_counts(program: dict) -> dict:
    p = program["params"]
    key = "logn{}_q{}_p{}_pboot{}_slots{}".format(
        p["log_n"], "-".join(map(str, p["log_q"])), "-".join(map(str, p["log_p"])),
        "-".join(map(str, p.get("log_p_boot", []))), p.get("log_slots", -1))
    if key in _bootstrap_counts:
        return _bootstrap_counts[key]
    path = BOOTSTRAP_COUNTS_DIR / f"{key}.json"
    # A file written by an older btpcounts lacks the fields added since: generate it again.
    stale = path.exists() and not BOOTSTRAP_COUNTS_FIELDS <= json.loads(path.read_text()).keys()
    if not path.exists() or stale:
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


class Lattigo(Profile):
    """Lattigo v5 (CPU, Go). Measured as the peak RSS of the process."""

    name = "lattigo"
    residency = "written"
    lazy = ("evaluator_buffers", "hoisting_buffer", "bootstrap_buffers")

    # The evaluator's work buffers (Lattigo v5.0.7): rlwe.NewEvaluatorBuffers allocates BuffCt
    # (3 Q polynomials), BuffQP (6 QP), BuffInvNTT (Q), BuffDecompQP (one QP polynomial per Q prime:
    # BaseRNSDecompositionVectorSize(MaxLevelQ, 0), the decomposition with one P prime) and BuffBitDecomp
    # (N words); hefloat's evaluatorBuffers buffQ (3 Q); the evaluator's BasisExtender buffQ (Q) and
    # buffP (P). Go takes its memory from the OS zeroed, so they hold no RSS until an operation
    # writes them: MulRelin, Rotate (and the RotateNew of SumVec), AutomorphismHoisted, Rescale and
    # Mul by a plaintext each write part of them (8L + 4P, 5L + 4P, 3L + 3P, L and L rows of N
    # words at L primes). How much RSS those writes bring in depends on the OS and on Go's memory
    # manager, not on Lattigo: with transparent huge pages a write makes its whole 2 MB page
    # resident, and Go may place a buffer on pages that freed setup temporaries keep resident. The
    # model counts all of them from the first key switch, an upper bound on what the writes bring
    # in, and only buffQ[0] for a rescale or a product by a plaintext before it. Of BuffDecompQP, a
    # key switch writes only BuffDecompQP[0] (gadgetProductMultiplePLazy); the rest is written only
    # by a full decomposition (DecomposeNTT, InnerSum, the bootstrap's ModUp), which the circuits
    # never run outside a bootstrap: it is left out of the circuit's evaluator.
    @staticmethod
    def evaluator_buffers(r: Ring) -> int:
        """All of the evaluator's buffers, as allocated."""
        qp = r.q + r.p
        return r.n * (3 * r.q + 6 * qp + r.q + r.q * qp + 1 + 3 * r.q + qp)

    @classmethod
    def unused_decomposition(cls, r: Ring) -> int:
        """BuffDecompQP[1:], which only a full decomposition writes."""
        return (r.q - 1) * r.poly(r.q + r.p)

    @staticmethod
    def bootstrapper(program: dict) -> dict[str, int]:
        """The bootstrapper (bootstrapping.NewEvaluator and its keys), built on the bootstrapping
        parameters: Lattigo extends Q with the levels of the bootstrap and uses log_p_boot for P.
        The counts come from Lattigo (bootstrap_counts); the sizes are the RNS-CKKS formulas."""
        b = bootstrap_counts(program)
        rb = Ring(b["log_n"], b["q_count"], b["p_count"])
        n_keys = b["galois_keys"] + b["relin_keys"] + b["ring_switch_keys"]
        return {
            # GenEvaluationKeys: each key 2 * digits * (Q+P) * N, the two encapsulation keys
            # (dense-to-sparse and sparse-to-dense secret) included: they span all of Q and P.
            "bootstrap_keys": (n_keys + b["encapsulation_keys"]) * 2 * b["digits"] * rb.poly(rb.q + rb.p),
            # NewDFTMatrixFromLiteral: one QP plaintext per vector, at the level of its matrix.
            "bootstrap_matrices": sum(m["vectors"] * rb.poly(m["level"] + 1 + rb.p) for m in b["matrices"]),
            # hefloat.NewEvaluator on the bootstrapping parameters: written by the first bootstrap,
            # all of it (ModUp's sparse-to-dense key switch writes every BuffDecompQP polynomial).
            "bootstrap_buffers": Lattigo.evaluator_buffers(rb),
            # bootstrapping.NewParametersFromLiteral: the ring tables of the bootstrapping modulus
            # (ring.NewSubRing, N words forward and N backward per prime of Q and P).
            "bootstrap_rings": 2 * rb.n * (rb.q + rb.p),
            # bootstrapping.NewEvaluator -> hefloat.NewEvaluator: an N-entry automorphism table per
            # Galois key, and its encoder's FFT roots (2N + 1 complex128) and rotGroup (N/2 ints);
            # initialize's encoder, which encodes the matrices: the same, plus buffCmplx (N/2
            # complex128) and buff (a Q polynomial). The key generator of GenEvaluationKeys is
            # freed before the matrices are generated, which reuse its pages.
            "bootstrap_evaluator": b["galois_keys"] * rb.n + 2 * (2 * (2 * rb.n + 1) + rb.n // 2)
                                   + rb.n + rb.poly(rb.q),
        }

    @staticmethod
    def power_basis(degree: int) -> int:
        """Ciphertexts in the power basis of he.EvaluatePolynomial for a polynomial of this degree:
        the powers of two up to 2^(logDegree-1) (GenPower), the baby powers below 2^logSplit
        (bignum.OptimalSplit) and every power SplitDegree needs to build them. Parity is not used
        (an upper bound for odd or even polynomials)."""
        if degree < 1:
            return 0
        log_degree = degree.bit_length()
        log_split = log_degree >> 1
        a = (1 << log_split) + (1 << (log_degree - log_split)) + log_degree - log_split - 3
        b = (1 << (log_split + 1)) + (1 << (log_degree - log_split - 1)) + log_degree - log_split - 4
        if a > b:
            log_split += 1
        powers: set[int] = set()

        def gen(n: int) -> None:
            if n in powers:
                return
            powers.add(n)
            if n == 1:
                return
            if n & (n - 1) == 0:
                x = y = n // 2
            else:
                k = (n - 1).bit_length() - 1
                x, y = (1 << k) - 1, n + 1 - (1 << k)
            gen(x)
            gen(y)

        gen(1 << (log_degree - 1))
        for i in range((1 << log_split) - 1, 2, -1):
            gen(i)
        # EvaluatePatersonStockmeyerPolynomialVector: a result and a temporary per split level.
        return len(powers) + 2 * (log_degree - log_split) + 1

    @classmethod
    def bootstrap_work(cls, program: dict) -> int:
        """Words the ciphertexts inside one Bootstrap hold at most, its output aside (Lattigo
        v5.0.7, bootstrapping.Evaluator.bootstrap): the largest of its three phases."""
        b = bootstrap_counts(program)
        rb = Ring(b["log_n"], b["q_count"], b["p_count"])
        top = rb.ciphertext(rb.max_level)  # ModUp's output, at the top of the bootstrapping modulus
        parts = 2 if b["imag_part"] else 1

        def baby_steps(dft: str) -> int:
            # GetPreRotatedCiphertextForDiagonalMatrixMultiplication: one QP ciphertext per baby step
            # (NewElementExtended), kept for its matrix only.
            return max(m["baby_steps"] * 2 * rb.poly(m["level"] + 1 + rb.p) for m in b["matrices"] if m["dft"] == dft)

        # CoeffsToSlotsNew: ModUp's output, zV (CopyNew), ctReal and ctImag, and a matrix's baby steps.
        cts = 2 * top + parts * rb.ciphertext(b["cts_level_start"]) + baby_steps("cts")
        # EvalMod (Mod1Evaluator.EvaluateNew), part after part: the parts, the first part's result,
        # and the power basis of the polynomials, at the level EvalMod starts at.
        m = b["mod1"]
        basis = max(cls.power_basis(m["degree"]), cls.power_basis(m["inv_degree"]))
        mod1 = (2 * parts - 1 + basis) * rb.ciphertext(m["level_start"])
        # SlotsToCoeffsNew: EvalMod's results and a matrix's baby steps (the output is the result).
        stc = parts * rb.ciphertext(b["stc_level_start"]) + baby_steps("stc")
        return max(cts, mod1, stc)

    # The Go runtime: the RSS of the process before any Lattigo object (5.62 MB, the start probe
    # of every program, within 0.3 MB) plus what creating the parameters leaves beyond their ring
    # tables (the prime search and its big-number factorisations, freed but kept resident by Go:
    # median 4.5 MB, 2.7..7.4 MB from the 10th to the 90th percentile). A platform constant, the
    # median of the probes of 466 programs, not a fit to the peaks; its spread is the model's
    # stated error on the setup.
    GO_RUNTIME = 10.14 * MB

    @staticmethod
    def setup_objects(r: Ring, ring_type: str) -> int:
        """Words the setup writes outside the keys (Lattigo v5.0.7), each object counted whole."""
        q, p = r.q, r.p
        nth_root = (4 if ring_type == "conjugate_invariant" else 2) * r.n  # ring.NewRingFromType
        # ring.NewSubRing: RootsForward and RootsBackward, NthRoot/2 words each, per prime of Q and P.
        rings = nth_root * (q + p)
        # rlwe.newEncryptor (NewKeyGenerator holds one, NewEncryptor another): encryptorBuffers
        # buffQ (2 Q), buffP (3 P), buffQP (1 QP), and a BasisExtender buffQ (Q) and buffP (P).
        encryptor = r.n * (2 * q + 3 * p + (q + p) + (q + p))
        # ckks.NewEncoder (main's encoder, and another inside ckks.NewEvaluator): the FFT roots,
        # NthRoot + 1 complex128, and rotGroup, NthRoot/4 ints, written when built; main's encoder
        # also writes buffCmplx (NthRoot/4 complex128) and buff (a Q polynomial) when it encodes.
        roots = 2 * (nth_root + 1) + nth_root // 4
        encoders = 2 * roots + nth_root // 2 + r.n * q
        decryptor = r.n * q  # rlwe.NewDecryptor: buff, a Q polynomial
        # The encryptions of the generated main free each plaintext and ciphertext they are done
        # with (the timing loop's ones as garbage); Go keeps the pages: a plaintext and a ciphertext.
        encryption = 3 * r.n * q
        return rings + 2 * encryptor + encoders + decryptor + encryption

    def setup_transient(self, program, r):
        # The DFT matrices' values as Lattigo generates them before encoding them (big-number complex
        # diagonals, GenMatrices), measured by btpcounts: freed once the bootstrapper is built.
        return bootstrap_counts(program)["dft_generation_bytes"] // WORD if has_bootstrap(program) else 0

    def __init__(self, baseline_bytes: dict | None = None):
        # Optional {(log_n, q, p, ring_type): bytes} measured for a parameter set, replacing the baseline.
        self.baseline_bytes = baseline_bytes or {}
        self._bootstrap_work = 0  # words inside one Bootstrap, set by setup()

    # gen_func_lattigo emits MulRelin + Rescale for cipher x cipher products and squares, and an
    # explicit rescale / mod_switch term otherwise.
    def level_drop(self, term, by_id, unrescaled):
        op = term["op"]
        if op == "square" or is_cipher_mul(term, by_id) or op in ("rescale", "mod_switch"):
            return 1
        return 0

    def setup(self, program, r):
        n_keys = len(program["rotation_steps"])
        key = r.switching_key(self.digits(r))  # rlwe.NewGadgetCiphertext: dnum x 2 QP polynomials
        qp = r.poly(r.q + r.p)
        bootstrapper = self.bootstrapper(program) if has_bootstrap(program) else {}
        self._bootstrap_work = self.bootstrap_work(program) if bootstrapper else 0
        return bootstrapper | {
            "secret_public_key": 3 * qp,  # GenSecretKeyNew: 1 QP polynomial, GenPublicKeyNew: 2
            "relin_key": key,
            "galois_keys": n_keys * key,
            "automorphism_index": n_keys * r.n,  # rlwe.NewEvaluator: an N-entry table per Galois key
            # Counted once an operation writes them (written_by).
            "evaluator_buffers": self.evaluator_buffers(r),
            # Hoisted rotations of an input rotated several times share one decomposition buffer
            # (BaseRNSDecompositionVectorSize: Q QP polynomials), allocated in the generated function.
            "hoisting_buffer": r.q * qp if any(t.get("hoisted") for t in program["terms"]) else 0,
        }

    def written_by(self, term, by_id, r, levels):
        op = term["op"]
        written = {}
        # A key switch writes into most of the buffers: count them all. Rescale and Mul by a
        # plaintext write only hefloat's buffQ[0], one Q polynomial.
        buff_q0 = r.poly(r.q)
        if op in ("rotate", "SumVec", "square") or is_cipher_mul(term, by_id):
            written["evaluator_buffers"] = {
                "buffQ0": buff_q0, "others": self.evaluator_buffers(r) - buff_q0 - self.unused_decomposition(r)}
        elif op in ("mul", "rescale"):
            written["evaluator_buffers"] = {"buffQ0": buff_q0}
        if op == "rotate" and by_id[term["operands"][0]].get("hoisted"):
            written["hoisting_buffer"] = {"all": None}  # DecomposeNTT writes all of it
        if op == "bootstrap":
            written["bootstrap_buffers"] = {"all": None}
        return written

    def operation(self, term, by_id, r, level, levels, buffer, sizes):
        op = term["op"]
        old = buffer or 0
        if op == "bootstrap":
            # Bootstrap returns a new ciphertext allocated at MaxLevel + 3 (SlotsToCoeffs depth); the
            # old one is dropped once it returns. While it runs: its ciphertexts (bootstrap_work).
            new = r.ciphertext(r.max_level + 3)
            return new, new + self._bootstrap_work
        size = max(r.ciphertext(level), old)  # ring.Poly.Resize keeps the rows of the highest level
        transient = size - old
        if op in ("SumVec", "negate"):
            transient += r.ciphertext(level)  # RotateNew / MulNew temporary
        return size, transient

    def baseline(self, program, r):
        key = (r.log_n, r.q, r.p, program["params"]["ring_type"])
        if key in self.baseline_bytes:
            return self.baseline_bytes[key]
        return int(self.GO_RUNTIME) + WORD * self.setup_objects(r, program["params"]["ring_type"])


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
        self._params: dict = {}  # the program's parameters, set by setup()

    def ring(self, program):
        # gen_func_heongpu puts a bootstrapping program in one context: the circuit's primes, the
        # bootstrapping primes above them, and log_p_boot as P.
        r = ring_of(program)
        if not has_bootstrap(program):
            return r
        return Ring(r.log_n, r.q + heongpu_bootstrap.BOOT_PRIMES, len(program["params"]["log_p_boot"]), r.q)

    def input_words(self, r):
        # An input is encrypted over all of Q, then dropped in place: mod_drop_inplace keeps its buffer.
        return r.ciphertext(r.q - 1)

    def bootstrapping(self, program, r):
        """The bootstrapping objects, made after the circuit's keys: the encoded matrices
        (generate_bootstrapping_params), its Galois keys (bootstrapping_key_indexs and the
        conjugation key), the ephemeral sparse secret key (Q' * N) and its two switching keys."""
        key = r.switching_key(self.digits(r))
        s = heongpu_bootstrap.structure(r.log_n)
        return {
            "bootstrap_matrices": heongpu_bootstrap.matrix_words(r.log_n, r.levels, r.p),
            "bootstrap_galois_keys": (s.keys + 1) * key,
            "bootstrap_switch_keys": 2 * key + r.poly(r.q + r.p),
        }

    def setup_transient(self, program, r):
        # generate_bootstrapping_params holds the Vandermonde matrices while it encodes them, before
        # the bootstrapping keys exist: the setup's peak there is its objects without those keys.
        if not has_bootstrap(program):
            return 0
        objects = self.bootstrapping(program, r)
        later = objects["bootstrap_galois_keys"] + objects["bootstrap_switch_keys"]
        return max(0, heongpu_bootstrap.matrix_generation_words(r.log_n, r.q, r.p) - later)

    def digits(self, r):
        # context.cu: one P prime selects KEYSWITCHING_METHOD_I (one digit per Q prime), more select
        # METHOD_II with d digits (KeySwitchParameterGenerator), d = ceil(Q / P).
        return r.q if r.p == 1 else math.ceil(r.q / r.p)

    # gen_func_heongpu emits rescale_inplace after relinearize, after multiply_plain and after a
    # square; an explicit rescale term only rescales an operand holding a product not rescaled yet.
    def level_drop(self, term, by_id, unrescaled):
        op = term["op"]
        if op in ("relin", "square", "mod_switch"):
            return 1
        if op == "mul" and not is_cipher_mul(term, by_id):
            return 1  # multiply_plain_inplace + rescale_inplace
        if op == "rescale":
            return 1 if term["operands"][0] in unrescaled else 0
        return 0

    def setup(self, program, r):
        self._params = program["params"]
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
        } | (self.bootstrapping(program, r) if has_bootstrap(program) else {})

    def operation(self, term, by_id, r, level, levels, buffer, sizes):
        op = term["op"]
        ops = term["operands"]
        cur = level + 1  # Q - depth: primes of the result
        src = sizes.get(ops[0], self.input_words(r)) if ops else 0
        transient = 0
        if buffer is None:
            # `heongpu::Ciphertext cX(context)` allocates a full ciphertext, then `cX = cY` copies.
            transient += r.ciphertext(r.q - 1)
        qp = r.q + r.p
        if op == "bootstrap":
            # `cX = cY` copies the operand unless cX is its buffer, then `cX = bootstrap(ops, cX)`
            # (heongpu_bootstrap): the new ciphertext replaces the buffer once the call returns.
            copy = 0 if by_id[ops[0]].get("object") == term.get("object") else src
            out, work = heongpu_bootstrap.bootstrap_work(
                r.log_n, self._params["log_q"], r.p, self._params["log_scale"], src, levels[ops[0]])
            return out, max(transient, work) + copy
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
            # Only an operand holding a product not rescaled yet is rescaled (level_drop).
            done = level == levels[ops[0]]
            return src, transient + (0 if done else 4 * r.n * qp)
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
        return r.poly(r.q) + 2 * r.ciphertext(r.q - 1) + 5 * r.poly(r.q + r.p)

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
