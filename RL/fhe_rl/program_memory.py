"""Peak-memory accounting of a compiled CHEHAB program (Lattigo backend).

Reads a ``chehab-program/1`` export (written by ``--export-program``, see
src/fheco/code_gen/program_export.hpp) and replays the generated program in
order, counting the bytes every live object holds. Every size below follows
from the Lattigo v5.0.7 source, cited per term, so the model has no fitted
coefficient; what it cannot see (Go runtime, ring tables, GC slack) is left
to a separately measured term.

Sizes, with N the ring degree, Q the number of ciphertext primes, P the
number of key-switching primes and dnum = ceil(Q / P):
  * a polynomial over l primes holds N * l uint64 (ring.NewPoly, one slice per prime)
  * a ciphertext at level l is 2 polynomials over l + 1 primes (rlwe.NewCiphertext)
  * a plaintext constant is 1 polynomial at MaxLevel (hefloat.NewPlaintext(params, MaxLevel))
  * a key-switching key is dnum x 2 polynomials over Q + P primes (rlwe.GadgetCiphertext)
  * the evaluator keeps an N-entry automorphism index per Galois key (rlwe.NewEvaluator)

A reused buffer keeps its largest level: ring.Poly.Resize only shortens the
slice of per-prime rows, and the dropped rows stay reachable from the backing
array. A buffer is live from its first write to its last use, since Go frees a
local after its last use.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

WORD = 8  # bytes per uint64 coefficient
MB = 1024 * 1024

# Levels a bootstrap spends in SlotsToCoeffs (bootstrapping.DefaultSlotsToCoeffsFactorizationDepth;
# gen_main_go keeps the default). SlotsToCoeffsNew allocates the bootstrapped ciphertext at
# LevelStart = MaxLevel + this depth (bootstrapping/parameters.go), and the rescales that bring
# it down to MaxLevel only shorten its row slices, so it keeps MaxLevel + 1 + this depth rows.
S2C_DEPTH = 3


@dataclass(frozen=True)
class Ring:
    log_n: int
    q: int  # ciphertext primes (MaxLevel + 1)
    p: int  # key-switching primes

    @property
    def n(self) -> int:
        return 1 << self.log_n

    @property
    def dnum(self) -> int:
        return math.ceil(self.q / self.p)

    @property
    def max_level(self) -> int:
        return self.q - 1

    def poly(self, primes: int) -> int:
        return self.n * primes * WORD

    def ciphertext(self, level: int, degree: int = 1) -> int:
        return (degree + 1) * self.poly(level + 1)

    def plaintext(self) -> int:
        return self.poly(self.q)

    def qp_poly(self) -> int:
        return self.poly(self.q + self.p)

    def decomp_buffer(self) -> int:
        # BaseRNSDecompositionVectorSize(MaxLevelQ, 0) = (levelQ + 0 + 1) / (0 + 1) = Q polynomials,
        # as both rlwe.NewEvaluatorBuffers and the generated hoisting code call it with levelP = 0.
        return self.q * self.qp_poly()

    def switching_key(self) -> int:
        return self.dnum * 2 * self.qp_poly()


@dataclass
class Breakdown:
    """Bytes per component at the peak operation, plus the peak position."""

    components: dict[str, int] = field(default_factory=dict)
    peak_index: int = -1
    peak_term: int | None = None
    realloc_garbage: int = 0  # bytes left to the GC by buffers reallocated at a higher level
    missing: list[str] = field(default_factory=list)  # components counted as 0 for lack of a cost

    @property
    def total(self) -> int:
        return sum(self.components.values())

    def as_mb(self) -> dict[str, float]:
        out = {k: v / MB for k, v in self.components.items()}
        out["total"] = self.total / MB
        return out


def ring_of(program: dict) -> Ring:
    params = program["params"]
    if params is None:
        raise ValueError("program has no CKKS parameters")
    return Ring(params["log_n"], len(params["log_q"]), len(params["log_p"]))


def bootstrapper_bytes(structure: dict) -> dict[str, int]:
    """Bytes the bootstrapper keeps, from the structure the cost profiler prints
    (``bootstrap_structure``: the QP polynomials of each key and DFT matrix, by level).

    A QP polynomial at levels (lq, lp) holds lq + 1 + lp + 1 rows of N uint64. The keys are the
    Galois keys (the conjugation key among them), the relinearization key and the encapsulation
    keys (bootstrapping.EvaluationKeys). The DFT matrices are the diagonals of the
    CoeffsToSlots and SlotsToCoeffs linear transformations (he.NewLinearTransformation). The
    bootstrapper also builds a CKKS evaluator on the bootstrapping ring
    (bootstrapping.NewEvaluator), sized like ``static_bytes``' evaluator buffers and automorphism
    indexes; its small DFT, Mod1 and polynomial evaluators are not counted.
    """
    n = 1 << structure["log_n"]

    def size(polys: dict | None) -> int:
        if not polys:
            return 0
        total = 0
        for levels, count in polys.items():
            lq, lp = map(int, levels.split("/"))
            total += count * (lq + 1 + lp + 1) * n * WORD
        return total

    key_kinds = ("galois", "relin", "dense_to_sparse", "sparse_to_dense", "n1_to_n2", "n2_to_n1",
                 "real_to_cmplx", "cmplx_to_real")
    boot = Ring(structure["log_n"], structure["q"], structure["p"])
    evaluator = static_bytes(boot, structure["galois_count"])
    return {
        "keys": sum(size(structure.get(k)) for k in key_kinds),
        "dft_matrices": size(structure["c2s"]) + size(structure["s2c"]),
        "evaluator": evaluator["evaluator_buffers"] + evaluator["automorphism_index"],
    }


def static_bytes(ring: Ring, n_rotation_keys: int) -> dict[str, int]:
    """Objects created before the circuit runs, whatever the program."""
    return {
        # kgen.GenSecretKeyNew: 1 QP polynomial; GenPublicKeyNew: 2 QP polynomials.
        "secret_public_key": 3 * ring.qp_poly(),
        "relin_key": ring.switching_key(),
        "galois_keys": n_rotation_keys * ring.switching_key(),
        "automorphism_index": n_rotation_keys * ring.n * WORD,
        # rlwe.NewEvaluatorBuffers: BuffCt (degree 2 at MaxLevel), BuffQP[6], BuffInvNTT,
        # BuffDecompQP, BuffBitDecomp; ckks evaluatorBuffers: buffQ[3].
        "evaluator_buffers": ring.ciphertext(ring.max_level, degree=2)
        + 6 * ring.qp_poly()
        + ring.poly(ring.q)
        + ring.decomp_buffer()
        + ring.n * WORD
        + 3 * ring.poly(ring.q),
    }


def term_levels(program: dict, ring: Ring) -> dict[int, int]:
    """Level of every ciphertext term, replaying the rescales the generator emits."""
    terms = {t["id"]: t for t in program["terms"]}
    level: dict[int, int] = {}
    for t in program["terms"]:
        if t["type"] != "cipher":
            continue
        if t["role"] == "input":
            level[t["id"]] = ring.max_level
            continue
        if t["role"] != "op":
            continue
        cipher_ops = [o for o in t["operands"] if terms[o]["type"] == "cipher"]
        lv = min(level[o] for o in cipher_ops) if cipher_ops else ring.max_level
        op = t["op"]
        # gen_func_lattigo emits MulRelin followed by Rescale for cipher x cipher products.
        if op == "square" or (op == "mul" and len(cipher_ops) == 2):
            lv -= 1
        elif op in ("rescale", "mod_switch"):
            lv -= 1
        elif op == "bootstrap":
            # Bootstrapper.Bootstrap returns a ciphertext at the residual MaxLevel.
            lv = ring.max_level
        level[t["id"]] = lv
    return level


def peak_memory(program: dict, curve: list | None = None,
                bootstrapper: tuple[int, int, int] | None = None) -> Breakdown:
    """Peak live bytes of the program, by component.

    ``bootstrapper`` is (bytes the bootstrapper keeps: parameters, keys, DFT matrices, buffers;
    bytes live inside one Bootstrap call above what was live before it; bytes one call
    allocates), measured by the cost profiler. Without it a program that bootstraps gets 0 for
    them, and the result lists them in ``missing``.

    If ``curve`` is a list, it receives one ``(term_id, bytes_during, bytes_after, allocated)``
    per operation: the live bytes while the operation runs, once its dead buffers are freed,
    and the bytes the operation allocates (a new or grown buffer, a temporary, and at the
    first operation the hoisting buffer).
    """
    if program["backend"] != "lattigo":
        raise NotImplementedError(f"backend {program['backend']!r} is not modelled yet")
    ring = ring_of(program)
    terms = program["terms"]
    by_id = {t["id"]: t for t in terms}
    level = term_levels(program, ring)

    static = static_bytes(ring, len(program["rotation_steps"]))
    n_consts = sum(1 for t in terms if t["role"] == "const")
    plain_inputs = {t["label"] for t in terms if t["role"] == "input" and t["type"] == "plain"}
    static["weight_plaintexts"] = (n_consts + len(plain_inputs)) * ring.plaintext()
    n_bootstraps = sum(1 for t in terms if t["role"] == "op" and t["op"] == "bootstrap")
    missing = []
    if n_bootstraps and bootstrapper is None:
        missing = ["bootstrapper", "bootstrap_call"]
    btp_static, btp_call, btp_alloc = bootstrapper if n_bootstraps and bootstrapper else (0, 0, 0)
    if n_bootstraps:
        static["bootstrapper"] = btp_static

    # Buffer lifetimes, in operation order. Input ciphertexts sit in the caller's map and
    # outputs in the result map, so both stay live for the whole call.
    ops = [t for t in terms if t["role"] == "op"]
    inputs = [t for t in terms if t["role"] == "input" and t["type"] == "cipher"]
    pinned = {t["object"] for t in inputs}
    pinned |= {t["object"] for t in ops if t.get("output")}

    first_write: dict[int, int] = {}
    last_use: dict[int, int] = {}
    for i, t in enumerate(ops):
        obj = t["object"]
        first_write.setdefault(obj, i)
        last_use[obj] = i
        for o in t["operands"]:
            src = by_id[o]
            if src["type"] == "cipher" and "object" in src:
                last_use[src["object"]] = i

    # Hoisting is decided per term (an input rotated two or more times), not per buffer: a
    # buffer that later holds another term is rotated through the plain path.
    hoisted = {t["id"] for t in terms if t.get("hoisted")}
    hoist_span = None
    if hoisted:
        rot = [i for i, t in enumerate(ops) if t["op"] == "rotate" and t["operands"][0] in hoisted]
        if rot:
            # buffDecompQP is allocated at the top of the function and last read by the final hoisted rotation.
            hoist_span = (0, rot[-1])
    hoist_bytes = ring.decomp_buffer()

    input_objects = {t["object"] for t in inputs}
    alloc_level: dict[int, int] = {o: ring.max_level for o in input_objects}
    live_inputs = len(input_objects) * ring.ciphertext(ring.max_level)
    dies_after: dict[int, list[int]] = {}
    for o, i in last_use.items():
        if o not in pinned:
            dies_after.setdefault(i, []).append(o)

    buffers = 0  # bytes of the live non-input buffers, kept up to date as the sweep goes
    garbage = 0
    best = Breakdown()
    best_total = -1
    for i, t in enumerate(ops):
        obj = t["object"]
        lv = level[t["id"]]
        prev = alloc_level.get(obj)
        allocated = hoist_bytes if hoist_span and i == hoist_span[0] else 0
        if t["op"] == "bootstrap":
            # `ctX, _ = bootstrapper.Bootstrap(ctY)` binds ctX to a new ciphertext: the buffer it
            # held before becomes garbage, whatever its level.
            size = ring.ciphertext(ring.max_level + S2C_DEPTH)
            allocated += max(btp_alloc, size)  # the call's allocations include its output
            if prev is not None:
                garbage += ring.ciphertext(prev)
                size -= ring.ciphertext(prev)
            alloc_level[obj] = ring.max_level + S2C_DEPTH
            if obj in input_objects:
                live_inputs += size
            else:
                buffers += size
        elif prev is None or lv > prev:
            size = ring.ciphertext(lv)
            allocated += size
            if prev is not None:
                garbage += ring.ciphertext(prev)
                size -= ring.ciphertext(prev)
            alloc_level[obj] = lv
            if obj in input_objects:
                live_inputs += size
            else:
                buffers += size

        transient = 0
        if t["op"] == "SumVec":
            transient = ring.ciphertext(lv)  # RotateNew temporary per halving step
        elif t["op"] == "negate":
            transient = ring.ciphertext(lv)  # NegNew allocates a fresh ciphertext
        elif t["op"] == "bootstrap":
            transient = btp_call
        if t["op"] != "bootstrap":  # a call's temporaries are already in its allocations
            allocated += transient

        comps = dict(static)
        comps["input_ciphertexts"] = live_inputs
        comps["ciphertext_buffers"] = buffers
        comps["hoisting_buffer"] = hoist_bytes if hoist_span and hoist_span[0] <= i <= hoist_span[1] else 0
        comps["op_transient"] = transient
        total = sum(comps.values())
        if total > best_total:
            best_total = total
            best = Breakdown(comps, i, t["id"])

        for o in dies_after.get(i, ()):
            if o not in input_objects:
                buffers -= ring.ciphertext(alloc_level.pop(o))
        if curve is not None:
            after = total - transient - comps["ciphertext_buffers"] + buffers
            if hoist_span and i == hoist_span[1]:
                after -= hoist_bytes
            curve.append((t["id"], total, after, allocated))
    best.realloc_garbage = garbage
    best.missing = missing
    return best


# ---------------------------------------------------------------------------
# Peak RSS: the allocation trace of the generated main() replayed through Go's GC pacing rule.
#
# The live bytes above are what a perfect collector would keep. Go's collector instead lets
# the heap grow to a goal of live * (1 + GOGC/100) (2x with the default GOGC=100) measured at
# the end of the previous cycle, so the RSS also holds the garbage allocated since then.
# Most of that garbage is made before the circuit, mainly by encoding the weights: Lattigo's
# SingleFloat64ToFixedPointCRT allocates ModuliChain() (8Q bytes) and BRedConstants() (24Q
# bytes) for every non-zero coefficient. The trace below lists, in the order of the generated
# main(), what each step allocates and how much of it stays live; simulate_gc replays it.
# ---------------------------------------------------------------------------

# Go's malloc size classes (runtime/sizeclasses.go); larger objects take whole 8 KiB pages.
_SIZE_CLASSES = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288,
                 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 896, 1024, 1152, 1280, 1408, 1536,
                 1792, 2048, 2304, 2688, 3072, 3200, 3456, 4096, 4864, 5376, 6144, 6528, 6784, 6912, 8192,
                 9472, 9728, 10240, 10880, 12288, 13568, 14336, 16384, 18432, 19072, 20480, 21760, 24576,
                 27264, 28672, 32768)
_MIN_HEAP = 4 * MB  # the runtime never sets a heap goal below 4 MiB


def size_class(nbytes: int) -> int:
    if nbytes <= 0:
        return 0
    if nbytes <= _SIZE_CLASSES[-1]:
        return next(c for c in _SIZE_CLASSES if c >= nbytes)
    return math.ceil(nbytes / 8192) * 8192


def slot_count(program: dict) -> int:
    ring = ring_of(program)
    return ring.n if program["params"]["ring_type"] == "conjugate_invariant" else ring.n // 2


def encode_garbage(ring: Ring, slots: int, nonzero_coeffs: int) -> int:
    """Garbage of one Encode of a slots-long []float64 (the values slice and the per-coefficient
    ModuliChain/BRedConstants copies)."""
    return size_class(slots * WORD) + nonzero_coeffs * (size_class(WORD * ring.q) + size_class(3 * WORD * ring.q))


@dataclass
class CostTable:
    """What the parameter-dependent objects cost, measured once per parameter set with the cost
    profiler (allocated bytes, live bytes). Keys and plaintexts are not in it: their sizes come
    from the formulas above."""

    start_live: int
    start_rss: int
    params: tuple[int, int]
    keygen: tuple[int, int]  # KeyGenerator + sk + pk
    keygen_transient: int  # part of keygen that dies once the keys are generated
    relin_key: tuple[int, int]
    galois_key: tuple[int, int]
    encoder: tuple[int, int]
    encryptor_decryptor: tuple[int, int]
    evaluator_fixed: tuple[int, int]  # without the per-key automorphism index
    input_ciphertext: tuple[int, int]
    # Bootstrapper (absent for parameter sets profiled without bootstrapping): what creating its
    # parameters, keys and evaluator costs, and per Bootstrap call (allocated, kept) and the
    # live peak inside the call above what was live before it.
    bootstrap_params: tuple[int, int] | None = None
    bootstrap_keys: tuple[int, int] | None = None
    bootstrap_evaluator: tuple[int, int] | None = None
    bootstrap_call: tuple[int, int] | None = None
    bootstrap_call_peak: int | None = None
    # Seconds per object or step, measured by the profiler (None for tables profiled before it
    # timed its steps). They drive Go's forced collection every 2 minutes (FORCE_GC_PERIOD).
    seconds: dict[str, float] | None = None

    @property
    def bootstrapper(self) -> tuple[int, int, int] | None:
        """(bytes kept, live peak of a call, bytes a call allocates), as peak_memory takes it."""
        if self.bootstrap_keys is None:
            return None
        kept = self.bootstrap_params[1] + self.bootstrap_keys[1] + self.bootstrap_evaluator[1]
        return kept, self.bootstrap_call_peak, self.bootstrap_call[0]

    @classmethod
    def from_profile(cls, path: str | Path, ring: Ring) -> "CostTable":
        rows = {r["step"]: r for r in map(json.loads, open(path))}

        def per(step):
            r = rows[step]
            return r["allocated"] // r["count"], r["live_delta"] // r["count"]

        # The bootstrapper's kept bytes come from the formula when the profile has its structure;
        # the measured allocations stay, as they hold the garbage the GC simulation needs.
        btp = bootstrapper_bytes(rows["bootstrap_structure"]) if "bootstrap_structure" in rows else None

        def kept_from_formula(measured, parts, *names):
            return measured if parts is None else (measured[0], sum(parts[n] for n in names))

        seconds = None
        if "ns" in rows.get("params", {}):
            def sec(step):
                r = rows[step]
                return r["ns"] / r["count"] / 1e9
            seconds = {
                "params": sec("params"), "keygen": sec("sk_pk"), "relin_key": sec("relin_key"),
                "galois_key": sec("galois_keys"), "encoder": sec("encoder"),
                "encryptor_decryptor": sec("encryptor_decryptor"), "evaluator": sec("evaluator_4keys"),
                "weight": sec("weight_plaintexts"), "scalar_weight": sec("scalar_plaintexts"),
                "input_ciphertext": sec("input_ciphertexts"),
            }
            if "bootstrap_call_timed" in rows:
                seconds.update(bootstrap_params=sec("bootstrap_params"), bootstrap_keys=sec("bootstrap_keys"),
                               bootstrap_evaluator=sec("bootstrap_evaluator"),
                               bootstrap_call=sec("bootstrap_call_timed"))

        tables = 4 * ring.n * WORD  # the profiler's evaluator holds 4 Galois keys
        ev_alloc, ev_live = per("evaluator_4keys")
        keygen = per("sk_pk")
        return cls(
            start_live=rows["start"]["live"],
            start_rss=rows["start"]["rss"],
            params=per("params"),
            keygen=keygen,
            keygen_transient=keygen[1] - 3 * ring.qp_poly(),
            relin_key=per("relin_key"),
            galois_key=per("galois_keys"),
            encoder=per("encoder"),
            encryptor_decryptor=per("encryptor_decryptor"),
            evaluator_fixed=(ev_alloc - tables, ev_live - tables),
            input_ciphertext=per("input_ciphertexts"),
            seconds=seconds,
            **({
                "bootstrap_params": per("bootstrap_params"),
                "bootstrap_keys": kept_from_formula(per("bootstrap_keys"), btp, "keys"),
                "bootstrap_evaluator": kept_from_formula(per("bootstrap_evaluator"), btp, "dft_matrices", "evaluator"),
                "bootstrap_call": per("bootstrap_call"),
                "bootstrap_call_peak": rows["bootstrap_call_peak"]["peak_above_before"],
            } if "bootstrap_call_peak" in rows else {}),
        )


COSTS_DIR = Path(__file__).parent / "memory_costs"


def default_costs(program: dict) -> CostTable:
    """The cost table measured for the program's parameter set (benchmarks/memory_costs)."""
    params = program["params"]
    ring = ring_of(program)
    path = COSTS_DIR / f"lattigo_logn{ring.log_n}_q{ring.q}_p{ring.p}_{params['ring_type']}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no cost table for this parameter set: run benchmarks/memory_costs and save it as {path}")
    return CostTable.from_profile(path, ring)


def allocation_trace(program: dict, costs: CostTable,
                     encrypt_timing_reps: int = 1) -> list[tuple[str, int, int, float]]:
    """(step, bytes allocated, change in live bytes, seconds), in the order of the generated
    main(), up to the end of the circuit where the RAM sampler stops. The seconds come from the
    cost table (0 when it has none); circuit operations other than bootstraps count 0 s, since
    they allocate almost nothing."""
    ring = ring_of(program)
    slots = slot_count(program)
    terms = program["terms"]
    n_keys = len(program["rotation_steps"])
    bootstraps = any(t["role"] == "op" and t["op"] == "bootstrap" for t in terms)
    if bootstraps and costs.bootstrapper is None:
        raise NotImplementedError("the cost table has no bootstrapper costs: profile a bootstrapping export")
    secs = costs.seconds or {}

    def ev(name, allocated, live_delta, kind=None):
        return (name, allocated, live_delta, secs.get(kind or name, 0.0))

    trace = [ev("params", *costs.params), ev("keygen", *costs.keygen), ev("relin_key", *costs.relin_key)]
    trace += [ev("galois_key", *costs.galois_key)] * n_keys
    trace.append(ev("keygen_dies", 0, -costs.keygen_transient))
    trace += [ev("encoder", *costs.encoder), ev("encryptor_decryptor", *costs.encryptor_decryptor),
              ev("evaluator", costs.evaluator_fixed[0] + n_keys * ring.n * WORD,
                 costs.evaluator_fixed[1] + n_keys * ring.n * WORD)]
    if bootstraps:  # gen_main_go builds the bootstrapper right after the evaluator
        trace += [ev("bootstrap_params", *costs.bootstrap_params), ev("bootstrap_keys", *costs.bootstrap_keys),
                  ev("bootstrap_evaluator", *costs.bootstrap_evaluator)]

    cipher_inputs = {t["label"] for t in terms if t["role"] == "input" and t["type"] == "cipher"}
    plain_inputs = {t["label"] for t in terms if t["role"] == "input" and t["type"] == "plain"}
    trace += [ev("input_ciphertext", *costs.input_ciphertext)] * len(cipher_inputs)
    trace += [ev("input_plaintext", ring.plaintext() + encode_garbage(ring, slots, ring.n), ring.plaintext(),
                 "weight")] * len(plain_inputs)
    # The encryption timing loop encrypts every input again and keeps nothing.
    trace += [ev("encrypt_timing", costs.input_ciphertext[0], 0, "input_ciphertext")] * (
        len(cipher_inputs) * encrypt_timing_reps)

    for t in terms:
        if t["role"] == "const":
            # A scalar constant encodes to a single non-zero coefficient.
            scalar = bool(t.get("scalar"))
            nonzero = 1 if scalar else ring.n
            trace.append(ev("weight", ring.plaintext() + encode_garbage(ring, slots, nonzero), ring.plaintext(),
                            "scalar_weight" if scalar else "weight"))

    bootstrap_ids = {t["id"] for t in terms if t["role"] == "op" and t["op"] == "bootstrap"}
    curve: list = []
    peak_memory(program, curve, costs.bootstrapper)
    previous = None
    for term_id, _during, after, allocated in curve:
        live_before = previous if previous is not None else after - allocated
        kind = "bootstrap_call" if term_id in bootstrap_ids else "op"
        trace.append(ev("op", allocated, after - live_before, kind))
        previous = after
    return trace


def gc_trigger(goal: float, marked: float, ratio: float = 61 / 64) -> float:
    """Heap size at which Go starts a cycle (runtime/mgcpacer.go, gcControllerState.trigger).

    The runtime picks goal - runway, clamped to [marked + 45/64 (goal - marked),
    max(marked + 61/64 (goal - marked), goal - 4 MiB)]. The runway (what the program allocates
    while marking) depends on timing; with large heaps and fast marking the runtime sits at the
    upper bound, which is the default here (gctrace shows cycles starting at goal - 4 MiB).
    """
    trigger = marked + ratio * (goal - marked)
    if ratio >= 61 / 64 and goal > _MIN_HEAP and goal - _MIN_HEAP > trigger:
        trigger = goal - _MIN_HEAP
    return trigger


# runtime/proc.go: forcegcperiod. sysmon starts a cycle when none has run for this long
# (only after a first cycle has run: gcTriggerTime tests lastgc != 0).
FORCE_GC_PERIOD = 120.0


def simulate_gc(trace: list[tuple], start_live: int, gogc: int = 100, log: list | None = None,
                trigger_ratio: float = 61 / 64, force_period: float | None = FORCE_GC_PERIOD) -> tuple[int, int]:
    """Replay a trace through Go's pacing rule; return (peak heap, number of GC cycles).

    The heap holds everything allocated since the last cycle plus what the last cycle kept.
    The goal is marked * (1 + gogc/100), at least 4 MiB; a cycle starts when the heap reaches
    the trigger (gc_trigger), or when ``force_period`` seconds have passed since the last cycle
    (Go's forced collection; events carry their duration as a 4th element), and keeps the live
    bytes of that moment. Allocations and time are spread linearly over each event, so a cycle
    can start in the middle of one. ``log`` receives (event, heap when the cycle starts, live
    kept, time, forced).
    """
    growth = 1 + gogc / 100
    marked = live = heap = peak = start_live
    goal = max(_MIN_HEAP, growth * marked)
    trigger = gc_trigger(goal, marked, trigger_ratio)
    cycles = 0
    now = 0.0
    last_gc = None  # time of the last cycle
    for event in trace:
        name, allocated, live_delta = event[:3]
        seconds = event[3] if len(event) > 3 else 0.0
        done = 0.0  # fraction of the event already replayed
        while True:
            # Fraction of the event at which the heap reaches the trigger, and at which the
            # forced period expires.
            at_trigger = done + (trigger - heap) / allocated if allocated > 0 else float("inf")
            at_force = float("inf")
            if force_period is not None and last_gc is not None and seconds > 0:
                at_force = (last_gc + force_period - now) / seconds
            at = max(done, min(at_trigger, at_force))
            if at > 1:
                break
            forced = at_force < at_trigger
            heap += allocated * (at - done)
            peak = max(peak, heap)
            done = at
            marked = live + live_delta * at
            if log is not None:
                log.append((name, heap, marked, now + seconds * at, forced))
            heap = marked
            goal = max(_MIN_HEAP, growth * marked)
            trigger = gc_trigger(goal, marked, trigger_ratio)
            last_gc = now + seconds * at
            cycles += 1
        # Objects dying (allocated <= 0) lower the live bytes; the heap keeps them until the next cycle.
        heap += max(allocated, 0) * (1 - done)
        live += live_delta
        peak = max(peak, heap)
        now += seconds
    return int(peak), cycles


def peak_bound(trace: list[tuple], start_live: int, gogc: int = 100,
               force_period: float | None = FORCE_GC_PERIOD, speed: float = 1.0,
               splits: int = 16) -> tuple[int, float]:
    """Upper bound on the peak heap over every possible placement of the GC cycles.

    simulate_gc replays one sequence of cycles; where they fall (the phase of the sawtooth)
    depends on timing the trace does not fix. Whatever the sequence, each tooth starts at a cycle,
    at some moment t, with the heap at the live bytes L(t), and the next cycle starts no later
    than when the heap reaches the goal, growth * L(t), nor later than ``force_period`` seconds
    after t (Go's forced collection). So every tooth is at most
        min(growth * L(t), L(t) + bytes allocated in [t, t + force_period])
    and the peak is at most the maximum of that over all t. Without step timings (or with
    ``force_period`` None), the window runs to the end of the trace.

    ``speed`` divides every duration (1.25 = a machine 25% faster than the profiled one).
    Candidate moments are the event boundaries, plus ``splits`` points inside the events that
    allocate more than 1/1000 of the trace. Returns (bound, the moment t of the highest tooth).
    """
    growth = 1 + gogc / 100
    times, allocs, lives = [0.0], [0.0], [float(start_live)]
    for event in trace:
        seconds = event[3] if len(event) > 3 else 0.0
        times.append(times[-1] + seconds / speed)
        allocs.append(allocs[-1] + max(event[1], 0))
        lives.append(lives[-1] + event[2])
    n = len(trace)
    total = allocs[-1]
    timed = force_period is not None and times[-1] > 0
    big = total / 1000

    best, best_t = float(start_live), 0.0
    j = 0  # last boundary at or before the end of the window; moves forward only
    for i in range(n + 1):
        steps = splits if i < n and allocs[i + 1] - allocs[i] > big else 1
        for k in range(steps):
            f = k / steps
            t = times[i] + f * (times[i + 1] - times[i]) if i < n else times[i]
            a = allocs[i] + f * (allocs[i + 1] - allocs[i]) if i < n else allocs[i]
            live = lives[i] + f * (lives[i + 1] - lives[i]) if i < n else lives[i]
            if timed:
                end = t + force_period
                while j < n and times[j + 1] <= end:
                    j += 1
                window_end = allocs[j]
                if j < n and times[j + 1] > times[j]:
                    window_end += (end - times[j]) / (times[j + 1] - times[j]) * (allocs[j + 1] - allocs[j])
                window = window_end - a
            else:
                window = total - a
            tooth = min(max(_MIN_HEAP, growth * live), live + window)
            if tooth > best:
                best, best_t = tooth, t
    return int(best), best_t


def predict_rss(program: dict, costs: CostTable, gogc: int = 100) -> dict[str, float]:
    """Predicted peak RSS of the generated program, with the terms it comes from (MiB)."""
    trace = allocation_trace(program, costs)
    log: list = []
    peak_heap, cycles = simulate_gc(trace, costs.start_live, gogc, log=log)
    bound_heap, _ = peak_bound(trace, costs.start_live, gogc)
    live_peak = costs.start_live
    live = costs.start_live
    for event in trace:
        live += event[2]
        live_peak = max(live_peak, live)
    return {
        "rss": (costs.start_rss + peak_heap - costs.start_live) / MB,
        "peak_heap": peak_heap / MB,
        "rss_bound": (costs.start_rss + bound_heap - costs.start_live) / MB,  # any GC phase
        "peak_live": live_peak / MB,
        "start_rss": costs.start_rss / MB,
        "gc_cycles": cycles,
        "forced_cycles": sum(1 for entry in log if entry[4]),
        "seconds": sum(event[3] for event in trace),  # 0 when the cost table has no timings
    }


def load(path: str | Path) -> dict:
    with open(path) as f:
        program = json.load(f)
    if program.get("format") != "chehab-program/1":
        raise ValueError(f"{path}: not a chehab-program/1 export")
    return program


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        program = load(path)
        try:
            costs = default_costs(program)
        except FileNotFoundError:
            costs = None
        try:
            b = peak_memory(program, bootstrapper=costs.bootstrapper if costs else None)
        except NotImplementedError as e:
            print(f"{Path(path).stem}: not predicted: {e}")
            continue
        parts = ", ".join(f"{k} {v:.1f}" for k, v in b.as_mb().items() if v)
        print(f"{Path(path).stem}: live peak {parts} | at op {b.peak_index}")
        if b.missing:
            print(f"  live peak excludes {', '.join(b.missing)} (no cost measured yet)")
        try:
            if costs is None:
                default_costs(program)  # raises FileNotFoundError with the expected path
            r = predict_rss(program, costs)
            timing = (f", {r['forced_cycles']} forced after 2 min, {r['seconds']:.0f} s simulated" if r["seconds"]
                      else ", no step timings in the cost table: 2-minute forced cycles not simulated")
            print(f"  peak RSS {r['rss']:.1f} MB (start {r['start_rss']:.1f} + heap {r['peak_heap']:.1f}, "
                  f"{r['gc_cycles']} GC cycles{timing})")
            print(f"  peak RSS bound over every GC phase {r['rss_bound']:.1f} MB")
        except (FileNotFoundError, NotImplementedError) as e:
            print(f"  peak RSS not predicted: {e}")
