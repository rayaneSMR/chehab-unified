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
            raise NotImplementedError("bootstrapping is not modelled yet")
        level[t["id"]] = lv
    return level


def peak_memory(program: dict, curve: list | None = None) -> Breakdown:
    """Peak live bytes of the program, by component.

    If ``curve`` is a list, it receives one ``(term_id, bytes_during, bytes_after)`` per
    operation: the live bytes while the operation runs, and once its dead buffers are freed.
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
        if prev is None or lv > prev:
            size = ring.ciphertext(lv)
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
            curve.append((t["id"], total, after))
    best.realloc_garbage = garbage
    return best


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
        b = peak_memory(program)
        parts = ", ".join(f"{k} {v:.1f}" for k, v in b.as_mb().items() if v)
        print(f"{Path(path).stem}: {parts} | peak at op {b.peak_index} | realloc garbage {b.realloc_garbage / MB:.1f} MB")
