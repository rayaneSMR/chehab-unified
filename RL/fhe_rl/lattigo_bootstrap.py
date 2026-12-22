"""Lattigo v5.0.7's CKKS bootstrapping, sized from its source and from counts Lattigo itself reports.

The bootstrapping model `lattigo_v5` of the Lattigo profile (profiles/lattigo.yaml). The counts
(the bootstrapping modulus, the number of keys, the vectors and baby steps of each DFT matrix, the
start levels of CoeffsToSlots and SlotsToCoeffs, EvalMod's degree and start level, the memory of the
matrix generation) come from Lattigo: benchmarks/memory_costs/btpcounts builds the bootstrapping
parameters without generating keys and reports them. The sizes are the RNS-CKKS formulas. Sizes are
in 64-bit words.
"""

from __future__ import annotations

import json
from pathlib import Path

# Counts that size Lattigo's bootstrapper (benchmarks/memory_costs/btpcounts), one file per set of
# parameters: computed once (about 20 s) by asking Lattigo, then read from here.
BOOTSTRAP_COUNTS_DIR = Path(__file__).resolve().parent / "bootstrap_counts"
BTPCOUNTS_SRC = Path(__file__).resolve().parents[2] / "benchmarks" / "memory_costs"
_bootstrap_counts: dict[str, dict] = {}
BOOTSTRAP_COUNTS_FIELDS = {"cts_level_start", "stc_level_start", "imag_part", "mod1"}
MATRIX_FIELDS = {"giant_steps"}


def bootstrap_counts(program: dict) -> dict:
    p = program["params"]
    key = "logn{}_q{}_p{}_pboot{}_slots{}".format(
        p["log_n"], "-".join(map(str, p["log_q"])), "-".join(map(str, p["log_p"])),
        "-".join(map(str, p.get("log_p_boot", []))), p.get("log_slots", -1))
    if key in _bootstrap_counts:
        return _bootstrap_counts[key]
    path = BOOTSTRAP_COUNTS_DIR / f"{key}.json"
    # A file written by an older btpcounts lacks the fields added since: generate it again.
    if path.exists():
        old = json.loads(path.read_text())
        stale = not (BOOTSTRAP_COUNTS_FIELDS <= old.keys()
                     and all(MATRIX_FIELDS <= m.keys() for m in old.get("matrices", [])))
    else:
        stale = False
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


def _poly(n: int, primes: int) -> int:
    return primes * n


def _ciphertext(n: int, level: int, polys: int = 2) -> int:
    return polys * (level + 1) * n


def bootstrapper(program: dict, evaluator_buffers) -> dict[str, int]:
    """The bootstrapper (bootstrapping.NewEvaluator and its keys), built on the bootstrapping
    parameters: Lattigo extends Q with the levels of the bootstrap and uses log_p_boot for P.
    ``evaluator_buffers(n, q, p)``: the words of the evaluator's buffers on a ring (the profile's)."""
    b = bootstrap_counts(program)
    n, q, p = 1 << b["log_n"], b["q_count"], b["p_count"]
    n_keys = b["galois_keys"] + b["relin_keys"] + b["ring_switch_keys"]
    return {
        # GenEvaluationKeys: each key 2 * digits * (Q+P) * N, the two encapsulation keys
        # (dense-to-sparse and sparse-to-dense secret) included: they span all of Q and P.
        "bootstrap_keys": (n_keys + b["encapsulation_keys"]) * 2 * b["digits"] * _poly(n, q + p),
        # NewDFTMatrixFromLiteral: one QP plaintext per vector, at the level of its matrix.
        "bootstrap_matrices": sum(m["vectors"] * _poly(n, m["level"] + 1 + p) for m in b["matrices"]),
        # hefloat.NewEvaluator on the bootstrapping parameters: written by the first bootstrap,
        # all of it (ModUp's sparse-to-dense key switch writes every BuffDecompQP polynomial).
        "bootstrap_buffers": evaluator_buffers(n, q, p),
        # bootstrapping.NewParametersFromLiteral: the ring tables of the bootstrapping modulus
        # (ring.NewSubRing, N words forward and N backward per prime of Q and P).
        "bootstrap_rings": 2 * n * (q + p),
        # bootstrapping.NewEvaluator -> hefloat.NewEvaluator: an N-entry automorphism table per
        # Galois key, and its encoder's FFT roots (2N + 1 complex128) and rotGroup (N/2 ints);
        # initialize's encoder, which encodes the matrices: the same, plus buffCmplx (N/2
        # complex128) and buff (a Q polynomial). The key generator of GenEvaluationKeys is
        # freed before the matrices are generated, which reuse its pages.
        "bootstrap_evaluator": b["galois_keys"] * n + 2 * (2 * (2 * n + 1) + n // 2) + n + _poly(n, q),
    }


def power_basis(degree: int) -> int:
    """Ciphertexts in the power basis of he.EvaluatePolynomial for a polynomial of this degree:
    the powers of two up to 2^(logDegree-1) (GenPower), the baby powers below 2^logSplit
    (bignum.OptimalSplit) and every power SplitDegree needs to build them. Parity is not used
    (an upper bound for odd or even polynomials)."""
    if degree < 1:
        return 0
    powers, log_degree, log_split = basis_powers(degree)
    # EvaluatePatersonStockmeyerPolynomialVector: a result and a temporary per split level.
    return len(powers) + 2 * (log_degree - log_split) + 1


def basis_powers(degree: int) -> tuple[set[int], int, int]:
    """The powers of x in he.EvaluatePolynomial's power basis for this degree, logDegree and logSplit
    (see power_basis)."""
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
    return powers, log_degree, log_split


def bootstrap_work(program: dict) -> int:
    """Words the ciphertexts inside one Bootstrap hold at most, its output aside (Lattigo v5.0.7,
    bootstrapping.Evaluator.bootstrap): the largest of its three phases."""
    b = bootstrap_counts(program)
    n, p = 1 << b["log_n"], b["p_count"]
    top = _ciphertext(n, b["q_count"] - 1)  # ModUp's output, at the top of the bootstrapping modulus
    parts = 2 if b["imag_part"] else 1

    def baby_steps(dft: str) -> int:
        # GetPreRotatedCiphertextForDiagonalMatrixMultiplication: one QP ciphertext per baby step
        # (NewElementExtended), kept for its matrix only.
        return max(m["baby_steps"] * 2 * _poly(n, m["level"] + 1 + p) for m in b["matrices"] if m["dft"] == dft)

    # CoeffsToSlotsNew: ModUp's output, zV (CopyNew), ctReal and ctImag, and a matrix's baby steps.
    cts = 2 * top + parts * _ciphertext(n, b["cts_level_start"]) + baby_steps("cts")
    # EvalMod (Mod1Evaluator.EvaluateNew), part after part: the parts, the first part's result, and
    # the power basis of the polynomials, at the level EvalMod starts at.
    m = b["mod1"]
    basis = max(power_basis(m["degree"]), power_basis(m["inv_degree"]))
    mod1 = (2 * parts - 1 + basis) * _ciphertext(n, m["level_start"])
    # SlotsToCoeffsNew: EvalMod's results and a matrix's baby steps (the output is the result).
    stc = parts * _ciphertext(n, b["stc_level_start"]) + baby_steps("stc")
    return max(cts, mod1, stc)


def setup_transient(program: dict) -> int:
    """The DFT matrices' values as Lattigo generates them before encoding them (big-number complex
    diagonals, GenMatrices), measured by btpcounts: freed once the bootstrapper is built."""
    return bootstrap_counts(program)["dft_generation_bytes"] // 8
