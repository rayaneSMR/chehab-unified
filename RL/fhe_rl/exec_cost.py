"""C_exec of a state from the program the compiler generates for it, in modular multiplications.

pytrs.cost.exec_cost_mo counts the operations of the expression tree, whatever level they run at, and
ignores bootstrapping: it rates the Horner form of a degree-14 polynomial (16 GB, bootstrapped) as
cheaper than Estrin's (55 MB, not bootstrapped). Here the cost is that of the compiled program:

* each operation costs the modular multiplications of textbook RNS-CKKS with hybrid key switching
  at the level it runs at (joint_dp.Work: a key switch at level l works on l + 1 primes, so the same
  operation costs more the higher it runs), and each rescale its own; the levels are those of the
  compiler's program (joint_dp.as_compiled replays them, bootstraps included);
* an addition costs one modular addition per coefficient and prime of its two polynomials, counted like
  the modular multiplications of a product by a plaintext (work): else a program with only additions
  would take no time, and nothing that slows it down would be seen;
* each bootstrap costs the operations of Lattigo v5.0.7's bootstrapping circuit, counted from its
  source with the same model (bootstrap_cost), on the bootstrapping parameters.

The cost is a count, not a time: no constant is fitted. RL/MEMORY_BUDGETS.md compares its ratios with
the latencies measured by benchmarks/memory_costs/oplatency.
"""

from __future__ import annotations

import math

from .bootstrap_dp import from_export
from .joint_dp import Work, as_compiled, term_costs, trace
from .lattigo_bootstrap import basis_powers, bootstrap_counts


def work(log_n: int, alpha: int, levels: int, terms: int = 0) -> Work:
    """joint_dp.Work with the additions, which it leaves out since the placement of the bootstraps does not
    change their number."""
    w = Work(log_n, alpha, levels, terms)
    w.by_level["add"] = [2 * (level + 1) for level in range(levels + 1)]
    return w


def _polynomial(w: Work, log_n: int, alpha: int, degree: int, level: int) -> float:
    """he.PolynomialEvaluator.Evaluate of a polynomial of this degree whose input is at this level.
    Power basis: one ciphertext product (and its rescale) per power beyond x, power k computed from
    operands at level - ceil(log2 k) + 1. Paterson-Stockmeyer: one product per split, at most
    2^(logDegree - logSplit) - 1, charged at the level of the giant powers (level - logSplit or
    below, so the charge is an upper bound), and one constant product per coefficient. Parity is
    not used (an upper bound for odd or even polynomials)."""
    if degree < 1:
        return 0.0
    powers, log_degree, log_split = basis_powers(degree)
    at = lambda l: max(0, min(l, len(w.by_level["mul"]) - 1))  # noqa: E731
    cost = 0.0
    for k in powers:
        if k > 1:
            l = at(level - math.ceil(math.log2(k)) + 1)
            cost += w.by_level["mul"][l] + w.by_level["rescale"][l]
    l = at(level - log_split)
    cost += ((1 << (log_degree - log_split)) - 1) * (w.by_level["mul"][l] + w.by_level["rescale"][l])
    cost += (degree + 1) * w.by_level["mul_plain"][at(level)]
    return cost


def _matrix(log_n: int, alpha: int, m: dict) -> float:
    """MultiplyByDiagMatrixBSGS (with GetPreRotatedCiphertextForDiagonalMatrixMultiplication) at the
    matrix's level: one decomposition of the input; per baby step a hoisted rotation (inner product
    with the key, kept in QP); per vector a QP plaintext product of two polynomials; per giant step a
    ModDown of one polynomial and a key switch (INTT, decomposition, inner product); a final ModDown
    of the two results; then the rescale."""
    if m["vectors"] > 1 and m["baby_steps"] == 0 and m["giant_steps"] == 0:
        raise ValueError("a DFT matrix without baby-step giant-step: not modelled")
    s = Work.switch_parts(log_n, alpha, m["level"])
    q = m["level"] + 1
    rescale = 2 * (q * log_n / 2 + m["level"])
    return (s["intt"] + s["decompose"] + m["baby_steps"] * s["inner"] + m["vectors"] * 2 * (q + alpha)
            + m["giant_steps"] * (s["mod_down"] / 2 + s["intt"] + s["decompose"] + s["inner"])
            + s["mod_down"] + rescale)


def bootstrap_cost(program: dict) -> float:
    """One bootstrap of Lattigo v5.0.7 (bootstrapping.Evaluator.bootstrap), in modular multiplications.
    ScaleDown's rescale is left out (one rescale at the program's level)."""
    b = bootstrap_counts(program)
    log_n, alpha, top = b["log_n"], b["p_count"], b["q_count"] - 1
    w = Work(log_n, alpha, top, 0)
    switch = w.by_level["rotate"]
    ntt = log_n / 2
    log_slots = program["params"].get("log_slots", log_n - 1)
    parts = 2 if b["imag_part"] else 1
    # ModUp: the dense-to-sparse key switch at level 0, the INTT of both polynomials, the lift to the
    # top of the bootstrapping modulus with the sparse-to-dense key switch there, the NTT of the
    # first polynomial, and Trace's automorphisms when the slots are fewer than N/2.
    cost = switch[0] + 2 * ntt + switch[top] + (top + 1) * ntt + max(0, log_n - 1 - log_slots) * switch[top]
    # CoeffsToSlots: the matrices, then the conjugation that splits real and imaginary parts (and a
    # rotation that repacks them when the slots are fewer than N/2).
    cts = [m for m in b["matrices"] if m["dft"] == "cts"]
    cost += sum(_matrix(log_n, alpha, m) for m in cts)
    cts_end = min(m["level"] for m in cts) - 1
    cost += switch[cts_end] * (1 + (log_slots < log_n - 1))
    # EvalMod, once per part: the polynomial, the double-angle squarings, the inverse polynomial.
    mod1 = b["mod1"]
    ls = mod1["level_start"]
    for _ in range(parts):
        cost += _polynomial(w, log_n, alpha, mod1["degree"], ls)
        after = ls - mod1["degree"].bit_length()
        for i in range(mod1["double_angle"]):
            l = max(0, after - i)
            cost += w.by_level["square"][l] + w.by_level["rescale"][l]
        cost += _polynomial(w, log_n, alpha, mod1.get("inv_degree", 0),
                            max(0, after - mod1["double_angle"]))
    # SlotsToCoeffs: the matrices (the recombination of the parts is additions).
    cost += sum(_matrix(log_n, alpha, m) for m in b["matrices"] if m["dft"] == "stc")
    return cost


def program_cost(program: dict) -> float:
    """C_exec of an exported program (chehab-program/1), in modular operations."""
    if program.get("backend") == "heongpu" and program["params"].get("bootstrap"):
        raise ValueError("the bootstrap of HEonGPU is not modelled")
    prog = from_export(program)
    params = program["params"]
    w = work(params["log_n"], len(params["log_p"]), prog.l_eff, len(prog.order))
    if params.get("bootstrap"):
        w.bootstrap = bootstrap_cost(program)
    boot = {t["id"]: t["operands"][0] for t in program["terms"] if t.get("op") == "bootstrap"}

    def source(i):
        while i in boot:
            i = boot[i]
        return i
    bootstrapped = list(dict.fromkeys(source(i) for i in boot))
    total, _ = as_compiled(prog, bootstrapped, w, term_costs(trace(prog), w))
    return total
