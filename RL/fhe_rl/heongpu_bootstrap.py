"""HEonGPU 1.1.4's CKKS bootstrapping, sized from its source (src/lib/host/ckks/operator.cu, util.cu).

The index logic below is ported from HEonGPU 1.1.4 (Apache License 2.0), translated to Python.

gen_func_heongpu generates bootstrapping as Lattigo's default layout: above the circuit's primes,
SlotsToCoeffs (3 primes), EvalMod (8) and CoeffsToSlots (4), P = log_p_boot, and
HEArithmeticOperator::regular_bootstrapping with EvalModConfig(level_start)'s defaults (K 16, cosine
of degree 30, 3 double angles) and EncodingMatrixConfig(type, level_start)'s (BSGS ratio 2, 4 pieces
for CoeffsToSlots, 3 for SlotsToCoeffs).

Nothing here is measured or fitted:
- ``structure`` ports the index logic of HEonGPU's Vandermonde class (generate_E_diagonals_index,
  split_E, split_E_inv, seperate_func, bsgs_index, find_best_bsgs_split, generate_key_indexs): the
  diagonals of each matrix piece, its baby and giant steps, and the rotation keys;
- ``Simulator`` replays regular_bootstrapping call by call, allocating and freeing what each HEonGPU
  function allocates and frees on the device pool, to give the peak of the pool during a bootstrap.
Sizes are in 64-bit words; N/2 Complex64 (16 bytes) is N words.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from functools import lru_cache

# The layout gen_func_heongpu writes (Lattigo v5.0.7's defaults): primes per phase and their bits.
STC_PRIMES, STC_BITS = 3, 39
EVAL_MOD_PRIMES, EVAL_MOD_BITS = 8, 60
CTS_PRIMES, CTS_BITS = 4, 56
BOOT_PRIMES = STC_PRIMES + EVAL_MOD_PRIMES + CTS_PRIMES
STC_PIECES, CTS_PIECES = 3, 4  # EncodingMatrixConfig: piece_ = 4 for CoeffsToSlots, 3 otherwise
BSGS_RATIO = 2.0
SINE_DEGREE, DOUBLE_ANGLE = 30, 3  # EvalModConfig(level_start)
EPHEMERAL_SECRET_WEIGHT = 32


def boot_log_q(log_q: list[int]) -> list[int]:
    """The context's Q: the circuit's primes, then SlotsToCoeffs, EvalMod and CoeffsToSlots."""
    return list(log_q) + [STC_BITS] * STC_PRIMES + [EVAL_MOD_BITS] * EVAL_MOD_PRIMES + [CTS_BITS] * CTS_PRIMES


# ----------------------------------------------------------------------------------------------
# Vandermonde index logic
# ----------------------------------------------------------------------------------------------

def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _bsgs_index(array: list[int], n1: int):
    groups, temp, giant, baby = [], [], set(), set()
    prev = (array[0] // n1) * n1
    for rot in array:
        g = (rot // n1) * n1
        if g != prev:
            groups.append(temp)
            temp, prev = [], g
        temp.append(g + rot % n1)
        giant.add(g)
        baby.add(rot % n1)
    groups.append(temp)
    return groups, sorted(giant), sorted(baby)


def _best_split(array: list[int], slots: int, ratio: float) -> int:
    # find_best_bsgs_split, in float as HEonGPU computes it.
    best, best_diff, n1 = 1, float("inf"), 1
    while n1 < slots:
        _, giant, baby = _bsgs_index(array, n1)
        if len(giant) > 1 and len(baby) > 1:
            diff = _f32(abs(_f32(_f32(_f32(len(baby)) / _f32(len(giant))) - _f32(ratio))))
            if diff < best_diff:
                best, best_diff = n1, diff
        n1 <<= 1
    return best


def _diagonals(index: list[int], sizes: list[int], pieces: int, log_slots: int, inverse: bool):
    """split_E (SlotsToCoeffs) or split_E_inv (CoeffsToSlots): the diagonals of each piece."""
    slots, mask = 1 << log_slots, (1 << log_slots) - 1
    k, m = divmod(log_slots, pieces)
    per_piece = [k + (1 if i < m else 0) for i in range(pieces)]
    counter, split_index = 0, []
    for i in range(pieces):
        temp = []
        for _ in range(per_piece[i]):
            size = 2 if counter == (len(index) - 2 if inverse else 0) else 3
            temp += index[counter:counter + size]
            counter += size
        split_index.append(temp)
    out, counter = [], 0
    for piece in range(pieces):
        loc = 3 if inverse or piece > 0 else 2
        current: list[int] = []
        for step in range(per_piece[piece] - 1):
            products = []
            left = split_index[piece][:sizes[counter]] if step == 0 else current
            for r in left:
                for j in range(sizes[counter + 1 + step]):
                    products.append((split_index[piece][loc + j] + r) & mask)
            current = sorted(set(products))
            loc += 3
        out.append(current)
        counter += per_piece[piece]
    return out


@dataclass(frozen=True)
class Piece:
    diagonals: int  # encoded plaintexts of the piece
    baby: int  # baby-step rotations (rot_n2), the baby_results of multiply_matrix


@dataclass(frozen=True)
class Structure:
    stc: tuple[Piece, ...]
    cts: tuple[Piece, ...]
    keys: int  # bootstrapping_key_indexs(): rotation steps; the Galois key adds the conjugation


@lru_cache(maxsize=None)
def structure(log_n: int) -> Structure:
    log_slots = log_n - 1  # regular bootstrapping of the full slots
    slots = 1 << log_slots
    e_index, e_size = [], []
    for i in range(1, log_slots + 1):  # generate_E_diagonals_index
        b = slots >> i
        e_index += [0, b] if i == 1 else [0, b, slots - b]
        e_size.append(2 if i == 1 else 3)
    inv_index, inv_size = [], []
    for i in range(log_slots, 0, -1):  # generate_E_inv_diagonals_index
        b = slots >> i
        inv_index += [0, b] if i == 1 else [0, b, slots - b]
        inv_size.append(2 if i == 1 else 3)
    stc = _diagonals(e_index, e_size, STC_PIECES, log_slots, inverse=False)
    cts = _diagonals(inv_index, inv_size, CTS_PIECES, log_slots, inverse=True)
    keys: list[int] = []

    def pieces(mats):
        out = []
        for diags in mats:
            groups, giant, baby = _bsgs_index(diags, _best_split(diags, slots, BSGS_RATIO))
            out.append((diags, groups, giant, baby))
        return out

    stc_p, cts_p = pieces(stc), pieces(cts)
    for _, groups, giant, _ in cts_p + stc_p:  # generate_key_indexs
        for g in giant:
            if g != 0 and g not in keys:
                keys.append(g)
        for j, group in enumerate(groups):
            for idx in group:
                if idx - giant[j] != 0 and idx - giant[j] not in keys:
                    keys.append(idx - giant[j])
    return Structure(tuple(Piece(len(d), len(b)) for d, _, _, b in stc_p),
                     tuple(Piece(len(d), len(b)) for d, _, _, b in cts_p), len(keys))


# ----------------------------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------------------------

def stc_start(q_circuit: int) -> int:
    return q_circuit + STC_PRIMES - 1


def eval_mod_start(q_circuit: int) -> int:
    return stc_start(q_circuit) + EVAL_MOD_PRIMES


def cts_start(q_circuit: int) -> int:
    return eval_mod_start(q_circuit) + CTS_PRIMES


def matrix_words(log_n: int, q_circuit: int, p: int) -> int:
    """encode_V_matrixs / encode_V_inv_matrixs: piece m keeps its diagonals over the
    start_level + 2 - pieces + m primes of Q at its level, and P."""
    s, n = structure(log_n), 1 << log_n
    words = 0
    for pieces, start in ((s.stc, stc_start(q_circuit)), (s.cts, cts_start(q_circuit))):
        for m, piece in enumerate(pieces):
            words += piece.diagonals * (start + 2 - len(pieces) + m + p) * n
    return words


def matrix_generation_words(log_n: int, q: int, p: int) -> int:
    """What generate_bootstrapping_params holds on top of the encoded matrices while it encodes
    the last one: the Vandermonde object's V and V_inv matrices and their rotated copies (one N/2
    Complex64 vector per diagonal each) and encode_V_inv_matrixs' temp_full (Q' * N)."""
    s, n = structure(log_n), 1 << log_n
    diagonals = sum(x.diagonals for x in s.stc + s.cts)
    return 2 * diagonals * n + (q + p) * n


# ----------------------------------------------------------------------------------------------
# The bootstrap, call by call
# ----------------------------------------------------------------------------------------------

@dataclass
class Ct:
    words: int  # its device buffer
    level: int
    scale: float  # log2
    relin: bool = False  # relinearization_required_: add and constants then make 3 polynomials


@dataclass
class Simulator:
    log_n: int
    log_q: list[int]  # the whole context's Q
    p: int
    log_scale: int  # scale_boot_: the scale given to generate_bootstrapping_params
    in_use: int = 0
    peak: int = 0
    pw: dict = field(default_factory=dict)

    def __post_init__(self):
        self.n = 1 << self.log_n
        self.q = len(self.log_q)
        self.qp = self.q + self.p
        self.d0 = math.ceil(self.q / self.p)  # d_leveled[0]

    # pool
    def alloc(self, words: int) -> int:
        self.in_use += words
        self.peak = max(self.peak, self.in_use)
        return words

    def free(self, words: int) -> None:
        self.in_use -= words

    def temp(self, words: int) -> None:
        self.alloc(words)
        self.free(words)

    def replace(self, ct: Ct, words: int) -> None:
        """memory_set: the new buffer is allocated while the old one is alive."""
        self.alloc(words)
        self.free(ct.words)
        ct.words = words

    def copy(self, ct: Ct) -> Ct:
        return Ct(self.alloc(ct.words), ct.level, ct.scale, ct.relin)

    def release(self, *cts: Ct) -> None:
        for ct in cts:
            self.free(ct.words)

    # primitives
    def full(self) -> Ct:  # operator_ciphertext: 2 * Q_size * N
        return Ct(self.alloc(2 * self.q * self.n), self.q - 1, 0.0)

    def mod_drop(self, ct: Ct) -> None:  # mod_drop_ckks_leveled_inplace: temp_mod_drop_ N * Q
        self.temp(self.n * self.q)
        ct.level -= 1

    def rescale(self, ct: Ct) -> None:  # rescale_inplace_ckks_leveled: temp_rescale 4 * N * Q'
        self.temp(4 * self.n * self.qp)
        ct.scale -= self.log_q[ct.level]
        ct.level -= 1

    def relinearize(self, ct: Ct) -> None:  # temp_relin N * Q * Q' + 2 * N * Q'; buffer kept
        self.temp(self.n * self.q * self.qp + 2 * self.n * self.qp)
        ct.relin = False

    def multiply(self, a: Ct, b: Ct, out: Ct) -> None:  # multiply_ckks: 3 * N * cdc
        self.replace(out, 3 * self.n * (a.level + 1))
        out.level, out.scale, out.relin = a.level, a.scale + b.scale, True

    def add(self, a: Ct, b: Ct | None, out: Ct) -> None:  # add, sub, add_plain_complex, scale_up
        self.replace(out, (3 if a.relin else 2) * self.n * (a.level + 1))
        out.level, out.scale, out.relin = a.level, a.scale, a.relin

    def keyswitch(self, ct: Ct, out: Ct) -> None:
        """switchkey_ckks_method_II, apply_galois (conjugate): output 2 * N * cdc and
        temp_rotation 5 * N * Q + 2 * N * d0 * Q' + 2 * N * Q'."""
        new = self.alloc(2 * self.n * (ct.level + 1))
        self.temp(5 * self.n * self.q + 2 * self.n * self.d0 * self.qp + 2 * self.n * self.qp)
        self.free(out.words)
        out.words, out.level, out.scale = new, ct.level, ct.scale

    def aligned(self, a: Ct, b: Ct):
        """Copies of a and b, the higher dropped to the lower level (gen_power, evaluate_poly_*)."""
        ta, tb = self.copy(a), self.copy(b)
        for t in (ta, tb):
            while t.level > min(a.level, b.level):
                self.mod_drop(t)
        return ta, tb

    def multiply_matrix(self, ct: Ct, pieces: tuple[Piece, ...]) -> Ct:
        """multiply_matrix: the pieces from the last; each holds its hoisted decomposition, baby-step
        results and giant-step buffers until its final ModDown and rescale."""
        n, q, p = self.n, self.q, self.p
        result = self.copy(ct)
        for piece in reversed(pieces):
            cdc = result.level + 1
            pql = cdc + p  # = current_rns_mod_count
            d = math.ceil(cdc / p)  # d_leveled[level]
            local = (2 * n * q  # temp0
                     + 2 * n * d * pql  # temp3
                     + 2 * pql * n * piece.baby  # baby_results
                     + 2 * n * pql  # temp4
                     + pql * n  # Pc0
                     + 3 * 2 * pql * n  # gs_accum, u_pql, permuted_gs
                     + cdc * n  # u1_Q
                     + 2 * n * d * pql  # temp3_gs
                     + 2 * n * pql)  # temp4_gs
            self.alloc(local)
            self.replace(result, 2 * cdc * n)  # final_ct moved into the result
            self.rescale(result)
            self.free(local)
        return result

    def coeff_to_slot(self, ct: Ct, cts: tuple[Piece, ...]) -> tuple[Ct, Ct]:
        c1 = self.multiply_matrix(ct, cts)
        c2 = self.full()
        self.keyswitch(c1, c2)  # conjugate
        r0 = self.full()
        self.add(c1, c2, r0)
        r1 = self.full()
        self.add(c1, c2, r1)  # sub
        self.release(c1, c2)
        return r0, r1

    # EvalMod
    def gen_power(self, power: int) -> None:
        pw = self.pw
        if power in pw:
            return
        if power & (power - 1) == 0:
            a = b = power // 2
            c = 0
        else:
            k = math.ceil(math.log2(power)) - 1
            a, b = (1 << k) - 1, power + 1 - (1 << k)
            c = abs(a - b)  # Chebyshev
        self.gen_power(a)
        self.gen_power(b)
        out = Ct(0, 0, 0.0)
        pw[power] = out
        if pw[a].level != pw[b].level:
            ta, tb = self.aligned(pw[a], pw[b])
            self.multiply(ta, tb, out)
            self.release(ta, tb)
        else:
            self.multiply(pw[a], pw[b], out)
        self.relinearize(out)
        self.rescale(out)
        self.add(out, out, out)  # add_inplace(x, x)
        if c == 0:
            self.add(out, None, out)  # add_plain_complex(-1)
        else:
            self.gen_power(c)
            if out.level != pw[c].level:
                tc, to = self.aligned(pw[c], out)
                self.add(to, tc, out)  # sub(tmp1, tmp, x)
                self.release(tc, to)
            else:
                self.add(out, pw[c], out)  # sub_inplace

    def from_basis(self, target_scale: float, target_level: int, degree: int) -> Ct:
        """evaluate_poly_from_polynomial_basis."""
        result = self.full()
        result.level, result.scale = target_level, target_scale
        self.add(result, None, result)  # add_plain_complex(coeffs[0])
        for i in range(1, degree + 1):
            xi = self.copy(self.pw[i])
            encoded = self.alloc(self.q * self.n)  # encoded_coeff_i
            self.temp(self.n)  # quick_ckks_encoder_constant_complex: message_gpu
            xi.scale += self.log_q[target_level]
            if result.level != xi.level:
                tx, tr = self.aligned(xi, result)
                self.add(tx, tr, result)
                self.release(tx, tr)
            else:
                self.add(result, xi, result)
            self.free(encoded)
            self.release(xi)
        return result

    def recurse(self, target_level: int, target_scale: float, degree: int, max_deg: int, lead: bool,
                log_split: int) -> Ct:
        """evaluate_poly_recurse, on the polynomial's degree, max_deg_ and lead_ (split_coeffs)."""
        split = 1 << log_split
        if degree < split:
            if lead and log_split > 1 and max_deg % (1 << (log_split + 1)) > (1 << (log_split - 1)):
                return self.recurse(target_level, target_scale, degree, max_deg, lead,
                                    math.ceil(math.log2(degree)) >> 1)
            if lead:
                target_scale += self.log_q[target_level]
            return self.from_basis(target_scale, target_level, degree)
        next_power = split
        while next_power < (degree >> 1) + 1:
            next_power <<= 1
        q_degree, q_max = degree - next_power, max_deg
        r_degree = next_power - 1
        r_max = next_power - 1 if max_deg == degree else max_deg - (degree - next_power + 1)
        qi = self.log_q[target_level] if lead else self.log_q[target_level + 1]
        power = self.pw[next_power]
        result_q = self.recurse(target_level + 1, target_scale + qi - power.scale, q_degree, q_max, lead,
                                log_split)
        if result_q.scale >= self.log_scale - 1:  # result_q.scale_ >= scale_boot_ / 2
            self.rescale(result_q)
        if result_q.level != power.level:
            tq, tp = self.aligned(result_q, power)
            self.multiply(tq, tp, result_q)
            self.release(tq, tp)
        else:
            self.multiply(result_q, power, result_q)
        self.relinearize(result_q)
        result_r = self.recurse(result_q.level, result_q.scale, r_degree, r_max, False, log_split)
        if result_q.level != result_r.level:
            tq, tr = self.aligned(result_q, result_r)
            self.add(tq, tr, result_q)
            self.release(tq, tr)
        else:
            self.add(result_q, result_r, result_q)
        self.release(result_r)
        return result_q

    def evaluate_poly(self, ct: Ct, target_scale: float) -> Ct:
        self.pw = {1: self.copy(ct)}
        log_degree = math.ceil(math.log2(SINE_DEGREE))
        log_split = optimal_split(log_degree)
        for power in range((1 << log_split) - 1, 0, -1):
            self.gen_power(power)
        for i in range(log_split, log_degree):
            self.gen_power(1 << i)
        result = self.recurse(ct.level - log_degree + 1, target_scale, SINE_DEGREE, SINE_DEGREE, True, log_split)
        if result.scale - self.log_q[result.level] >= target_scale - 1:
            self.rescale(result)
        self.release(*self.pw.values())
        self.pw = {}
        return result

    def eval_mod(self, ct: Ct) -> Ct:
        start = eval_mod_start(self.q - BOOT_PRIMES)
        taylor = self.copy(ct)
        taylor.scale = self.log_q[start]  # scaling_factor_: 2^bits of the prime at level_start
        target = taylor.scale
        depth = math.ceil(math.log2(SINE_DEGREE + 1))  # Polynomial::depth
        for i in range(DOUBLE_ANGLE):
            target = (target + self.log_q[start - depth - DOUBLE_ANGLE + i + 1]) / 2
        result = self.evaluate_poly(taylor, target)
        self.release(taylor)  # cipher_taylor = evaluate_poly(...)
        for _ in range(DOUBLE_ANGLE):
            self.multiply(result, result, result)
            self.relinearize(result)
            self.add(result, result, result)
            self.add(result, None, result)  # add_plain_complex(-sqrt2pi)
            self.rescale(result)
        return result

    def bootstrap(self, x_words: int, x_level: int, x_scale: float) -> Ct:
        """The generated bootstrap(): x (held by the caller) is dropped to Q0 in place, then
        regular_bootstrapping. Returns the output; self.peak - the caller's state is the work."""
        s = structure(self.log_n)
        for _ in range(x_level):
            self.temp(self.n * self.q)  # mod_drop_inplace
        x = Ct(0, 0, x_scale)
        scaled = self.copy(Ct(x_words, 0, x_scale))
        self.add(x, None, scaled)  # scale_up: multiply_const_plain_complex into a new output
        # mod_up_from_q0
        after_ks = self.full()
        self.keyswitch(scaled, after_ks)  # dense to sparse
        intt = self.alloc(2 * self.n)
        c_raised = self.full()
        self.keyswitch(c_raised, c_raised)  # sparse to dense
        self.free(intt)
        self.release(after_ks)
        self.add(c_raised, None, c_raised)  # scale_up to scaling_factor / message_ratio
        r0, r1 = self.coeff_to_slot(c_raised, s.cts)
        sin0 = self.eval_mod(r0)
        sin1 = self.eval_mod(r1)
        # slot_to_coeff
        result = self.copy(sin1)
        self.add(result, sin0, result)
        out = self.multiply_matrix(result, s.stc)
        self.release(result, scaled, c_raised, r0, r1, sin0, sin1)
        return out


def optimal_split(log_degree: int) -> int:
    log_split = log_degree >> 1
    a = (1 << log_split) + (1 << (log_degree - log_split)) + log_degree - log_split - 3
    b = (1 << (log_split + 1)) + (1 << (log_degree - log_split - 1)) + log_degree - log_split - 4
    return log_split + 1 if a > b else log_split


def bootstrap_work(log_n: int, log_q: list[int], p: int, log_scale: int, x_words: int,
                   x_level: int) -> tuple[int, int]:
    """(words of the bootstrap's output, words the bootstrap adds at its peak on top of the state
    before it, its input included)."""
    sim = Simulator(log_n, boot_log_q(log_q), p, log_scale)
    out = sim.bootstrap(x_words, x_level, float(log_scale))
    return out.words, sim.peak
