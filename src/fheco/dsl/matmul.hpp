#pragma once

#include "fheco/dsl/plaintext_matrix.hpp"

#include <string>
#include <vector>

namespace fheco
{
Tensor matmul(const Tensor &input, const PlaintextMatrix &matrix);

// The rotations of each matmul, in order, from a file that the optimizer wrote (RL/pytrs/rotation_sharing.py), for
// layers of one input and one output ciphertext, without folding. One line per item:
//   layer <diagonals> <block> <k>   the 2^k blocks of <block> slots are added up at the end (k = 0: no folding)
//   small <a> <from>                rot(x, a) is computed by rotating rot(x, from)
//   big <g> <into>                  the sum of g, rotated by g - into, is added to the sum of into (0: the result)
//   diagonal <d> <j> <a> <g>        d = a + g + j block (mod slots), computed on block j
// The small and big rotations are in an order that respects their dependencies.
// The file can also give the baby-step bound of each Chebyshev polynomial, in order (a ReLU has one per polynomial of its
// sign function):
//   activation <b>                  a power of two, at least 2
// Without such lines, chebyshev chooses the bound.
void read_rotation_plan(const std::string &path);

// From now on, each matmul also writes its plain form to this file, for the search of a plan
// (RL/fhe_rl/rotation_plan.py): one line per layer, "<output slots used> <diagonal> <diagonal> ...".
void write_plain_layers(const std::string &path);
Tensor poly_activate(const Tensor &input, const std::vector<double> &coefficients);

// The constants below are placed only on the slots the tensor's values occupy (Tensor::slot_index),
// zero elsewhere, so that slots the tensor leaves empty stay zero.

// input + bias: one bias per channel (added to every value of it), or one per value in (channel, row,
// column) order.
Tensor add_bias(const Tensor &input, const std::vector<double> &bias);

// input * factor, by a plaintext multiplication and a rescale (one level).
Tensor scale(const Tensor &input, double factor);

// sum_i coefficients[i] T_i(input), T_i the Chebyshev polynomials, for values in [-1, 1]. Evaluated by
// splitting on the largest power of two n <= degree, p = q T_n + r (2 T_n T_m = T_{n+m} + T_{|n-m|}),
// down to polynomials below a baby-step bound (Paterson and Stockmeyer 1973), which are linear
// combinations of precomputed T_i. The bound is the power of two giving the fewest levels, then the
// fewest ciphertext products, then the fewest plaintext products; splitting down to degree 1 always
// reaches ceil(log2(degree + 1)) levels.
Tensor chebyshev(const Tensor &input, const std::vector<double> &coefficients);

// Orion's ReLU (orion/nn/activation.py): x * step(x / scale_bound), step the composite of the Chebyshev
// series `sign` on [-1, 1] (the last one approximating 0 below 0 and 1 above). scale_bound is a positive
// integer at least the largest |x|; the final multiplication by it is an addition chain (no level).
Tensor orion_relu(const Tensor &input, int scale_bound, const std::vector<std::vector<double>> &sign);
} // namespace fheco
