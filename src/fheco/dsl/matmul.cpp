#include "fheco/dsl/matmul.hpp"

#include "fheco/dsl/compiler.hpp"
#include "fheco/dsl/ops_overloads.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

using namespace std;

namespace fheco
{
namespace
{
int best_bsgs_base(const vector<int> &diagonals, int slots)
{
  int best = 1;
  size_t fewest_keys = numeric_limits<size_t>::max();
  for (int n1 = 1; n1 <= min(slots, 256); n1 <<= 1)
  {
    unordered_set<int> keys;
    for (int diagonal : diagonals)
    {
      const int rotation = ((diagonal % slots) + slots) % slots;
      const int baby = n1 > 1 ? rotation & (n1 - 1) : 0;
      const int giant = n1 > 1 ? ((rotation / n1) * n1) & (slots - 1) : rotation;
      if (baby) keys.insert(baby);
      if (giant) keys.insert(giant);
    }
    if (keys.size() < fewest_keys) { fewest_keys = keys.size(); best = n1; }
  }
  return best;
}
}

Tensor matmul(const Tensor &input, const PlaintextMatrix &matrix)
{
  const int slots = static_cast<int>(Compiler::active_func()->slot_count());
  if (matrix.total_slots() != slots)
    throw invalid_argument("matrix slot count must match active function slot count");
  const auto &diagonals = matrix.diagonals();
  if (diagonals.empty()) throw invalid_argument("matmul: matrix has no non-zero diagonals");
  LayerScope layer(ir::Func::LayerKind::linear);

  vector<int> indices;
  indices.reserve(diagonals.size());
  for (const auto &[index, values] : diagonals) indices.push_back(index);
  Compiler::register_layer_diags(indices);

  int n1 = Compiler::canonical_bsgs_base();
  if (n1 <= 0) n1 = best_bsgs_base(indices, slots);
  n1 = min(n1, slots);

  struct Diagonal { int index; int baby; };
  map<int, vector<Diagonal>> giant_groups;
  for (int index : indices)
  {
    const int rotation = ((index % slots) + slots) % slots;
    const int baby = n1 > 1 ? rotation & (n1 - 1) : 0;
    const int giant = n1 > 1 ? ((rotation / n1) * n1) & (slots - 1) : rotation;
    giant_groups[giant].push_back({index, baby});
  }

  const Ciphertext x = input.ciphertext();
  unordered_map<int, Ciphertext> baby_steps;
  for (const auto &[giant, group] : giant_groups)
    for (const auto &diagonal : group)
      if (baby_steps.find(diagonal.baby) == baby_steps.end())
        baby_steps.emplace(diagonal.baby, diagonal.baby == 0 ? x : x << diagonal.baby);

  Ciphertext accumulator;
  bool first_group = true;
  for (const auto &[giant, group] : giant_groups)
  {
    Ciphertext inner_sum;
    bool first_entry = true;
    for (const auto &diagonal : group)
    {
      const auto &values = diagonals.at(diagonal.index);
      vector<double> double_vals(slots, 0.0);
      PackedVal packed(slots, 0);
      for (int slot = 0; slot < slots; ++slot)
      {
        const int source = ((slot - giant) % slots + slots) % slots;
        const double value = source < static_cast<int>(values.size()) ? values[source] : 0.0;
        double_vals[slot] = value;
        packed[slot] = value != 0.0 && round(value) == 0.0
          ? (value > 0.0 ? 1 : -1)
          : static_cast<integer>(round(value));
      }
      const Ciphertext product = baby_steps.at(diagonal.baby) * Plaintext(double_vals, packed);
      if (first_entry) { inner_sum = product; first_entry = false; }
      else inner_sum = inner_sum + product;
    }
    const Ciphertext result = giant == 0 ? inner_sum : inner_sum << giant;
    if (first_group) { accumulator = result; first_group = false; }
    else accumulator = accumulator + result;
  }
  if (matrix.fold_count() > 0)
  {
    int block_height = slots >> matrix.fold_count();
    for (int step = block_height; step < slots; step <<= 1)
      accumulator = accumulator + (accumulator << step);
  }
  accumulator = rescale(accumulator);
  return Tensor(accumulator, matrix.output_shape(), matrix.layout(), static_cast<size_t>(matrix.output_gap()));
}

Tensor poly_activate(const Tensor &input, const vector<double> &coefficients)
{
  if (coefficients.empty()) throw invalid_argument("poly_activate: coefficients must not be empty");
  LayerScope layer(ir::Func::LayerKind::activation);
  if (coefficients.size() == 3 && coefficients[0] == 0.0 && coefficients[1] == 0.0 && coefficients[2] == 1.0)
  {
    const Ciphertext x = input.ciphertext();
    return Tensor(x * x, input.shape(), input.layout(), input.gap());
  }
  // x^2 + x (the SiLU approximation of the ResNets) with ciphertext operations only, as the
  // ResNets with x^2 run. Built by the generic path below (x * 1 + 1, then * x, with plaintext
  // scalars), the Lattigo programs of the SiLU ResNets failed at their first bootstrap, the
  // ciphertext reaching it with a scale larger than its modulus ("initial Q/Scale = 0").
  if (coefficients.size() == 3 && coefficients[0] == 0.0 && coefficients[1] == 1.0 && coefficients[2] == 1.0)
  {
    const Ciphertext x = input.ciphertext();
    return Tensor(x * x + x, input.shape(), input.layout(), input.gap());
  }
  const auto scalar = [](double value) { return Plaintext(static_cast<integer>(round(value))); };
  const Ciphertext x = input.ciphertext();
  if (coefficients.size() == 1)
    return Tensor(x * scalar(0.0) + scalar(coefficients[0]), input.shape(), input.layout(), input.gap());
  Ciphertext result = x * scalar(coefficients.back());
  for (int degree = static_cast<int>(coefficients.size()) - 2; degree >= 0; --degree)
  {
    if (coefficients[degree] != 0.0) result = result + scalar(coefficients[degree]);
    if (degree > 0) result = result * x;
  }
  return Tensor(result, input.shape(), input.layout(), input.gap());
}

namespace
{
// A plaintext holding value(channel) on the slots of `like`'s values and zero elsewhere. The packed
// (integer) form mirrors matmul's: rounded, with the sign kept for values that round to zero.
// value(k) for the k-th value of `like` in (channel, row, column) order.
Plaintext on_slots(const Tensor &like, const function<double(size_t)> &value)
{
  const size_t slots = Compiler::active_func()->slot_count();
  vector<double> values(slots, 0.0);
  const auto &s = like.shape();
  size_t k = 0;
  for (size_t c = 0; c < s.channels; ++c)
    for (size_t h = 0; h < s.height; ++h)
      for (size_t w = 0; w < s.width; ++w) values[like.slot_index(c, h, w)] = value(k++);
  PackedVal packed(slots, 0);
  for (size_t i = 0; i < slots; ++i)
    packed[i] = values[i] != 0.0 && round(values[i]) == 0.0 ? (values[i] > 0.0 ? 1 : -1)
                                                           : static_cast<integer>(round(values[i]));
  return Plaintext(values, packed);
}

Plaintext constant_on(const Tensor &like, double value)
{
  return on_slots(like, [value](size_t) { return value; });
}

// A polynomial's value: a ciphertext, or a constant when the polynomial has degree 0.
struct Value
{
  bool constant;
  double c;
  optional<Ciphertext> ct;
};

// What ChebyshevEvaluator spends on p with a given baby-step bound, without building anything: the levels
// (each multiplication one), the ciphertext products and the plaintext products.
struct SplitCost
{
  int depth = 0, ctct = 0, ctpt = 0;
  bool operator<(const SplitCost &o) const { return tie(depth, ctct, ctpt) < tie(o.depth, o.ctct, o.ctpt); }
};

SplitCost split_cost(const vector<double> &coefficients, int baby)
{
  SplitCost cost;
  map<int, int> T{{1, 0}};
  function<int(int)> t = [&](int k) {
    auto it = T.find(k);
    if (it != T.end()) return it->second;
    const int d = max(t((k + 1) / 2), t(k / 2)) + 1;
    ++cost.ctct;
    return T[k] = d;
  };
  // the depth of p's value, -1 for a constant
  function<int(vector<double>)> ev = [&](vector<double> p) {
    while (!p.empty() && p.back() == 0.0) p.pop_back();
    const int degree = static_cast<int>(p.size()) - 1;
    if (degree <= 0) return -1;
    if (degree < baby)
    {
      int d = -1;
      for (int i = 1; i <= degree; ++i)
        if (p[i] != 0.0)
        {
          d = max(d, t(i) + 1);
          ++cost.ctpt;
        }
      return d;
    }
    int n = 1;
    while (2 * n <= degree) n *= 2;
    vector<double> q(degree - n + 1, 0.0), r(p.begin(), p.begin() + n);
    q[0] = p[n];
    for (int i = n + 1; i <= degree; ++i)
    {
      q[i - n] += 2 * p[i];
      r[2 * n - i] -= p[i];
    }
    const int dq = ev(q), dr = ev(r);
    int prod;
    if (dq < 0)
    {
      ++cost.ctpt;
      prod = t(n) + 1;
    }
    else
    {
      ++cost.ctct;
      prod = max(dq, t(n)) + 1;
    }
    return max(prod, dr);
  };
  cost.depth = ev(coefficients);
  return cost;
}

class ChebyshevEvaluator
{
public:
  // The baby-step bound: among the powers of two up to the degree, the one that evaluates the polynomial in
  // the fewest levels, then the fewest ciphertext products, then the fewest plaintext products.
  ChebyshevEvaluator(const Tensor &x, const vector<double> &coefficients) : x_(x)
  {
    const int degree = static_cast<int>(coefficients.size()) - 1;
    baby_ = 2;
    SplitCost best = split_cost(coefficients, 2);
    for (int b = 4; b <= max(2, degree); b *= 2)
      if (const SplitCost c = split_cost(coefficients, b); c < best)
      {
        best = c;
        baby_ = b;
      }
    T_.emplace(1, x.ciphertext());
  }

  Value eval(vector<double> p)
  {
    while (!p.empty() && p.back() == 0.0) p.pop_back();
    const int degree = static_cast<int>(p.size()) - 1;
    if (degree <= 0) return {true, degree == 0 ? p[0] : 0.0, nullopt};
    if (degree < baby_) return leaf(p);
    int n = 1;
    while (2 * n <= degree) n *= 2;
    // p = q T_n + r: for n <= i <= degree < 2n, T_i = 2 T_n T_{i-n} - T_{2n-i}, and T_n = T_n T_0.
    vector<double> q(degree - n + 1, 0.0), r(p.begin(), p.begin() + n);
    q[0] = p[n];
    for (int i = n + 1; i <= degree; ++i)
    {
      q[i - n] += 2 * p[i];
      r[2 * n - i] -= p[i];
    }
    const Value qv = eval(q), rv = eval(r);
    const Ciphertext &tn = T(n);
    Ciphertext prod = qv.constant ? rescale(tn * constant_on(x_, qv.c)) : *qv.ct * tn;
    if (rv.constant) return {false, 0.0, rv.c != 0.0 ? prod + constant_on(x_, rv.c) : prod};
    return {false, 0.0, prod + *rv.ct};
  }

private:
  // T_k from T_{ceil(k/2)} and T_{floor(k/2)}: T_{2m} = 2 T_m^2 - 1, T_{2m+1} = 2 T_{m+1} T_m - T_1;
  // the doubling is an addition.
  const Ciphertext &T(int k)
  {
    auto it = T_.find(k);
    if (it != T_.end()) return it->second;
    const int a = (k + 1) / 2, b = k / 2;
    const Ciphertext prod = T(a) * T(b);
    const Ciphertext twice = prod + prod;
    Ciphertext tk = a == b ? twice - constant_on(x_, 1.0) : twice - T(1);
    return T_.emplace(k, tk).first->second;
  }

  Value leaf(const vector<double> &p)
  {
    Ciphertext sum;
    bool first = true;
    for (int i = 1; i < static_cast<int>(p.size()); ++i)
    {
      if (p[i] == 0.0) continue;
      const Ciphertext term = rescale(T(i) * constant_on(x_, p[i]));
      sum = first ? term : sum + term;
      first = false;
    }
    if (first) return {true, p[0], nullopt};
    if (p[0] != 0.0) sum = sum + constant_on(x_, p[0]);
    return {false, 0.0, sum};
  }

  const Tensor &x_;
  int baby_;
  map<int, Ciphertext> T_;
};
} // namespace

Tensor add_bias(const Tensor &input, const vector<double> &bias)
{
  const auto &s = input.shape();
  const size_t per_channel = s.height * s.width;
  if (bias.size() != s.channels && bias.size() != s.numel())
    throw invalid_argument("add_bias: one bias per channel or per value");
  LayerScope layer(ir::Func::LayerKind::add);
  const bool by_channel = bias.size() == s.channels;
  return Tensor(input.ciphertext() +
                  on_slots(input, [&](size_t k) { return by_channel ? bias[k / per_channel] : bias[k]; }),
                input.shape(), input.layout(), input.gap());
}

Tensor scale(const Tensor &input, double factor)
{
  LayerScope layer(ir::Func::LayerKind::activation);
  return Tensor(rescale(input.ciphertext() * constant_on(input, factor)), input.shape(), input.layout(), input.gap());
}

Tensor chebyshev(const Tensor &input, const vector<double> &coefficients)
{
  if (coefficients.empty()) throw invalid_argument("chebyshev: no coefficients");
  LayerScope layer(ir::Func::LayerKind::activation);
  ChebyshevEvaluator evaluator(input, coefficients);
  const Value v = evaluator.eval(coefficients);
  if (v.constant) throw invalid_argument("chebyshev: constant polynomial");
  return Tensor(*v.ct, input.shape(), input.layout(), input.gap());
}

Tensor orion_relu(const Tensor &input, int scale_bound, const vector<vector<double>> &sign)
{
  if (scale_bound < 1) throw invalid_argument("orion_relu: scale_bound must be a positive integer");
  const Tensor x = scale_bound == 1 ? input : scale(input, 1.0 / scale_bound);
  Tensor s = x;
  for (const auto &coefficients : sign) s = chebyshev(s, coefficients);
  LayerScope layer(ir::Func::LayerKind::activation);
  const Ciphertext y = x.ciphertext() * s.ciphertext();
  // y * scale_bound by doubling and adding (binary method), additions only.
  Ciphertext result, power = y;
  bool first = true;
  for (int k = scale_bound; k > 0; k >>= 1)
  {
    if (k & 1)
    {
      result = first ? power : result + power;
      first = false;
    }
    if (k > 1) power = power + power;
  }
  return Tensor(result, input.shape(), input.layout(), input.gap());
}
} // namespace fheco
