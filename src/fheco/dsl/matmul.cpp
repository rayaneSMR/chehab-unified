#include "fheco/dsl/matmul.hpp"

#include "fheco/dsl/compiler.hpp"
#include "fheco/dsl/ops_overloads.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

using namespace std;

namespace fheco
{
namespace
{
// The baby-step size giving the fewest rotations: each input ciphertext by its baby steps, each output
// ciphertext's sums by its giant steps. With one of each, the fewest rotation keys.
int best_bsgs_base(const PlaintextMatrix &matrix, int slots)
{
  int best = 1;
  size_t fewest = numeric_limits<size_t>::max();
  for (int n1 = 1; n1 <= min(slots, 256); n1 <<= 1)
  {
    set<pair<size_t, int>> babies, giants;
    for (size_t out = 0; out < matrix.blocks().size(); ++out)
      for (size_t in = 0; in < matrix.blocks()[out].size(); ++in)
        for (const auto &[diagonal, values] : matrix.blocks()[out][in])
        {
          const int rotation = ((diagonal % slots) + slots) % slots;
          const int baby = n1 > 1 ? rotation & (n1 - 1) : 0;
          const int giant = n1 > 1 ? ((rotation / n1) * n1) & (slots - 1) : rotation;
          if (baby) babies.emplace(in, baby);
          if (giant) giants.emplace(out, giant);
        }
    if (babies.size() + giants.size() < fewest) { fewest = babies.size() + giants.size(); best = n1; }
  }
  return best;
}
}

namespace
{
struct RotationPlan
{
  struct Diagonal { int d, j, a, g; };
  size_t count = 0;
  int block = 0, folds = 0;
  vector<pair<int, int>> small, big;
  vector<Diagonal> diagonals;
};
ofstream plain_layers;
vector<RotationPlan> rotation_plans;
size_t next_plan = 0;
vector<int> activation_plans;  // the baby-step bound of each Chebyshev polynomial
size_t next_activation = 0;

Tensor planned_matmul(const Tensor &input, const PlaintextMatrix &matrix, const RotationPlan &plan, int slots)
{
  if (matrix.blocks().size() != 1 || matrix.blocks()[0].size() != 1 || matrix.fold_count() > 0)
    throw invalid_argument("a rotation plan is for one ciphertext in, one out, without folding");
  const auto &diagonals = matrix.diagonals();
  if (diagonals.size() != plan.count || plan.diagonals.size() != plan.count)
    throw invalid_argument("the rotation plan is for another layer: " + to_string(plan.count) + " diagonals, not " +
                           to_string(diagonals.size()));
  LayerScope layer(ir::Func::LayerKind::linear, 1);
  const auto mod = [&](long long k) { return static_cast<int>(((k % slots) + slots) % slots); };

  // The weights of the diagonals that share a small and a big rotation: they are on different blocks.
  map<pair<int, int>, vector<double>> weights;
  set<int> used;
  for (const auto &item : plan.diagonals)
  {
    if (mod(static_cast<long long>(item.a) + item.g + static_cast<long long>(item.j) * plan.block) != item.d ||
        !used.insert(item.d).second)
      throw invalid_argument("rotation plan: wrong decomposition of diagonal " + to_string(item.d));
    auto &w = weights[{item.g, item.a}];
    if (w.empty()) w.assign(slots, 0.0);
    const auto &values = diagonals.at(item.d);
    for (int slot = 0; slot < static_cast<int>(values.size()); ++slot)
    {
      if (values[slot] == 0.0) continue;
      if (plan.folds > 0 && (slot >= plan.block || item.j < 0 || item.j >= 1 << plan.folds))
        throw invalid_argument("rotation plan: an output slot is outside the folded block");
      w[mod(static_cast<long long>(slot) + static_cast<long long>(item.j) * plan.block + item.g)] += values[slot];
    }
  }

  const auto rotated = [&](const Ciphertext &c, int k) { return mod(k) == 0 ? c : c << mod(k); };
  map<int, Ciphertext> small{{0, input.ciphertexts()[0]}}, sums;
  for (const auto &[a, from] : plan.small) small.emplace(a, rotated(small.at(from), a - from));
  const auto add_to = [&](int g, const Ciphertext &c) {
    const auto [it, first] = sums.emplace(g, c);
    if (!first) it->second = it->second + c;
  };
  for (const auto &[at, w] : weights)
  {
    PackedVal packed(slots, 0);
    for (int slot = 0; slot < slots; ++slot)
      packed[slot] = w[slot] != 0.0 && round(w[slot]) == 0.0 ? (w[slot] > 0.0 ? 1 : -1) : static_cast<integer>(round(w[slot]));
    add_to(at.first, small.at(at.second) * Plaintext(w, packed));
  }
  for (const auto &[g, into] : plan.big) add_to(into, rotated(sums.at(g), g - into));
  Ciphertext result = sums.at(0);
  for (int i = 0; i < plan.folds; ++i) result = result + rotated(result, plan.block << i);
  return Tensor({rescale(result)}, matrix.output_shape(), matrix.layout(), static_cast<size_t>(matrix.output_gap()));
}
} // namespace

void write_plain_layers(const string &path)
{
  plain_layers.open(path);
  if (!plain_layers) throw invalid_argument("cannot write " + path);
}

void read_rotation_plan(const string &path)
{
  ifstream file(path);
  if (!file) throw invalid_argument("cannot read " + path);
  rotation_plans.clear();
  activation_plans.clear();
  next_plan = next_activation = 0;
  for (string line; getline(file, line);)
  {
    istringstream in(line);
    string item;
    if (!(in >> item)) continue;
    if (item == "activation")
    {
      int baby = 0;
      if (!(in >> baby) || baby < 2 || (baby & (baby - 1))) throw invalid_argument(path + ": not a power of two: " + line);
      activation_plans.push_back(baby);
      continue;
    }
    if (item != "layer" && rotation_plans.empty()) throw invalid_argument(path + ": no layer before: " + line);
    if (item == "layer")
    {
      RotationPlan plan;
      in >> plan.count >> plan.block >> plan.folds;
      rotation_plans.push_back(plan);
    }
    else if (item == "diagonal")
    {
      RotationPlan::Diagonal d{};
      in >> d.d >> d.j >> d.a >> d.g;
      rotation_plans.back().diagonals.push_back(d);
    }
    else if (item == "small" || item == "big")
    {
      pair<int, int> step;
      in >> step.first >> step.second;
      (item == "small" ? rotation_plans.back().small : rotation_plans.back().big).push_back(step);
    }
    else in.setstate(ios::failbit);
    if (!in) throw invalid_argument(path + ": cannot read: " + line);
  }
}

Tensor matmul(const Tensor &input, const PlaintextMatrix &matrix)
{
  const int slots = static_cast<int>(Compiler::active_func()->slot_count());
  if (matrix.total_slots() != slots)
    throw invalid_argument("matrix slot count must match active function slot count");
  const auto &blocks = matrix.blocks();
  if (blocks.at(0).size() != input.ciphertexts().size())
    throw invalid_argument("matmul: the matrix and the input have different numbers of ciphertexts");
  if (matrix.non_zero_diagonal_count() == 0) throw invalid_argument("matmul: matrix has no non-zero diagonals");
  if (plain_layers.is_open())
  {
    if (blocks.size() != 1 || blocks[0].size() != 1 || matrix.fold_count() > 0)
      throw invalid_argument("the plain form of a layer is for one ciphertext in, one out, without folding");
    size_t used = 0;
    for (const auto &[index, values] : matrix.diagonals())
      for (size_t slot = 0; slot < values.size(); ++slot)
        if (values[slot] != 0.0) used = max(used, slot + 1);
    plain_layers << used;
    for (const auto &[index, values] : matrix.diagonals()) plain_layers << ' ' << ((index % slots) + slots) % slots;
    plain_layers << '\n';
    return Tensor(input.ciphertexts(), matrix.output_shape(), matrix.layout(), static_cast<size_t>(matrix.output_gap()));
  }
  if (!rotation_plans.empty())
  {
    if (next_plan == rotation_plans.size()) throw invalid_argument("the rotation plan has too few layers");
    return planned_matmul(input, matrix, rotation_plans[next_plan++], slots);
  }
  LayerScope layer(ir::Func::LayerKind::linear, blocks.size());

  vector<int> indices;
  unordered_set<int> known;
  for (const auto &row : blocks)
    for (const auto &block : row)
      for (const auto &[index, values] : block)
        if (known.insert(index).second) indices.push_back(index);
  Compiler::register_layer_diags(indices);

  int n1 = Compiler::canonical_bsgs_base();
  if (n1 <= 0) n1 = best_bsgs_base(matrix, slots);
  n1 = min(n1, slots);

  // An input ciphertext's baby steps serve every output ciphertext; an output ciphertext's giant step rotates
  // the sum over every input ciphertext.
  map<pair<size_t, int>, Ciphertext> baby_steps;
  const auto product_of = [&](size_t in, int baby, const vector<double> &values, int giant) {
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
    return baby_steps.at({in, baby}) * Plaintext(double_vals, packed);
  };

  struct Diagonal { size_t in; int index; int baby; };
  vector<map<int, vector<Diagonal>>> giant_groups(blocks.size());
  for (size_t out = 0; out < blocks.size(); ++out)
    for (size_t in = 0; in < blocks[out].size(); ++in)
      for (const auto &[index, values] : blocks[out][in])
      {
        const int rotation = ((index % slots) + slots) % slots;
        const int baby = n1 > 1 ? rotation & (n1 - 1) : 0;
        const int giant = n1 > 1 ? ((rotation / n1) * n1) & (slots - 1) : rotation;
        giant_groups[out][giant].push_back({in, index, baby});
      }
  for (const auto &groups : giant_groups)
    for (const auto &[giant, group] : groups)
      for (const auto &diagonal : group)
        if (const pair<size_t, int> key{diagonal.in, diagonal.baby}; baby_steps.find(key) == baby_steps.end())
        {
          const Ciphertext &x = input.ciphertexts()[diagonal.in];
          baby_steps.emplace(key, diagonal.baby == 0 ? x : x << diagonal.baby);
        }

  vector<Ciphertext> outputs;
  for (size_t out = 0; out < blocks.size(); ++out)
  {
    if (giant_groups[out].empty()) throw invalid_argument("matmul: an output ciphertext reads no input");
    Ciphertext accumulator;
    bool first_group = true;
    for (const auto &[giant, group] : giant_groups[out])
    {
      Ciphertext inner_sum;
      bool first_entry = true;
      for (const auto &diagonal : group)
      {
        const Ciphertext product =
          product_of(diagonal.in, diagonal.baby, blocks[out][diagonal.in].at(diagonal.index), giant);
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
    outputs.push_back(rescale(accumulator));
  }
  return Tensor(outputs, matrix.output_shape(), matrix.layout(), static_cast<size_t>(matrix.output_gap()));
}

Tensor poly_activate(const Tensor &input, const vector<double> &coefficients)
{
  if (coefficients.empty()) throw invalid_argument("poly_activate: coefficients must not be empty");
  const auto &xs = input.ciphertexts();
  LayerScope layer(ir::Func::LayerKind::activation, xs.size());
  const auto on_each = [&](const function<Ciphertext(const Ciphertext &)> &f) {
    return Tensor(each_ciphertext(xs.size(), [&](size_t k) { return f(xs[k]); }), input.shape(), input.layout(),
                  input.gap());
  };
  if (coefficients.size() == 3 && coefficients[0] == 0.0 && coefficients[1] == 0.0 && coefficients[2] == 1.0)
    return on_each([](const Ciphertext &x) { return x * x; });
  // x^2 + x (the SiLU approximation of the ResNets) with ciphertext operations only, as the
  // ResNets with x^2 run. Built by the generic path below (x * 1 + 1, then * x, with plaintext
  // scalars), the Lattigo programs of the SiLU ResNets failed at their first bootstrap, the
  // ciphertext reaching it with a scale larger than its modulus ("initial Q/Scale = 0").
  if (coefficients.size() == 3 && coefficients[0] == 0.0 && coefficients[1] == 1.0 && coefficients[2] == 1.0)
    return on_each([](const Ciphertext &x) { return x * x + x; });
  const auto scalar = [](double value) { return Plaintext(static_cast<integer>(round(value))); };
  if (coefficients.size() == 1)
    return on_each([&](const Ciphertext &x) { return x * scalar(0.0) + scalar(coefficients[0]); });
  return on_each([&](const Ciphertext &x) {
    Ciphertext result = x * scalar(coefficients.back());
    for (int degree = static_cast<int>(coefficients.size()) - 2; degree >= 0; --degree)
    {
      if (coefficients[degree] != 0.0) result = result + scalar(coefficients[degree]);
      if (degree > 0) result = result * x;
    }
    return result;
  });
}

namespace
{
// For ciphertext `part` of `like`: a plaintext holding value(k) on the slot of the k-th value of `like` in
// (channel, row, column) order, and zero elsewhere. The packed (integer) form mirrors matmul's: rounded,
// with the sign kept for values that round to zero.
Plaintext on_slots(const Tensor &like, size_t part, const function<double(size_t)> &value)
{
  const size_t slots = Compiler::active_func()->slot_count();
  vector<double> values(slots, 0.0);
  const auto &s = like.shape();
  size_t k = 0;
  for (size_t c = 0; c < s.channels; ++c)
    for (size_t h = 0; h < s.height; ++h)
      for (size_t w = 0; w < s.width; ++w, ++k)
        if (const size_t slot = like.slot_index(c, h, w); slot / slots == part) values[slot % slots] = value(k);
  PackedVal packed(slots, 0);
  for (size_t i = 0; i < slots; ++i)
    packed[i] = values[i] != 0.0 && round(values[i]) == 0.0 ? (values[i] > 0.0 ? 1 : -1)
                                                           : static_cast<integer>(round(values[i]));
  return Plaintext(values, packed);
}

Plaintext constant_on(const Tensor &like, size_t part, double value)
{
  return on_slots(like, part, [value](size_t) { return value; });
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

// The polynomial of ciphertext `part` of x.
class ChebyshevEvaluator
{
public:
  // The baby-step bound: among the powers of two up to the degree, the one that evaluates the polynomial in
  // the fewest levels, then the fewest ciphertext products, then the fewest plaintext products. Or the one given.
  ChebyshevEvaluator(const Tensor &x, size_t part, const vector<double> &coefficients, int baby = 0) : x_(x), part_(part)
  {
    T_.emplace(1, x.ciphertexts()[part]);
    baby_ = baby;
    if (baby) return;
    const int degree = static_cast<int>(coefficients.size()) - 1;
    baby_ = 2;
    SplitCost best = split_cost(coefficients, 2);
    for (int b = 4; b <= max(2, degree); b *= 2)
      if (const SplitCost c = split_cost(coefficients, b); c < best)
      {
        best = c;
        baby_ = b;
      }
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
    Ciphertext prod = qv.constant ? rescale(tn * constant_on(x_, part_, qv.c)) : *qv.ct * tn;
    if (rv.constant) return {false, 0.0, rv.c != 0.0 ? prod + constant_on(x_, part_, rv.c) : prod};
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
    Ciphertext tk = a == b ? twice - constant_on(x_, part_, 1.0) : twice - T(1);
    return T_.emplace(k, tk).first->second;
  }

  Value leaf(const vector<double> &p)
  {
    Ciphertext sum;
    bool first = true;
    for (int i = 1; i < static_cast<int>(p.size()); ++i)
    {
      if (p[i] == 0.0) continue;
      const Ciphertext term = rescale(T(i) * constant_on(x_, part_, p[i]));
      sum = first ? term : sum + term;
      first = false;
    }
    if (first) return {true, p[0], nullopt};
    if (p[0] != 0.0) sum = sum + constant_on(x_, part_, p[0]);
    return {false, 0.0, sum};
  }

  const Tensor &x_;
  size_t part_;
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
  const auto &xs = input.ciphertexts();
  LayerScope layer(ir::Func::LayerKind::add, xs.size());
  const bool by_channel = bias.size() == s.channels;
  return Tensor(each_ciphertext(xs.size(), [&](size_t part) {
                  return xs[part] +
                    on_slots(input, part, [&](size_t k) { return by_channel ? bias[k / per_channel] : bias[k]; });
                }),
                input.shape(), input.layout(), input.gap());
}

Tensor scale(const Tensor &input, double factor)
{
  const auto &xs = input.ciphertexts();
  LayerScope layer(ir::Func::LayerKind::activation, xs.size());
  return Tensor(each_ciphertext(xs.size(), [&](size_t part) {
                  return rescale(xs[part] * constant_on(input, part, factor));
                }),
                input.shape(), input.layout(), input.gap());
}

Tensor chebyshev(const Tensor &input, const vector<double> &coefficients)
{
  if (coefficients.empty()) throw invalid_argument("chebyshev: no coefficients");
  const size_t count = input.ciphertexts().size();
  LayerScope layer(ir::Func::LayerKind::activation, count);
  int baby = 0;
  if (!activation_plans.empty())
  {
    if (next_activation == activation_plans.size()) throw invalid_argument("the plan has too few activations");
    baby = activation_plans[next_activation++];
  }
  return Tensor(each_ciphertext(count, [&](size_t part) {
                  ChebyshevEvaluator evaluator(input, part, coefficients, baby);
                  const Value v = evaluator.eval(coefficients);
                  if (v.constant) throw invalid_argument("chebyshev: constant polynomial");
                  return *v.ct;
                }),
                input.shape(), input.layout(), input.gap());
}

Tensor orion_relu(const Tensor &input, int scale_bound, const vector<vector<double>> &sign)
{
  if (scale_bound < 1) throw invalid_argument("orion_relu: scale_bound must be a positive integer");
  const Tensor x = scale_bound == 1 ? input : scale(input, 1.0 / scale_bound);
  Tensor s = x;
  for (const auto &coefficients : sign) s = chebyshev(s, coefficients);
  const size_t count = input.ciphertexts().size();
  LayerScope layer(ir::Func::LayerKind::activation, count);
  return Tensor(each_ciphertext(count, [&](size_t part) {
                  const Ciphertext y = x.ciphertexts()[part] * s.ciphertexts()[part];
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
                  return result;
                }),
                input.shape(), input.layout(), input.gap());
}
} // namespace fheco
