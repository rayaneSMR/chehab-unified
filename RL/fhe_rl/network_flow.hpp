// The levels of a whole network: its linear layers, its activations, its shortcuts and its bootstraps, as the compiler
// makes them (matmul.cpp for the activations, LevelDAG::get_bootstrap_locations for the lazy placement of the bootstraps).
// A linear layer is one node here: it reads one ciphertext and consumes one level.
// tests/test_merged_agent.py compares the bootstraps, the levels and the time with compiled networks.
#pragma once
#include <algorithm>
#include <climits>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <vector>
using namespace std;

enum Kind { INPUT, LAYER, SCALED, RESCALE, MULTIPLY, SQUARE, ADD, ADD_PLAIN };  // SCALED: a product by a plaintext, before its rescale

struct Node {
  Kind kind;
  int a = -1, b = -1;  // operands
  int part = -1;       // the linear layer
};
struct Step {  // of the network, in the order it is written
  enum { LINEAR, SCALING, POLYNOMIAL, SQUARING, PRODUCT, SUM };
  int kind, a, b, c;  // a, b: the steps read (-1: the input). LINEAR: b its layer, c whether it adds a bias. SCALING: c whether
                      // it adds a constant. POLYNOMIAL: b its number, c the slots it covers. PRODUCT, SUM: a and b,
                      // then for PRODUCT c, the whole number that multiplies it by additions
};
struct Costs {  // modular operations per coefficient at each level (exec_cost.work), and of a bootstrap (0: none)
  vector<double> decompose, rotate, product, rescale, multiply, square, add;
  double bootstrap = 0;
};
struct Flow {
  vector<int> level, others, position;  // of each layer: the level it runs at, the ciphertexts that wait during it, its place
  int bootstraps = 0, live = 0, constants = 0, multiplications = 0;  // live: the most ciphertexts in use outside the layers
  double time = 0;  // outside the layers, bootstraps included
  vector<int> input_level;  // of each polynomial
};

// The Chebyshev polynomial of a ciphertext, split down to degrees below `baby` (ChebyshevEvaluator).
struct Polynomial {
  vector<Node> &nodes;
  int baby, constants = 0;
  map<int, int> powers;

  int add(Kind kind, int a, int b = -1) { nodes.push_back({kind, a, b}); return nodes.size() - 1; }
  int power(int k)
  {
    if (const auto it = powers.find(k); it != powers.end()) return it->second;
    const int x = power((k + 1) / 2), y = power(k / 2), product = add(x == y ? SQUARE : MULTIPLY, x, y);
    const int twice = add(ADD, product, product);
    return powers[k] = x == y ? add(ADD_PLAIN, twice) : add(ADD, twice, power(1));
  }
  int eval(vector<double> p)  // -1: a constant
  {
    while (!p.empty() && p.back() == 0.0) p.pop_back();
    const int degree = int(p.size()) - 1;
    if (degree <= 0) return -1;
    if (degree < baby) {
      int sum = -1;
      for (int i = 1; i <= degree; i++) {
        if (p[i] == 0.0) continue;
        constants++;
        const int term = add(RESCALE, add(SCALED, power(i)));
        sum = sum < 0 ? term : add(ADD, sum, term);
      }
      if (p[0] != 0.0) { constants++; sum = add(ADD_PLAIN, sum); }
      return sum;
    }
    int n = 1;
    while (2 * n <= degree) n *= 2;
    vector<double> q(degree - n + 1, 0.0), r(p.begin(), p.begin() + n);
    q[0] = p[n];
    for (int i = n + 1; i <= degree; i++) { q[i - n] += 2 * p[i]; r[2 * n - i] -= p[i]; }
    const int high = eval(q), low = eval(r), at = power(n);
    int product;
    if (high < 0) { constants++; product = add(RESCALE, add(SCALED, at)); }
    else product = add(MULTIPLY, high, at);
    if (low >= 0) return add(ADD, product, low);
    if (r[0] == 0.0) return product;
    constants++;
    return add(ADD_PLAIN, product);
  }
};

static int consumes(Kind k) { return k == LAYER || k == RESCALE || k == MULTIPLY || k == SQUARE; }

// (levels, products of ciphertexts, products by plaintexts) of a polynomial, by which the compiler chooses.
static tuple<int, int, int> split_cost(const vector<double> &p, int baby)
{
  vector<Node> nodes = {{INPUT}};
  Polynomial poly{nodes, baby};
  poly.powers[1] = 0;
  poly.eval(p);
  vector<int> depth(nodes.size(), 0);
  int most = 0, products = 0, plain = 0;
  for (size_t i = 1; i < nodes.size(); i++) {
    const Node &n = nodes[i];
    depth[i] = max(depth[n.a], n.b < 0 ? 0 : depth[n.b]) + consumes(n.kind);
    most = max(most, depth[i]);
    products += n.kind == MULTIPLY || n.kind == SQUARE;
    plain += n.kind == SCALED;
  }
  return {most, products, plain};
}
static int compiler_split(const vector<double> &p)
{
  int best = 2;
  for (int b = 4; b < int(p.size()); b *= 2) if (split_cost(p, b) < split_cost(p, best)) best = b;
  return best;
}

static Flow flow_of(const vector<Step> &steps, int layers, const vector<vector<double>> &polynomials, const vector<int> &splits,
                    int top, const Costs &costs)
{
  Flow f;
  vector<Node> nodes = {{INPUT}};
  vector<int> result;  // the node of each step
  vector<int> source(polynomials.size(), 0);
  set<tuple<vector<double>, int, int>> stored;  // the compiler stores equal plaintexts once
  set<int> ones;                                // the constant 1 of T_2k = 2 T_k^2 - 1, by the slots covered
  const auto node = [&](int step) { return step < 0 ? 0 : result[step]; };
  const auto add = [&](Kind kind, int a, int b = -1, int part = -1) { nodes.push_back({kind, a, b, part}); return int(nodes.size()) - 1; };
  size_t at = 0;
  for (const Step &s : steps) {
    int r = 0;
    if (s.kind == Step::LINEAR) {
      r = add(LAYER, node(s.a), -1, s.b);
      if (s.c) { r = add(ADD_PLAIN, r); f.constants++; }
    } else if (s.kind == Step::SCALING) {
      r = add(RESCALE, add(SCALED, node(s.a)));
      f.constants++;
      if (s.c) { r = add(ADD_PLAIN, r); f.constants++; }
    } else if (s.kind == Step::POLYNOMIAL) {
      Polynomial p{nodes, splits[at]};
      p.powers[1] = source[at] = node(s.a);
      r = p.eval(polynomials[at]);
      if (stored.insert({polynomials[at], splits[at], s.c}).second) f.constants += p.constants;
      f.constants += ones.insert(s.c).second;
      at++;
    } else if (s.kind == Step::SQUARING) r = add(SQUARE, node(s.a), node(s.a));
    else if (s.kind == Step::PRODUCT) {
      int power = add(MULTIPLY, node(s.a), node(s.b)), sum = -1;
      for (int k = s.c; k > 0; k >>= 1) {  // by doubling and adding (orion_relu)
        if (k & 1) sum = sum < 0 ? power : add(ADD, sum, power);
        if (k > 1) power = add(ADD, power, power);
      }
      r = sum;
    } else r = add(ADD, node(s.a), node(s.b));
    result.push_back(r);
  }

  // The order of the generated code: depth first from the output (Expr::topological_sort).
  vector<int> order;
  vector<char> seen(nodes.size(), 0);
  vector<pair<int, bool>> todo = {{result.back(), false}};
  while (!todo.empty()) {
    const auto [i, processed] = todo.back();
    todo.pop_back();
    if (processed) { order.push_back(i); continue; }
    if (seen[i]) continue;
    seen[i] = 1;
    todo.push_back({i, true});
    if (nodes[i].b >= 0) todo.push_back({nodes[i].b, false});
    if (nodes[i].a >= 0) todo.push_back({nodes[i].a, false});
  }

  // The lazy placement: when a node has no level left, the operand with the lowest level is bootstrapped.
  vector<int> level(nodes.size(), top), place(nodes.size(), 0);
  vector<char> refreshed(nodes.size(), 0);
  for (size_t i = 0; i < order.size(); i++) place[order[i]] = i;
  const auto from = [&](int i) { const Node &n = nodes[i]; return n.a < 0 ? top : min(level[n.a], n.b < 0 ? top : level[n.b]); };
  int remaining = 0;
  for (int i : order) remaining += consumes(nodes[i].kind);
  for (size_t index = 0; index < order.size(); index++) {
    const int i = order[index];
    const Node &n = nodes[i];
    if (n.kind == INPUT) continue;
    const int d = consumes(n.kind);
    remaining -= d;
    const int least = n.kind == RESCALE || n.kind == LAYER ? 0 : 1;
    int out = from(i) - d;
    while (costs.bootstrap > 0 && d && (out < 0 || (out < least && remaining > 0))) {
      int target = n.b >= 0 && level[n.b] < level[n.a] ? n.b : n.a;
      if (level[target] >= top) break;
      while (nodes[target].kind == SCALED) target = nodes[target].a;
      if (refreshed[target]) break;
      refreshed[target] = 1;
      f.bootstraps++;
      level[target] = top;
      for (size_t j = place[target] + 1; j < index; j++)
        if (const int t = order[j]; !refreshed[t] && nodes[t].kind != INPUT) level[t] = max(0, from(t) - consumes(nodes[t].kind));
      out = from(i) - d;
    }
    level[i] = max(0, out);
  }

  // The time, and the ciphertexts in use: made before an operation and read by it or later, and its result if no operand ends there.
  f.level.assign(layers, 0); f.others.assign(layers, 0); f.position.assign(layers, 0);
  vector<int> last(nodes.size(), -1);
  for (size_t i = 0; i < order.size(); i++) for (int o : {nodes[order[i]].a, nodes[order[i]].b}) if (o >= 0) last[o] = i;
  last[result.back()] = order.size();
  int live = 0;
  for (size_t i = 0; i < order.size(); i++) {
    const Node &n = nodes[order[i]];
    if (n.kind == INPUT) continue;
    const int l = from(order[i]);
    const bool ends_a = n.a > 0 && last[n.a] == int(i), ends_b = n.b > 0 && n.b != n.a && last[n.b] == int(i);
    if (n.kind == LAYER) {
      f.level[n.part] = l;
      f.position[n.part] = i;
      f.others[n.part] = live - ends_a;  // the layer counts its own input, which stays if another one reads it later
    } else {
      f.live = max(f.live, live + !(ends_a || ends_b));
      if (n.kind == SCALED) f.time += costs.product[l];
      if (n.kind == RESCALE || n.kind == MULTIPLY || n.kind == SQUARE) f.time += costs.rescale[l];
      if (n.kind == MULTIPLY) f.time += costs.multiply[l];
      if (n.kind == SQUARE) f.time += costs.square[l];
      if (n.kind == ADD || n.kind == ADD_PLAIN) f.time += costs.add[l];
      f.multiplications += n.kind == MULTIPLY || n.kind == SQUARE;
    }
    live += 1 - ends_a - ends_b;
  }
  f.time += f.bootstraps * costs.bootstrap;
  for (int s : source) f.input_level.push_back(level[s]);
  return f;
}
