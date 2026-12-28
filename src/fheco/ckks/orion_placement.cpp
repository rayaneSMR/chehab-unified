#include "fheco/ckks/orion_placement.hpp"
#include "fheco/ckks/level_dag.hpp"
#include "fheco/ir/op_code.hpp"
#include "fheco/ir/term.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace fheco::ckks
{
namespace
{
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr int INPUT = -1;  // the network's input ciphertexts
constexpr int DEAD = -2;  // a term no output depends on

// One edge of the level digraph being collapsed: cost[i * n + j] for its tail at level i and its head
// at level j. A series edge remembers the level of the node it went through, a parallel edge its two
// branches, so that the placement can be read back.
struct Edge
{
  int tail;
  int head;
  std::vector<double> cost;
  enum class Kind { primitive, series, parallel } kind = Kind::primitive;
  int first = -1;
  int second = -1;
  std::vector<int> through;  // series: the level of the middle node, per (i, j)
  int layer = -1;  // primitive edge from a layer's input node to its output node
  bool alive = true;
};
} // namespace

OrionPlacement::OrionPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params)
  : l_eff_(l_eff), func_(func), params_(params)
{}

OrionPlacement::Result OrionPlacement::solve()
{
  const LevelDAG levels_model(l_eff_, func_, params_);
  const auto scales = levels_model.term_scales();
  const auto &flow = func_->data_flow();

  std::vector<const ir::Term *> cipher_terms;
  for (auto *term : func_->get_top_sorted_terms())
    if (term->type() == ir::Term::Type::cipher)
      cipher_terms.push_back(term);

  // ---- Layer of every cipher term ----------------------------------------------------------
  // Tagged terms keep the layer the DSL gave them. A term the compiler inserted afterwards is placed
  // by what it does: a rescale or relinearization completes the product it follows, so it belongs to
  // its operand's layer; any other term (a rotation the key reduction split) runs for its readers,
  // so it belongs to theirs, which must then be one layer.
  std::unordered_map<std::size_t, int> layer;
  // A reader outside the topological order is one no output depends on: the order only reaches the
  // outputs' ancestors, while a term's parents still list such dead readers.
  auto reader_layer = [&layer](const ir::Term *parent) {
    auto it = layer.find(parent->id());
    return it == layer.end() ? DEAD : it->second;
  };
  for (auto *term : cipher_terms)
  {
    if (term->is_leaf())
      layer[term->id()] = INPUT;
    else if (int tag = func_->layer_of(term->id()); tag >= 0)
      layer[term->id()] = tag;
    else
    {
      const auto type = term->op_code().type();
      auto operand_layer = layer.find(term->operands()[0]->id());
      if ((type == ir::OpCode::Type::rescale || type == ir::OpCode::Type::relin) &&
          operand_layer != layer.end())
        layer[term->id()] = operand_layer->second;
    }
  }
  for (auto it = cipher_terms.rbegin(); it != cipher_terms.rend(); ++it)
  {
    const ir::Term *term = *it;
    if (layer.count(term->id()))
      continue;
    std::set<int> readers;
    for (auto *parent : term->parents())
      if (parent->type() == ir::Term::Type::cipher)
        readers.insert(reader_layer(parent));
    readers.erase(DEAD);
    if (readers.empty() && !flow.is_output(term))
      layer[term->id()] = DEAD;
    else if (readers.size() == 1 && !flow.is_output(term))
      layer[term->id()] = *readers.begin();
    else
      throw std::runtime_error(
        "Orion placement: term $" + std::to_string(term->id()) +
        " has no layer and is read by several layers; build the network with the DSL layer functions");
  }

  // ---- Layers: output, depth, producers --------------------------------------------------------
  const int layer_count = static_cast<int>(func_->layer_count());
  std::vector<int> depth(layer_count, 0);
  std::vector<int> diagonals(layer_count, 0);
  std::vector<std::vector<const ir::Term *>> outputs(layer_count);
  std::vector<std::set<int>> producers(layer_count);
  std::vector<bool> used(layer_count, false);
  std::vector<bool> is_network_output(layer_count, false);
  bool input_read = false;

  // A layer's outputs are its ciphertexts that no term of the layer reads: as many as its tensor takes.
  for (auto *term : cipher_terms)
  {
    const int x = layer.at(term->id());
    if (x < 0)
      continue;
    used[x] = true;
    bool read_inside = false, read_outside = flow.is_output(term);
    for (auto *parent : term->parents())
    {
      if (parent->type() != ir::Term::Type::cipher)
        continue;
      const int reader = reader_layer(parent);
      read_inside = read_inside || reader == x;
      read_outside = read_outside || (reader != x && reader != DEAD);
    }
    if (flow.is_output(term))
      is_network_output[x] = true;
    if (!read_outside || (read_inside && !flow.is_output(term)))
      continue;
    outputs[x].push_back(term);
    if (static_cast<int>(outputs[x].size()) > func_->layer_outputs(x))
      throw std::runtime_error(
        "Orion placement: layer " + std::to_string(x) + " has more outputs than its tensor has ciphertexts (" +
        std::to_string(func_->layer_outputs(x)) + "): $" + std::to_string(outputs[x].front()->id()) + " " +
        outputs[x].front()->op_code().str_repr() + ", $" + std::to_string(term->id()) + " " +
        term->op_code().str_repr());
  }

  // The IR merges equal terms, so layers that compute the same thing on the same input (a block's
  // convolution and its shortcut rotate it alike, and multiply it alike where their diagonals are
  // equal) share a term, tagged to the first of them. Orion's layers share nothing but outputs: a term
  // inside one layer that another layer reads is counted in both, as before the merge. So each layer
  // is the set of terms its outputs are computed from, up to the outputs of other layers.
  for (int x = 0; x < layer_count; ++x)
  {
    if (!used[x] || outputs[x].empty())
      continue;
    std::unordered_map<std::size_t, int> depth_in;  // levels consumed from the layer's input to the term
    std::function<int(const ir::Term *)> visit = [&](const ir::Term *term) -> int {
      auto seen = depth_in.find(term->id());
      if (seen != depth_in.end())
        return seen->second;
      int d = 0;
      for (auto *operand : term->operands())
      {
        if (operand->type() != ir::Term::Type::cipher)
        {
          if (term->op_code().type() == ir::OpCode::Type::mul)
            ++diagonals[x];
          continue;
        }
        const int p = layer.at(operand->id());
        if (p == INPUT)
        {
          producers[x].insert(INPUT);
          input_read = true;
        }
        else if (p != x && std::find(outputs[p].begin(), outputs[p].end(), operand) != outputs[p].end())
          producers[x].insert(p);
        else
          d = std::max(d, visit(operand));
      }
      return depth_in[term->id()] = d + levels_model.estimate_term_depth(term);
    };
    for (auto *term : outputs[x])
      depth[x] = std::max(depth[x], visit(term));
  }

  // ---- Orion's cost model -------------------------------------------------------------------
  const int n = l_eff_ + 1;
  const double t_boot = 3.41 * std::exp(0.18 * l_eff_) + 4.81;
  auto node_weight = [&](int x, int level) -> double {
    if (level < depth[x])
      return INF;
    return func_->layer_kind(x) == ir::Func::LayerKind::linear ? 0.001 * diagonals[x] * level : 0.0;
  };
  auto bootstrappable = [&](int x) {
    if (func_->layer_kind(x) == ir::Func::LayerKind::add)
      return false;
    return std::all_of(outputs[x].begin(), outputs[x].end(), [&](const ir::Term *term) {
      auto it = scales.find(term->id());
      return it == scales.end() || it->second <= 1;
    });
  };
  std::vector<bool> has_readers(layer_count, false);
  for (int x = 0; x < layer_count; ++x)
    for (int p : producers[x])
      if (p >= 0)
        has_readers[p] = true;

  // ---- Level digraph --------------------------------------------------------------------------
  // Nodes: 0 the network's input, 1 its output, 2 + 2x layer x's input, 3 + 2x its output.
  const int source = 0, sink = 1;
  auto in_node = [](int x) { return 2 + 2 * x; };
  auto out_node = [](int x) { return 3 + 2 * x; };
  auto layer_of_in_node = [](int node) { return node >= 2 && node % 2 == 0 ? (node - 2) / 2 : -1; };

  std::vector<Edge> edges;
  std::map<int, std::set<int>> in_edges, out_edges;
  auto add_edge = [&](Edge edge) {
    const int id = static_cast<int>(edges.size());
    in_edges[edge.head].insert(id);
    out_edges[edge.tail].insert(id);
    edges.push_back(std::move(edge));
    return id;
  };
  auto free_drop = [&](int tail, int head) {
    Edge edge{tail, head, std::vector<double>(n * n, INF)};
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j)
        edge.cost[i * n + j] = 0;
    return edge;
  };

  int layers = 0;
  for (int x = 0; x < layer_count; ++x)
  {
    if (!used[x] || outputs[x].empty())
      continue;
    ++layers;
    if (depth[x] > l_eff_)
      throw std::runtime_error("Orion placement: layer " + std::to_string(x) + " consumes " +
                               std::to_string(depth[x]) + " levels, more than l_eff");
    // Input node at level i, output node at level j.
    Edge inner{in_node(x), out_node(x), std::vector<double>(n * n, INF)};
    inner.layer = x;
    const bool add = func_->layer_kind(x) == ir::Func::LayerKind::add;
    for (int i = depth[x]; i < n; ++i)
    {
      const int left = i - depth[x];
      if (add && has_readers[x] && left <= 0)
        continue;  // a call_function result must keep a level for its reader
      for (int j = 0; j < n; ++j)
      {
        if (j <= left)
          inner.cost[i * n + j] = 0;
        else if (bootstrappable(x) && left >= 1)
          inner.cost[i * n + j] = t_boot * outputs[x].size();  // one bootstrap per ciphertext
      }
    }
    add_edge(std::move(inner));
    for (int p : producers[x])
      add_edge(free_drop(p == INPUT ? source : out_node(p), in_node(x)));
    if (is_network_output[x])
    {
      Edge last{out_node(x), sink, std::vector<double>(n * n, 0)};
      add_edge(std::move(last));
    }
  }
  if (!input_read)
    throw std::runtime_error("Orion placement: no layer reads the network's input");

  auto weight = [&](int node, int level) {
    const int x = layer_of_in_node(node);
    return x >= 0 ? node_weight(x, level) : 0.0;
  };

  // ---- Series and parallel reductions ----------------------------------------------------------
  auto alive = [&](const std::set<int> &ids) {
    std::vector<int> result;
    for (int id : ids)
      if (edges[id].alive)
        result.push_back(id);
    return result;
  };
  auto remove = [&](int id) {
    edges[id].alive = false;
    in_edges[edges[id].head].erase(id);
    out_edges[edges[id].tail].erase(id);
  };
  bool changed = true;
  while (changed)
  {
    changed = false;
    // Parallel: two edges between the same nodes are both taken, so their costs add up.
    for (auto &[tail, ids] : out_edges)
    {
      std::map<int, int> by_head;
      for (int id : alive(ids))
      {
        auto [it, fresh] = by_head.emplace(edges[id].head, id);
        if (fresh)
          continue;
        const int other = it->second;
        Edge merged{tail, edges[id].head, std::vector<double>(n * n)};
        merged.kind = Edge::Kind::parallel;
        merged.first = other;
        merged.second = id;
        for (int k = 0; k < n * n; ++k)
          merged.cost[k] = edges[other].cost[k] + edges[id].cost[k];
        remove(other);
        remove(id);
        it->second = add_edge(std::move(merged));
        changed = true;
      }
      if (changed)
        break;
    }
    if (changed)
      continue;
    // Series: a node with one edge in and one edge out is crossed at its best level.
    for (auto &[node, ids] : in_edges)
    {
      if (node == source || node == sink)
        continue;
      auto ins = alive(ids);
      auto outs = alive(out_edges[node]);
      if (ins.size() != 1 || outs.size() != 1)
        continue;
      const int a = ins[0], b = outs[0];
      Edge merged{edges[a].tail, edges[b].head, std::vector<double>(n * n, INF)};
      merged.kind = Edge::Kind::series;
      merged.first = a;
      merged.second = b;
      merged.through.assign(n * n, -1);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k)
          {
            const double c = edges[a].cost[i * n + k] + weight(node, k) + edges[b].cost[k * n + j];
            if (c < merged.cost[i * n + j])
            {
              merged.cost[i * n + j] = c;
              merged.through[i * n + j] = k;
            }
          }
      remove(a);
      remove(b);
      add_edge(std::move(merged));
      changed = true;
      break;
    }
  }

  std::vector<int> remaining;
  for (int id = 0; id < static_cast<int>(edges.size()); ++id)
    if (edges[id].alive)
      remaining.push_back(id);
  if (remaining.size() != 1 || edges[remaining[0]].tail != source || edges[remaining[0]].head != sink)
    throw std::runtime_error("Orion placement: the layer graph is not series-parallel (" +
                             std::to_string(remaining.size()) +
                             " edges left), which Orion's region collapsing does not cover");

  // ---- Read the placement back ------------------------------------------------------------------
  // The input is encrypted at l_eff; the output may be at any level.
  const Edge &whole = edges[remaining[0]];
  int best = -1;
  for (int j = 0; j < n; ++j)
    if (best < 0 || whole.cost[l_eff_ * n + j] < whole.cost[l_eff_ * n + best])
      best = j;
  Result result;
  result.cost = whole.cost[l_eff_ * n + best];
  result.layers = layers;
  if (!(result.cost < INF))
    throw std::runtime_error(
      "Orion placement failed: no level assignment is feasible (a layer needs more levels than a "
      "bootstrap gives)");

  std::vector<bool> bootstrapped(layer_count, false);
  std::function<void(int, int, int)> assign = [&](int id, int i, int j) {
    const Edge &edge = edges[id];
    switch (edge.kind)
    {
    case Edge::Kind::primitive:
      if (edge.layer >= 0 && j > i - depth[edge.layer])
        bootstrapped[edge.layer] = true;
      break;
    case Edge::Kind::series:
    {
      const int k = edge.through[i * n + j];
      assign(edge.first, i, k);
      assign(edge.second, k, j);
      break;
    }
    case Edge::Kind::parallel:
      assign(edge.first, i, j);
      assign(edge.second, i, j);
      break;
    }
  };
  assign(remaining[0], l_eff_, best);
  for (int x = 0; x < layer_count; ++x)
    if (bootstrapped[x])
      for (auto *term : outputs[x])
        result.bootstrap_locations.push_back(term->id());

  // ---- Levels of the program with these bootstraps ----------------------------------------------
  // The same simulation as the lazy placement: an operation runs at its lowest operand's level and
  // consumes its depth; a bootstrapped result is back at l_eff. A level below 0 would mean the
  // placement does not fit the program, which the layer model rules out.
  std::unordered_set<std::size_t> refreshed(result.bootstrap_locations.begin(), result.bootstrap_locations.end());
  for (auto *term : cipher_terms)
  {
    int level = l_eff_;
    for (auto *operand : term->operands())
      if (operand->type() == ir::Term::Type::cipher)
        level = std::min(level, result.term_levels.at(operand->id()));
    level -= levels_model.estimate_term_depth(term);
    if (level < 0 && layer.at(term->id()) != DEAD)
      throw std::runtime_error("Orion placement: term $" + std::to_string(term->id()) +
                               " would run below level 0");
    result.term_levels[term->id()] = refreshed.count(term->id()) ? l_eff_ : std::max(0, level);
  }

  // One line for scripts/compare_bootstrap_placement.sbatch.
  std::clog << "Orion placement: " << layers << " layers, " << result.bootstrap_locations.size()
            << " bootstraps, modelled latency " << result.cost << "\n";
  return result;
}

} // namespace fheco::ckks
