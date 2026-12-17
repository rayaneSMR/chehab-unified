#pragma once

#include "fheco/ckks/ckks_params.hpp"
#include "fheco/ir/func.hpp"
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <vector>

namespace fheco::ckks
{

/**
 * OrionPlacement - Orion's bootstrap placement (ASPLOS 2025, arXiv 2311.03470, Section 5;
 * reference code: orion/core/level_dag.py, auto_bootstrap.py and network_dag.py of
 * github.com/baahl-nyu/orion).
 *
 * The program is read as the graph of its layers, the ones the DSL tagged (ir::Func::begin_layer);
 * every layer holds one ciphertext. Each layer X runs at one input level l in [d_X, l_eff], d_X the
 * levels it consumes, and leaves its result at l - d_X. The level digraph has a row of nodes per
 * layer, one per level; an edge from a producer at l to a consumer at l' costs
 *   0       if l' <= l - d (the consumer drops levels for free),
 *   t_boot  if l' >  l - d, the producer can be bootstrapped and l - d >= 1,
 *   inf     otherwise.
 * A residual addition (an add layer) is never bootstrapped, and its result must keep a level when
 * it is consumed. Node weights are Orion's latencies: 0.001 * diagonals * l for a linear layer, 0
 * otherwise, and t_boot = 3.41 * exp(0.18 * l_eff) + 4.81, Orion's published fit.
 *
 * Orion inserts a fork node after a layer read by several layers, so that one bootstrap of its
 * result serves all of them, and collapses each fork-join region into one edge whose cost, for
 * every pair of fork and join levels, is the sum of the shortest paths of its branches, innermost
 * region first. Here every layer is split into an input node (its level l) and an output node (the
 * level its readers get), which is that fork for every layer, and the graph is collapsed by series
 * and parallel reductions on level-by-level cost matrices: a parallel reduction is Orion's sum of
 * branches, a series reduction its shortest path through a node. On a series-parallel layer graph
 * (chains and nested residual blocks) this computes Orion's shortest path exactly; on any other
 * graph Orion's method is undefined and solve() throws.
 */
class OrionPlacement
{
public:
  OrionPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params);

  struct Result
  {
    std::vector<std::size_t> bootstrap_locations;  // terms whose result is bootstrapped
    std::unordered_map<std::size_t, int> term_levels;  // level of every cipher term, simulated
    double cost = 0;  // Orion's modelled latency of the placement
    int layers = 0;
  };

  Result solve();

private:
  int l_eff_;
  std::shared_ptr<ir::Func> func_;
  CKKSParams params_;
};

} // namespace fheco::ckks
