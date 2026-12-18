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
 * OptimalPlacement - the fewest bootstraps for the program's fixed operation order.
 *
 * The forward dynamic program of "Optimal Bootstrap Placement for CKKS Neural-Network Inference"
 * (IACR ePrint 2026/3190, Section 4), run on the program's cipher terms rather than on a network's
 * layers; RL/fhe_rl/bootstrap_dp.py is its prototype. The cipher terms are taken in topological
 * order; the state after a step is the level of every live ciphertext (computed, with a reader still
 * to come, or an output). Right after a term is computed the plan may bootstrap it, at cost 1, which
 * puts it back at l_eff: the IR replaces every use of a bootstrapped term, so bootstrapping it later,
 * before one of its readers, gives the same levels. Every state reached keeps its cheapest plan
 * (Theorem 1 of the paper).
 *
 * The levels follow LevelDAG's rules, those of the lazy placement:
 *  - a term runs at the lowest level of its cipher operands and consumes its local depth;
 *  - no term goes below level 0;
 *  - a product (a level-consuming term other than a rescale or mod_switch; none under
 *    plain_mul_consumes_level, where each product is rescaled where it is computed) does not end at
 *    level 0 while level-consuming terms remain;
 *  - a ciphertext above scale Delta is not bootstrapped.
 *
 * Two prunings keep the optimum. Pareto dominance: a state is dropped when another one costs no
 * more and leaves every live ciphertext at a level at least as high, since the rules only ever ask a
 * level to be high enough. Branch and bound: a state costing more than the lazy placement, when the
 * lazy placement satisfies the rules, can only lead to a worse plan.
 */
class OptimalPlacement
{
public:
  OptimalPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params);

  struct Result
  {
    std::vector<std::size_t> bootstrap_locations;  // terms whose result is bootstrapped
    std::unordered_map<std::size_t, int> term_levels;  // level of every cipher term, simulated
    int lazy_bootstraps = -1;  // the bound, or -1 when the lazy placement breaks the rules
    std::size_t max_live = 0;  // most ciphertexts live at once: the state's dimension
    std::size_t max_states = 0;  // most states kept after a step
  };

  Result solve();

private:
  int l_eff_;
  std::shared_ptr<ir::Func> func_;
  CKKSParams params_;
};

} // namespace fheco::ckks
