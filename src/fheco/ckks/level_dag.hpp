#pragma once

#include "fheco/ir/func.hpp"
#include "fheco/ir/term.hpp"
#include "fheco/ckks/ckks_params.hpp"
#include <memory>
#include <unordered_map>
#include <vector>
#include <ostream>

namespace fheco::ckks
{

/**
 * LevelDAG - the lazy bootstrap placement.
 *
 * It simulates the program in topological order and bootstraps a ciphertext only when the next
 * level-consuming operation would run out of levels; after a bootstrap the ciphertext is back at
 * l_eff. Orion's placement (shortest path on the layer level digraph) is in orion_placement.hpp.
 */
class LevelDAG
{
public:
  LevelDAG(int l_eff, const std::shared_ptr<ir::Func>& func, const CKKSParams& params);

  /**
   * Bootstrap locations (terms whose result is bootstrapped), by the lazy simulation
   */
  std::vector<size_t> get_bootstrap_locations();

  /**
   * Level of every cipher term after the bootstraps of get_bootstrap_locations
   */
  const std::unordered_map<size_t, int>& get_levels() const { return levels_; }

  int get_total_bootstraps() const { return total_bootstraps_; }

  /**
   * Levels one term consumes (its local depth), as the code generators spend them
   */
  int estimate_term_depth(const ir::Term* term) const;

  /**
   * Scale of every cipher term as a power of Delta. A ciphertext above Delta (a Lattigo plaintext
   * product before its rescale) cannot be bootstrapped.
   */
  std::unordered_map<size_t, int> term_scales() const;

private:
  int l_eff_;  // Levels after a bootstrap
  std::shared_ptr<ir::Func> func_;
  CKKSParams params_;

  std::unordered_map<size_t, int> levels_;
  std::vector<size_t> bootstrap_locations_;
  int total_bootstraps_ = 0;
};

/**
 * BootstrapSolver - runs the placement CKKSParams::bootstrap_placement names
 */
class BootstrapSolver
{
public:
  BootstrapSolver(const std::shared_ptr<ir::Func>& func, const CKKSParams& params);

  struct SolveResult {
    int input_level;
    int num_bootstraps;
    std::vector<size_t> bootstrap_locations;
    std::unordered_map<size_t, int> level_assignments;
  };

  SolveResult solve();

  void print_solution(std::ostream& os) const;

private:
  std::shared_ptr<ir::Func> func_;
  CKKSParams params_;
  SolveResult result_;
};

} // namespace fheco::ckks
