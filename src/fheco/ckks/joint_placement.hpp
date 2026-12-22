#pragma once

#include "fheco/ckks/ckks_params.hpp"
#include "fheco/ir/func.hpp"
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fheco::ckks
{

/**
 * JointPlacement - where to bootstrap and where to rescale, together, for the program's operation
 * order, at the least modelled latency. The port of RL/fhe_rl/joint_dp.py (RL/BOOTSTRAPPING.md 2.4),
 * which documents the method; the two give the same plans.
 *
 * The program is read without its rescales (the trace). It is processed backwards: the state holds,
 * for every term already read, the lowest level its readers need it at, as a ciphertext of scale
 * Delta (degree 1) and of scale Delta^2 (degree 2). Per term the plan chooses the degree it is
 * computed at (one rescale then serves all its degree-1 readers, at the level they need) and whether
 * it is bootstrapped. A state is dropped when another costs no more and needs no more; the states
 * beyond the beam are dropped too, and the least bound among them is kept: the plan is proved optimal
 * when it costs no more than that. The bound of a state is its cost plus a cost-to-go that never
 * overestimates (each reader pays a share of what it reads).
 *
 * Costs: the latencies of a table measured by benchmarks/memory_costs/oplatency (op, level, ms), or,
 * without one, the modular multiplications of textbook RNS-CKKS (joint_dp.Work), with a bootstrap
 * dearer than all the other work (the objective is then lexicographic).
 *
 * The compiler does not yet generate a program that follows the plan: the plan is computed on the
 * program it generates (its bootstraps seen through, as bootstrap_dp.load reads the export), written
 * into the program export (ProgramExport, "joint_plan"), and RL/fhe_rl/joint_program.py applies it to
 * the generated Lattigo program. Term ids are those of the export.
 */
class JointPlacement
{
public:
  JointPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params);

  struct Result
  {
    double cost = 0;  // of the plan, in the cost model's unit
    double lower = 0;  // no plan costs less
    double lazy_cost = -1;  // the program's own placement as compiled (lazy's if it has no bootstrap), -1 if it breaks the levels
    bool proved = false;
    std::vector<std::size_t> bootstraps;  // terms whose result is bootstrapped
    std::map<std::size_t, int> rescales;  // term -> level it is rescaled at
    std::map<std::size_t, int> level;  // term -> level it runs at
    std::map<std::size_t, int> degree;  // term -> 1 (scale Delta) or 2 (Delta^2)
    std::size_t max_states = 0;
    int beam = 0;  // the beam that gave the plan
    std::string cost_model;  // "work" or the latency table's path
    double seconds = 0;
  };

  // The least-cost plan found (beam 16, widened by 4 up to 256 until proved); throws if none.
  Result solve(int beam = 16, int widest = 256);

  static std::string to_json(const Result &result);

  // The plan of the program as it stands (its bootstraps seen through, and its rescales), as JSON, or
  // {"error": ...}: what ProgramExport writes as "joint_plan".
  static std::string plan_json(const std::shared_ptr<ir::Func> &func, const CKKSParams &params);

private:
  int l_eff_;
  std::shared_ptr<ir::Func> func_;
  CKKSParams params_;
};

} // namespace fheco::ckks
