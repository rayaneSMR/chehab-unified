#include "fheco/ckks/optimal_placement.hpp"
#include "fheco/ckks/level_dag.hpp"
#include "fheco/ir/op_code.hpp"
#include "fheco/ir/term.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace fheco::ckks
{
namespace
{
struct State
{
  int cost;
  std::vector<int> levels;  // one per live ciphertext, in the order of `live`
  int parent;  // index in the previous step's states
  bool bootstrapped;  // whether this step's term was bootstrapped
};

struct Back
{
  int parent;
  bool bootstrapped;
};

// Every state no other one dominates: no greater cost and no lower level anywhere. Among equal level
// vectors the cheapest is kept first.
std::vector<State> pareto(std::vector<State> candidates)
{
  std::map<std::vector<int>, std::size_t> cheapest;
  for (std::size_t k = 0; k < candidates.size(); ++k)
  {
    auto [it, inserted] = cheapest.emplace(candidates[k].levels, k);
    if (!inserted && candidates[k].cost < candidates[it->second].cost)
      it->second = k;
  }
  std::vector<State> unique;
  unique.reserve(cheapest.size());
  for (auto &[levels, k] : cheapest)
    unique.push_back(std::move(candidates[k]));
  std::sort(unique.begin(), unique.end(), [](const State &a, const State &b) {
    if (a.cost != b.cost)
      return a.cost < b.cost;
    return a.levels > b.levels;
  });
  std::vector<State> kept;
  for (auto &candidate : unique)
  {
    bool dominated = false;
    for (const auto &k : kept)
    {
      bool higher = true;
      for (std::size_t c = 0; c < k.levels.size() && higher; ++c)
        higher = k.levels[c] >= candidate.levels[c];
      if (higher)
      {
        dominated = true;  // k.cost <= candidate.cost by the order
        break;
      }
    }
    if (!dominated)
      kept.push_back(std::move(candidate));
  }
  return kept;
}
} // namespace

OptimalPlacement::OptimalPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params)
  : l_eff_(l_eff), func_(func), params_(params)
{}

OptimalPlacement::Result OptimalPlacement::solve()
{
  LevelDAG model(l_eff_, func_, params_);
  const auto scales = model.term_scales();
  const auto &flow = func_->data_flow();

  // ---- The program as steps -----------------------------------------------------------------
  std::vector<const ir::Term *> order;
  for (auto *term : func_->get_top_sorted_terms())
    if (term->type() == ir::Term::Type::cipher)
      order.push_back(term);
  const int n = static_cast<int>(order.size());
  std::unordered_map<std::size_t, int> step_of;
  for (int s = 0; s < n; ++s)
    step_of[order[s]->id()] = s;

  std::vector<std::vector<int>> operands(n);
  std::vector<int> depth(n), floor(n), last_read(n, -1);
  std::vector<bool> fresh(n), eligible(n), output(n);
  int remaining = 0;
  for (int s = 0; s < n; ++s)
  {
    const ir::Term *term = order[s];
    // A leaf, or a bootstrap already in the program, is at l_eff.
    fresh[s] = term->is_leaf() || term->op_code().type() == ir::OpCode::Type::bootstrap;
    for (auto *operand : term->operands())
      if (operand->type() == ir::Term::Type::cipher)
      {
        const int o = step_of.at(operand->id());  // an operand precedes its reader in the order
        operands[s].push_back(o);
        last_read[o] = s;
      }
    depth[s] = fresh[s] ? 0 : model.estimate_term_depth(term);
    if (depth[s] > 0)
      ++remaining;
    output[s] = flow.is_output(term);
  }
  for (int s = 0; s < n; ++s)
  {
    if (depth[s] > 0)
      --remaining;
    const auto type = fresh[s] ? ir::OpCode::Type::nop : order[s]->op_code().type();
    const bool product = depth[s] > 0 && type != ir::OpCode::Type::rescale &&
                         type != ir::OpCode::Type::mod_switch && !params_.plain_mul_consumes_level;
    floor[s] = product && remaining > 0 ? 1 : 0;
    auto scale = scales.find(order[s]->id());
    eligible[s] = !fresh[s] && (scale == scales.end() || scale->second <= 1) && last_read[s] >= 0;
  }

  // Levels of the program under a set of bootstrapped steps; false when a rule is broken.
  auto simulate = [&](const std::vector<bool> &chosen, std::vector<int> &levels) {
    levels.assign(n, l_eff_);
    for (int s = 0; s < n; ++s)
    {
      if (fresh[s])
        continue;
      int level = l_eff_;
      for (int o : operands[s])
        level = std::min(level, levels[o]);
      level -= depth[s];
      if (level < floor[s])
        return false;
      if (chosen[s] && !eligible[s])
        return false;
      levels[s] = chosen[s] ? l_eff_ : level;
    }
    return true;
  };

  Result result;
  std::vector<int> levels;

  // ---- Bound: the lazy placement, when it satisfies the rules --------------------------------------
  int bound = std::numeric_limits<int>::max();
  {
    std::vector<bool> chosen(n, false);
    bool known = true;
    for (std::size_t id : model.get_bootstrap_locations())
    {
      auto it = step_of.find(id);
      if (it == step_of.end())
        known = false;
      else
        chosen[it->second] = true;
    }
    if (known && simulate(chosen, levels))
    {
      result.lazy_bootstraps = static_cast<int>(std::count(chosen.begin(), chosen.end(), true));
      bound = result.lazy_bootstraps;
    }
  }

  // ---- Forward dynamic program -------------------------------------------------------------------
  std::vector<int> live;  // steps of the live ciphertexts: the state's coordinates
  std::vector<int> position(n, -1);
  std::vector<State> frontier{State{0, {}, -1, false}};
  std::vector<std::vector<Back>> history;
  history.reserve(n);
  for (int s = 0; s < n; ++s)
  {
    for (std::size_t k = 0; k < live.size(); ++k)
      position[live[k]] = static_cast<int>(k);
    std::vector<int> keep, next_live;
    for (int t : live)
      if (last_read[t] > s)
      {
        keep.push_back(position[t]);
        next_live.push_back(t);
      }
    const bool stays = last_read[s] > s || output[s];
    if (stays)
      next_live.push_back(s);

    std::vector<State> candidates;
    for (int parent = 0; parent < static_cast<int>(frontier.size()); ++parent)
    {
      const State &state = frontier[parent];
      int level = l_eff_;
      if (!fresh[s])
      {
        for (int o : operands[s])
          level = std::min(level, state.levels[position[o]]);
        level -= depth[s];
        if (level < floor[s])
          continue;
      }
      std::vector<int> base;
      base.reserve(keep.size() + 1);
      for (int k : keep)
        base.push_back(state.levels[k]);
      auto add = [&](int cost, int at, bool bootstrapped) {
        if (cost > bound)
          return;
        std::vector<int> next = base;
        if (stays)
          next.push_back(at);
        candidates.push_back(State{cost, std::move(next), parent, bootstrapped});
      };
      add(state.cost, level, false);
      if (eligible[s] && level < l_eff_)
        add(state.cost + 1, l_eff_, true);
    }
    for (int t : live)
      position[t] = -1;
    if (candidates.empty())
      throw std::runtime_error("Optimal placement: no placement lets term $" + std::to_string(order[s]->id()) +
                               " run within " + std::to_string(l_eff_) + " levels");
    frontier = pareto(std::move(candidates));
    std::vector<Back> backs;
    backs.reserve(frontier.size());
    for (const auto &state : frontier)
      backs.push_back(Back{state.parent, state.bootstrapped});
    history.push_back(std::move(backs));
    live = std::move(next_live);
    result.max_live = std::max(result.max_live, live.size());
    result.max_states = std::max(result.max_states, frontier.size());
  }

  // ---- The cheapest plan, read back ----------------------------------------------------------------
  int best = 0;
  for (int k = 1; k < static_cast<int>(frontier.size()); ++k)
    if (frontier[k].cost < frontier[best].cost)
      best = k;
  std::vector<bool> chosen(n, false);
  for (int s = n - 1; s >= 0; --s)
  {
    const Back &back = history[s][best];
    chosen[s] = back.bootstrapped;
    best = back.parent;
  }
  for (int s = 0; s < n; ++s)
    if (chosen[s])
      result.bootstrap_locations.push_back(order[s]->id());
  if (!simulate(chosen, levels))
    throw std::logic_error("Optimal placement: the plan read back breaks the level rules");
  for (int s = 0; s < n; ++s)
    result.term_levels[order[s]->id()] = levels[s];

  // One line for scripts/compare_bootstrap_placement.sbatch.
  std::clog << "Optimal placement: " << result.bootstrap_locations.size() << " bootstraps, lazy "
            << result.lazy_bootstraps << ", max live " << result.max_live << ", max states " << result.max_states
            << "\n";
  return result;
}

} // namespace fheco::ckks
