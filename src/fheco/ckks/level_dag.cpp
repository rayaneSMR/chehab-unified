#include "fheco/ckks/level_dag.hpp"
#include "fheco/ckks/optimal_placement.hpp"
#include "fheco/ckks/orion_placement.hpp"
#include "fheco/ir/op_code.hpp"
#include <algorithm>
#include <queue>
#include <unordered_set>
#include <iostream>
#include <cmath>

namespace fheco::ckks
{

// ==================== LevelDAG Implementation ====================

LevelDAG::LevelDAG(int l_eff, const std::shared_ptr<ir::Func>& func, const CKKSParams& params)
  : l_eff_(l_eff), func_(func), params_(params)
{
}

int LevelDAG::estimate_term_depth(const ir::Term* term) const
{
  // NOTE: This returns the LOCAL depth (how many levels THIS term consumes)
  // NOT the cumulative depth from inputs
  
  auto op_type = term->op_code().type();
  
  // Base case: input/leaf
  if (term->is_leaf() || op_type == ir::OpCode::Type::encrypt)
    return 0;
  
  // Operations that consume levels
  if (op_type == ir::OpCode::Type::mul)
  {
    auto arg1 = term->operands()[0];
    auto arg2 = term->operands()[1];
    
    // A cipher-cipher multiplication consumes a level; a cipher-plain one only where the code
    // generator rescales it (HEonGPU, see CKKSParams::plain_mul_consumes_level).
    const bool cipher1 = arg1->type() == ir::Term::Type::cipher;
    const bool cipher2 = arg2->type() == ir::Term::Type::cipher;
    if (cipher1 && cipher2)
      return 1;
    if ((cipher1 || cipher2) && params_.plain_mul_consumes_level)
      return 1;
    return 0;
  }
  
  if (op_type == ir::OpCode::Type::square)
    return 1;

  // The rescales and mod_switches inserted by CKKSScaleManager consume a level too. Both code
  // generators rescale a cipher x cipher product right after it, and the HEonGPU one then skips
  // an explicit rescale of that product, so such a rescale costs nothing more.
  if (op_type == ir::OpCode::Type::rescale)
  {
    // HEonGPU: every product is rescaled where it is computed (multiply_plain, square, and the
    // relin that follows each cipher x cipher product), so the generator emits no rescale for a
    // rescale term (its operand is never a product left unrescaled), e.g. the one matmul puts on its
    // sum of plaintext products. Charging it would count that layer's level twice.
    if (params_.plain_mul_consumes_level)
      return 0;
    const auto *operand = term->operands()[0];
    const auto operand_type = operand->is_operation() ? operand->op_code().type() : ir::OpCode::Type::nop;
    const bool rescaled_product = operand_type == ir::OpCode::Type::square ||
      (operand_type == ir::OpCode::Type::mul && estimate_term_depth(operand) > 0);
    return rescaled_product ? 0 : 1;
  }
  if (op_type == ir::OpCode::Type::mod_switch)
    return 1;

  // Other operations don't consume levels
  return 0;
}

std::vector<size_t> LevelDAG::get_bootstrap_locations()
{
  bootstrap_locations_.clear();
  total_bootstraps_ = 0;
  
  // =================================================================
  // Lazy bootstrap placement:
  // - Simulate execution in topological order over ALL cipher terms
  // - Propagate levels through non-level-consuming ops (add, sub, etc.)
  // - Bootstrap when a level-consuming op would hit level 0 but there
  //   are more level-consuming operations remaining
  // - After bootstrap, level resets to l_eff (max level)
  // =================================================================
  
  auto sorted_terms = func_->get_top_sorted_terms();
  std::unordered_map<size_t, int> current_levels;
  
  std::vector<const ir::Term*> cipher_terms;
  int total_level_consuming = 0;
  const std::unordered_map<size_t, int> scale = term_scales();
  auto scale_of = [&](const ir::Term* t) {
    if (t->type() != ir::Term::Type::cipher)
      return 1;
    auto it = scale.find(t->id());
    return it == scale.end() ? 1 : it->second;
  };

  for (auto* term : sorted_terms)
  {
    if (term->type() != ir::Term::Type::cipher)
      continue;
    cipher_terms.push_back(term);

    int local_depth = estimate_term_depth(term);
    if (local_depth > 0 && !term->is_leaf())
      ++total_level_consuming;
  }
  
#ifdef FHECO_LOGGING
  std::clog << "  Level-consuming terms: " << total_level_consuming << "\n";
  std::clog << "  Total cipher terms: " << cipher_terms.size() << "\n";
  std::clog << "  l_eff (max level): " << l_eff_ << "\n";
#endif
  
  // Initialize leaf cipher terms at max level
  for (auto* term : cipher_terms)
  {
    if (term->is_leaf())
    {
      current_levels[term->id()] = l_eff_;
    }
  }
  
  int remaining_consuming = total_level_consuming;
  
  // Process ALL cipher terms in topological order so that levels propagate
  // correctly through non-level-consuming operations (add_plain, etc.)
  // The IR replaces every use of a bootstrapped term with the bootstrap's result, also in the terms
  // already processed, so their levels are recomputed after each one.
  std::unordered_set<size_t> bootstrapped;
  auto min_cipher_operand_level = [&](const ir::Term* t) {
    int level = l_eff_;
    for (auto* operand : t->operands())
      if (operand->type() == ir::Term::Type::cipher)
      {
        auto it = current_levels.find(operand->id());
        if (it != current_levels.end())
          level = std::min(level, it->second);
      }
    return level;
  };

  for (size_t index = 0; index < cipher_terms.size(); ++index)
  {
    const ir::Term* term = cipher_terms[index];
    if (term->is_leaf())
      continue;
    
    int local_depth = estimate_term_depth(term);
    bool is_level_consuming = (local_depth > 0);
    
    if (is_level_consuming)
      --remaining_consuming;
    
    bool has_more_ops = (remaining_consuming > 0);
    
    // Get minimum operand level
    int min_operand_level = l_eff_;
    const ir::Term* lowest_operand = nullptr;
    
    for (auto* operand : term->operands())
    {
      if (operand->type() == ir::Term::Type::cipher)
      {
        auto it = current_levels.find(operand->id());
        if (it != current_levels.end() && it->second < min_operand_level)
        {
          min_operand_level = it->second;
          lowest_operand = operand;
        }
      }
    }
    
    // Level after this operation (without bootstrap)
    int output_level = min_operand_level - local_depth;
    
    // A rescale or mod_switch may reach level 0: the bootstrap then comes before the next product,
    // on the rescaled ciphertext at level 0, which is what the bootstrapping circuit starts from.
    const auto op_type = term->op_code().type();
    // In HEonGPU every level-consuming op ends with its rescale (see estimate_term_depth), so a
    // product may reach level 0 as well; its bootstrap() drops to Q0 before bootstrapping anyway.
    // lazy0: on Lattigo too, since its bootstrapping accepts an input at level 0 (BOOTSTRAPPING.md 2.4).
    const int min_output_level =
      op_type == ir::OpCode::Type::rescale || op_type == ir::OpCode::Type::mod_switch ||
      params_.plain_mul_consumes_level || params_.bootstrap_placement == BootstrapPlacement::lazy0 ? 0 : 1;
    // Below level 0 the operation cannot run: a bootstrap is always needed. Level 0 itself is
    // avoided only when a level-consuming operation follows. Every operand too low is
    // bootstrapped (a product of two ciphertexts both at the bottom needs both).
    auto needs_bootstrap = [&]() {
      return is_level_consuming &&
        (output_level < 0 || (output_level < min_output_level && has_more_ops));
    };
    while (needs_bootstrap())
    {
      lowest_operand = nullptr;
      int lowest_level = l_eff_;
      for (auto* operand : term->operands())
      {
        if (operand->type() != ir::Term::Type::cipher)
          continue;
        auto it = current_levels.find(operand->id());
        if (it != current_levels.end() && it->second < lowest_level)
        {
          lowest_level = it->second;
          lowest_operand = operand;
        }
      }
      if (lowest_operand == nullptr)
        break;  // every operand at the top already: the operation alone exceeds the levels

      // A rotation or negation keeps the level: bootstrap the ciphertext it comes from instead, so
      // one bootstrap serves all its rotations (a matmul's baby steps).
      // A ciphertext above scale Delta (a Lattigo plaintext product before its rescale, or what is
      // computed from one) is never bootstrapped: Lattigo's bootstrapping refuses it (Q0/scale
      // below half its message ratio), and its rescale needs a level anyway. The bootstrap goes on
      // the lowest of the ciphertexts it is computed from, until one is at scale Delta.
      const ir::Term* target = lowest_operand;
      while (target->is_operation())
      {
        const auto target_type = target->op_code().type();
        const ir::Term* source = nullptr;
        if (scale_of(target) > 1)
        {
          int source_level = l_eff_ + 1;
          for (auto* operand : target->operands())
          {
            if (operand->type() != ir::Term::Type::cipher)
              continue;
            auto it = current_levels.find(operand->id());
            const int operand_level = it == current_levels.end() ? l_eff_ : it->second;
            if (operand_level < source_level)
            {
              source_level = operand_level;
              source = operand;
            }
          }
        }
        else if (target_type == ir::OpCode::Type::rotate || target_type == ir::OpCode::Type::negate)
        {
          source = target->operands()[0];
          auto it = current_levels.find(source->id());
          if (source->type() != ir::Term::Type::cipher || it == current_levels.end() ||
              it->second != current_levels[target->id()])
            source = nullptr;
        }
        if (source == nullptr)
          break;
        target = source;
      }
      if (bootstrapped.count(target->id()))
        break;  // already at the top: the operation alone exceeds the levels
      bootstrap_locations_.push_back(target->id());
      ++total_bootstraps_;
      
#ifdef FHECO_LOGGING
      int old_level = current_levels.count(target->id()) 
                        ? current_levels[target->id()] : -1;
#endif
      current_levels[target->id()] = l_eff_;
      bootstrapped.insert(target->id());
      
      // Recalculate the levels after the bootstrap
      for (size_t before = 0; before < index; ++before)
      {
        const ir::Term* t = cipher_terms[before];
        if (t->is_leaf() || bootstrapped.count(t->id()))
          continue;
        current_levels[t->id()] = std::max(0, min_cipher_operand_level(t) - estimate_term_depth(t));
      }
      min_operand_level = min_cipher_operand_level(term);
      output_level = min_operand_level - local_depth;
      
#ifdef FHECO_LOGGING
      std::clog << "  Bootstrap #" << total_bootstraps_ << " on $" 
                << target->id() << " (level " << old_level << " -> " << l_eff_ << ")\n";
#endif
    }
    
    current_levels[term->id()] = std::max(0, output_level);
  }
  
  levels_.clear();
  for (auto* term : cipher_terms)
  {
    auto it = current_levels.find(term->id());
    levels_[term->id()] = it != current_levels.end() ? it->second : l_eff_;
  }
  
  return bootstrap_locations_;
}

std::unordered_map<size_t, int> LevelDAG::term_scales() const
{
  // Scale of each ciphertext as a power of Delta, by the levels the code generator spends: a
  // product multiplies the scales, and each level it consumes divides them by one prime (about
  // Delta). Lattigo leaves a cipher x plain product at Delta^2 until its explicit rescale term;
  // HEonGPU rescales every product where it is computed, so its scales stay at Delta.
  std::unordered_map<size_t, int> scale;
  auto scale_of = [&](const ir::Term* t) {
    if (t->type() != ir::Term::Type::cipher)
      return 1;
    auto it = scale.find(t->id());
    return it == scale.end() ? 1 : it->second;
  };
  for (auto* term : func_->get_top_sorted_terms())
  {
    if (term->type() != ir::Term::Type::cipher)
      continue;
    const int local_depth = estimate_term_depth(term);
    int s = 1;
    if (term->is_operation() && term->op_code().type() != ir::OpCode::Type::encrypt &&
        term->op_code().type() != ir::OpCode::Type::bootstrap)
    {
      const auto op_type = term->op_code().type();
      if (op_type == ir::OpCode::Type::mul || op_type == ir::OpCode::Type::square)
      {
        s = 0;
        for (auto* operand : term->operands())
          s += scale_of(operand);
        if (op_type == ir::OpCode::Type::square)
          s *= 2;
        s -= local_depth;
      }
      else if (op_type == ir::OpCode::Type::rescale)
        s = scale_of(term->operands()[0]) - local_depth;
      else
        for (auto* operand : term->operands())
          s = std::max(s, scale_of(operand));
    }
    scale[term->id()] = std::max(1, s);
  }
  return scale;
}

// ==================== BootstrapSolver Implementation ====================

BootstrapSolver::BootstrapSolver(const std::shared_ptr<ir::Func>& func,
                                 const CKKSParams& params)
  : func_(func), params_(params)
{
}

BootstrapSolver::SolveResult BootstrapSolver::solve()
{
  const int l_eff = static_cast<int>(params_.max_level());
  result_ = SolveResult{};
  result_.input_level = l_eff;
  if (params_.bootstrap_placement == BootstrapPlacement::orion)
  {
    OrionPlacement orion(l_eff, func_, params_);
    auto placement = orion.solve();
    result_.bootstrap_locations = placement.bootstrap_locations;
    result_.level_assignments = placement.term_levels;
  }
  else if (params_.bootstrap_placement == BootstrapPlacement::optimal)
  {
    OptimalPlacement optimal(l_eff, func_, params_);
    auto placement = optimal.solve();
    result_.bootstrap_locations = placement.bootstrap_locations;
    result_.level_assignments = placement.term_levels;
  }
  else
  {
    LevelDAG lazy(l_eff, func_, params_);
    result_.bootstrap_locations = lazy.get_bootstrap_locations();
    result_.level_assignments = lazy.get_levels();
  }
  result_.num_bootstraps = static_cast<int>(result_.bootstrap_locations.size());
  return result_;
}

void BootstrapSolver::print_solution(std::ostream& os) const
{
  os << "BootstrapSolver Solution:\n";
  os << "  Input level: " << result_.input_level << "\n";
  os << "  Num bootstraps: " << result_.num_bootstraps << "\n";
  os << "  Bootstrap locations: ";
  for (size_t loc : result_.bootstrap_locations)
    os << "$" << loc << " ";
  os << "\n";
}

} // namespace fheco::ckks
