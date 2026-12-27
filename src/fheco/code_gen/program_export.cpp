#include "fheco/code_gen/program_export.hpp"
#include "fheco/ckks/joint_placement.hpp"
#include "fheco/ir/op_code.hpp"
#include "fheco/ir/term.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace std;

namespace fheco::code_gen
{
string ProgramExport::path_{};
bool ProgramExport::values_{false};
unordered_map<size_t, size_t> ProgramExport::objects_{};
unordered_set<size_t> ProgramExport::hoisted_{};

void ProgramExport::record_object(size_t term_id, size_t object_id)
{
  if (enabled())
    objects_[term_id] = object_id;
}

void ProgramExport::record_hoisted(size_t input_id)
{
  if (enabled())
    hoisted_.insert(input_id);
}

namespace
{
const char *op_name(ir::OpCode::Type type)
{
  switch (type)
  {
  case ir::OpCode::Type::nop: return "nop";
  case ir::OpCode::Type::encrypt: return "encrypt";
  case ir::OpCode::Type::add: return "add";
  case ir::OpCode::Type::sub: return "sub";
  case ir::OpCode::Type::negate: return "negate";
  case ir::OpCode::Type::rotate: return "rotate";
  case ir::OpCode::Type::square: return "square";
  case ir::OpCode::Type::mul: return "mul";
  case ir::OpCode::Type::mod_switch: return "mod_switch";
  case ir::OpCode::Type::relin: return "relin";
  case ir::OpCode::Type::SumVec: return "SumVec";
  case ir::OpCode::Type::rescale: return "rescale";
  case ir::OpCode::Type::bootstrap: return "bootstrap";
  }
  return "unknown";
}

string json_str(const string &s)
{
  string out = "\"";
  for (char c : s)
  {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + "\"";
}

template <typename T>
string json_list(const vector<T> &values)
{
  string out = "[";
  for (size_t i = 0; i < values.size(); ++i)
    out += (i ? "," : "") + to_string(values[i]);
  return out + "]";
}
} // namespace

void ProgramExport::write(
  const shared_ptr<ir::Func> &func, const string &backend, const ckks::CKKSParams *ckks_params,
  const unordered_set<int> &rotation_steps)
{
  if (!enabled())
    return;

  ofstream os(path_);
  ofstream values_os;
  if (values_)
  {
    values_os.open(path_ + ".values", ios::binary);
    if (!values_os)
      throw runtime_error("cannot write constant values to " + path_ + ".values");
  }
  size_t values_at = 0;
  if (!os)
    throw runtime_error("cannot write program export to " + path_);

  const auto &flow = func->data_flow();
  os << "{\n";
  os << "\"format\": \"chehab-program/1\",\n";
  os << "\"backend\": " << json_str(backend) << ",\n";
  os << "\"func\": " << json_str(func->name()) << ",\n";
  os << "\"slot_count\": " << func->slot_count() << ",\n";

  if (ckks_params)
  {
    os << "\"params\": {\"scheme\": \"ckks\", \"log_n\": " << ckks_params->log_n
       << ", \"log_q\": " << json_list(ckks_params->log_q) << ", \"log_p\": " << json_list(ckks_params->log_p)
       << ", \"log_p_boot\": " << json_list(ckks_params->log_p_boot) << ", \"log_scale\": " << ckks_params->log_scale
       << ", \"bootstrap\": " << (ckks_params->enable_bootstrap ? "true" : "false") << ", \"ring_type\": "
       << (ckks_params->ring_type == ckks::RingType::ConjugateInvariant ? "\"conjugate_invariant\"" : "\"standard\"")
       << ", \"log_slots\": " << ckks_params->log_slots << "},\n";
  }
  else
    os << "\"params\": null,\n";

  vector<int> steps(rotation_steps.begin(), rotation_steps.end());
  sort(steps.begin(), steps.end());
  os << "\"rotation_steps\": " << json_list(steps) << ",\n";

  // Terms in the order the generator emits them: top-sorted, so every operand comes before its users.
  os << "\"terms\": [\n";
  bool first = true;
  for (const auto *term : func->get_top_sorted_terms())
  {
    os << (first ? "" : ",\n") << "{\"id\": " << term->id();
    first = false;

    const char *role = "op";
    if (flow.is_const(term))
      role = "const";
    else if (term->is_leaf())
      role = "input";
    os << ", \"role\": \"" << role << "\"";
    os << ", \"type\": \"" << (term->type() == ir::Term::Type::cipher ? "cipher" : "plain") << "\"";

    if (term->is_operation())
    {
      os << ", \"op\": \"" << op_name(term->op_code().type()) << "\"";
      if (term->op_code().type() == ir::OpCode::Type::rotate)
        os << ", \"steps\": " << term->op_code().steps();
      vector<size_t> operands;
      for (const auto *operand : term->operands())
        operands.push_back(operand->id());
      os << ", \"operands\": " << json_list(operands);
    }

    if (flow.is_const(term))
    {
      const auto &info = flow.constants_info().at(term);
      os << ", \"scalar\": " << (info.is_scalar_ ? "true" : "false");
      // The slots where the constant is not zero, as [start, end) runs (a scalar fills every slot).
      os << ", \"support\": [";
      const size_t count = info.float_val_.empty() ? info.val_.size() : info.float_val_.size();
      auto nonzero = [&](size_t i) {
        return info.float_val_.empty() ? info.val_[i] != 0 : info.float_val_[i] != 0.0;
      };
      const size_t slots = func->slot_count();
      bool first_run = true;
      if (info.is_scalar_)
      {
        if (count && nonzero(0))
        {
          os << "[0," << slots << "]";
          if (values_)
          {
            const float v = static_cast<float>(info.float_val_.empty() ? info.val_[0] : info.float_val_[0]);
            for (size_t k = 0; k < slots; ++k)
              values_os.write(reinterpret_cast<const char *>(&v), sizeof v);
          }
        }
      }
      else
        for (size_t i = 0; i < count;)
        {
          if (!nonzero(i))
          {
            ++i;
            continue;
          }
          size_t j = i;
          while (j < count && nonzero(j))
            ++j;
          os << (first_run ? "" : ",") << "[" << i << "," << j << "]";
          if (values_)
            for (size_t k = i; k < j; ++k)
            {
              const float v = static_cast<float>(info.float_val_.empty() ? info.val_[k] : info.float_val_[k]);
              values_os.write(reinterpret_cast<const char *>(&v), sizeof v);
            }
          first_run = false;
          i = j;
        }
      os << "]";
      if (values_)
      {
        os << ", \"values_at\": " << values_at;
        values_at = static_cast<size_t>(values_os.tellp()) / sizeof(float);
      }
    }

    auto input_it = flow.inputs_info().find(term);
    if (input_it != flow.inputs_info().end())
      os << ", \"label\": " << json_str(input_it->second.label_);

    auto output_it = flow.outputs_info().find(term);
    if (output_it != flow.outputs_info().end())
    {
      vector<string> labels(output_it->second.labels_.begin(), output_it->second.labels_.end());
      sort(labels.begin(), labels.end());
      os << ", \"output\": [";
      for (size_t i = 0; i < labels.size(); ++i)
        os << (i ? "," : "") << json_str(labels[i]);
      os << "]";
    }

    auto object_it = objects_.find(term->id());
    if (object_it != objects_.end())
      os << ", \"object\": " << object_it->second;

    if (hoisted_.count(term->id()))
      os << ", \"hoisted\": true";
    os << "}";
  }
  os << "\n]";
  // The joint placement's plan of this program, when asked for (CKKSParams::joint_plan).
  if (ckks_params && ckks_params->enable_bootstrap && !ckks_params->joint_plan.empty())
    os << ",\n\"joint_plan\": " << ckks::JointPlacement::plan_json(func, *ckks_params);
  os << "\n}\n";

  objects_.clear();
  hoisted_.clear();
}
} // namespace fheco::code_gen
