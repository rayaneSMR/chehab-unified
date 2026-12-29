#include "fheco/code_gen/gen_func_lattigo.hpp"
#include "fheco/code_gen/constants_file.hpp"
#include "fheco/code_gen/constants_lattigo.hpp"
#include "fheco/code_gen/program_export.hpp"
#include "fheco/ckks/ckks_params.hpp"
#include "fheco/ir/common.hpp"
#include "fheco/ir/func.hpp"
#include "fheco/passes/prepare_code_gen.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace fheco::code_gen::lattigo
{

namespace
{
// set_network_files
string constants_file, network_file;

string quoted(const string &text)
{
  ostringstream os;
  os << std::quoted(text);
  return os.str();
}

// The program's readers of the files of set_network_files, by their absolute paths.
void gen_file_readers_go(ostream &os)
{
  if (!constants_file.empty())
  {
    os << "const constantsPath = " << quoted(filesystem::absolute(constants_file).string()) << "\n";
    os << R"(
// constant k encoded at the highest level.
func encodeConstant(params hefloat.Parameters, encoder *hefloat.Encoder, k int) *rlwe.Plaintext {
	pt := hefloat.NewPlaintext(params, params.MaxLevel())
	encodeConstantInto(params, encoder, k, pt)
	return pt
}

// encodeConstantInto encodes constant k at pt's level. Its values were written by CHEHAB to constantsPath: the
// count K, K + 1 offsets (uint64) into the nonzero slots, the slots (uint32), the values (float64).
func encodeConstantInto(params hefloat.Parameters, encoder *hefloat.Encoder, k int, pt *rlwe.Plaintext) {
	if constants == nil {
		f, err := os.Open(constantsPath)
		if err != nil { panic(err) }
		constants = f
		constantsCount = int64(binary.LittleEndian.Uint64(readConstants(&slotBytes, 0, 8)))
		constantsTotal = int64(binary.LittleEndian.Uint64(readConstants(&slotBytes, 8+8*constantsCount, 8)))
		constantValues = make([]float64, params.MaxSlots())
	}
	bounds := readConstants(&slotBytes, 8+8*int64(k), 16)
	start, end := int64(binary.LittleEndian.Uint64(bounds)), int64(binary.LittleEndian.Uint64(bounds[8:]))
	base := 8 + 8*(constantsCount+1)
	slots := readConstants(&slotBytes, base+4*start, 4*(end-start))
	values := readConstants(&valueBytes, base+4*constantsTotal+8*start, 8*(end-start))
	clear(constantValues)
	for i := 0; i < int(end-start); i++ {
		constantValues[binary.LittleEndian.Uint32(slots[4*i:])] = math.Float64frombits(binary.LittleEndian.Uint64(values[8*i:]))
	}
	if err := encoder.Encode(constantValues, pt); err != nil { panic(err) }
}

var (
	constants                      *os.File
	constantsCount, constantsTotal int64
	constantValues                 []float64
	slotBytes, valueBytes          []byte
)

// readConstants reads into *buffer, which it grows when needed.
func readConstants(buffer *[]byte, at, size int64) []byte {
	if int64(cap(*buffer)) < size { *buffer = make([]byte, size) }
	data := (*buffer)[:size]
	if _, err := constants.ReadAt(data, at); err != nil { panic(err) }
	return data
}

)";
  }
  if (!network_file.empty())
  {
    os << "const networkPath = " << quoted(filesystem::absolute(network_file).string()) << "\n";
    os << R"(
// The numbers of the "image" and "expected" lines of networkPath.
func readNetwork() (image, expected []float64) {
	f, err := os.Open(networkPath)
	if err != nil { panic(err) }
	defer f.Close()
	numbers := func(line string) (out []float64) {
		for _, field := range strings.Fields(line)[1:] {
			v, err := strconv.ParseFloat(field, 64)
			if err != nil { panic(err) }
			out = append(out, v)
		}
		return
	}
	for r := bufio.NewReader(f); ; {
		line, err := r.ReadString('\n')
		if strings.HasPrefix(line, "image ") { image = numbers(line) }
		if strings.HasPrefix(line, "expected ") { expected = numbers(line) }
		if err != nil { break }
	}
	if image == nil || expected == nil { panic("no image or expected line in " + networkPath) }
	return
}

)";
  }
}

// The file header, with the imports of these readers.
string header_with_readers(string_view header)
{
  string text(header), imports;
  if (!network_file.empty()) imports += "\t\"bufio\"\n";
  if (!constants_file.empty()) imports += "\t\"encoding/binary\"\n";
  const string open = "import (\n";
  return text.insert(text.find(open) + open.size(), imports);
}

bool can_generate_primitive_reference(const shared_ptr<ir::Func> &func)
{
  unordered_set<size_t> supported;
  for (const auto &input : func->data_flow().inputs_info())
    if (input.first->type() == ir::Term::Type::cipher)
      supported.insert(input.first->id());
  for (const auto &constant : func->data_flow().constants_info())
    supported.insert(constant.first->id());

  for (const auto *term : func->get_top_sorted_terms())
  {
    if (!term->is_operation())
      continue;

    const auto type = term->op_code().type();
    const auto required_operands = type == ir::OpCode::Type::add ||
      type == ir::OpCode::Type::sub || type == ir::OpCode::Type::mul ? 2 : 1;
    if (term->operands().size() < required_operands)
      return false;
    for (size_t index = 0; index < required_operands; ++index)
      if (!supported.count(term->operands()[index]->id()))
        return false;

    switch (type)
    {
      case ir::OpCode::Type::encrypt:
      case ir::OpCode::Type::add:
      case ir::OpCode::Type::sub:
      case ir::OpCode::Type::negate:
      case ir::OpCode::Type::rotate:
      case ir::OpCode::Type::square:
      case ir::OpCode::Type::mul:
      case ir::OpCode::Type::mod_switch:
      case ir::OpCode::Type::relin:
      case ir::OpCode::Type::SumVec:
      case ir::OpCode::Type::rescale:
      case ir::OpCode::Type::bootstrap:
        supported.insert(term->id());
        break;
      default:
        return false;
    }
  }

  for (const auto &output : func->data_flow().outputs_info())
    if (output.first->type() != ir::Term::Type::cipher || !supported.count(output.first->id()))
      return false;
  return true;
}

// Writes the plain (unencrypted) reference of the circuit, used to check the precision of the
// decrypted outputs. The values live in a table `ref` instead of one local per term, so that the
// statements can be split into functions of at most ~max_chunk_lines lines (written to `funcs`,
// after main): the Go compiler's time grows much faster than linearly with the size of a
// function. A value is dropped (ref[k] = nil) after its last use, as Go does for a local.
void gen_primitive_reference_go(const shared_ptr<ir::Func> &func, ostream &os, ostream &funcs)
{
  constexpr size_t max_chunk_lines = 4000;
  unordered_map<size_t, string> references;
  size_t n_refs = 0;
  auto new_ref = [&](size_t id) {
    auto ref = "ref[" + to_string(n_refs++) + "]";
    references.emplace(id, ref);
    return ref;
  };

  // Last operation reading each term; outputs are kept to the end.
  unordered_map<size_t, const ir::Term *> last_use;
  for (const auto *term : func->get_top_sorted_terms())
    if (term->is_operation())
      for (const auto &operand : term->operands())
        last_use[operand->id()] = term;
  for (const auto &output : func->data_flow().outputs_info())
    last_use.erase(output.first->id());

  size_t n_chunks = 0;
  size_t chunk_lines = max_chunk_lines;
  auto emit = [&](const string &stmt) {
    if (chunk_lines >= max_chunk_lines)
    {
      if (n_chunks)
        funcs << "}\n\n";
      funcs << "func reference_" << n_chunks++ << "(ref [][]float64, values []float64) {\n";
      funcs << "\t_ = values\n";
      chunk_lines = 0;
    }
    funcs << stmt;
    chunk_lines += std::count(stmt.begin(), stmt.end(), '\n');
  };

  for (const auto &input : func->data_flow().inputs_info())
  {
    if (input.first->type() != ir::Term::Type::cipher)
      continue;
    emit("\t" + new_ref(input.first->id()) + " = append([]float64(nil), values...)\n");
  }

  for (const auto &constant : func->data_flow().constants_info())
  {
    const auto ref = new_ref(constant.first->id());
    ostringstream stmt;
    stmt << "\t" << ref << " = make([]float64, len(values))\n";
    if (constant.second.is_scalar_)
    {
      double scalar_val = !constant.second.float_val_.empty() ? constant.second.float_val_[0] : static_cast<double>(constant.second.val_[0]);
      stmt << "\tfor i := range " << ref << " { " << ref << "[i] = " << scalar_val << " }\n";
    }
    else
    {
      const bool has_float = !constant.second.float_val_.empty();
      const size_t vec_size = has_float ? constant.second.float_val_.size() : constant.second.val_.size();
      size_t nz = 0;
      for (size_t i = 0; i < vec_size; ++i)
      {
        double v = has_float ? constant.second.float_val_[i] : static_cast<double>(constant.second.val_[i]);
        if (v != 0.0) ++nz;
      }
      if (nz * 4 < vec_size)
      {
        for (size_t index = 0; index < vec_size; ++index)
        {
          double v = has_float ? constant.second.float_val_[index] : static_cast<double>(constant.second.val_[index]);
          if (v != 0.0)
            stmt << "\t" << ref << "[" << index << "] = " << v << "\n";
        }
      }
      else
      {
        stmt << "\tcopy(" << ref << ", []float64{";
        for (size_t index = 0; index < vec_size; ++index)
        {
          if (index) stmt << ", ";
          double v = has_float ? constant.second.float_val_[index] : static_cast<double>(constant.second.val_[index]);
          stmt << v;
        }
        stmt << "})\n";
      }
    }
    emit(stmt.str());
  }

  for (const auto *term : func->get_top_sorted_terms())
  {
    if (!term->is_operation())
      continue;

    const auto operand = references.at(term->operands()[0]->id());
    const auto type = term->op_code().type();
    ostringstream stmt;
    if (type == ir::OpCode::Type::encrypt || type == ir::OpCode::Type::mod_switch ||
        type == ir::OpCode::Type::relin || type == ir::OpCode::Type::rescale ||
        type == ir::OpCode::Type::bootstrap)
    {
      const auto ref = new_ref(term->id());
      stmt << "\t" << ref << " = " << operand << "\n";
    }
    else if (type == ir::OpCode::Type::rotate)
    {
      const auto ref = new_ref(term->id());
      stmt << "\t" << ref << " = make([]float64, len(" << operand << "))\n";
      stmt << "\tfor i := range " << ref << " { " << ref << "[i] = " << operand
           << "[(i + " << term->op_code().steps() << " + len(" << operand << ")) % len(" << operand << ")] }\n";
    }
    else if (type == ir::OpCode::Type::SumVec)
    {
      const auto ref = new_ref(term->id());
      stmt << "\t" << ref << " = append([]float64(nil), " << operand << "...)\n";
      for (int step = term->op_code().size() / 2; step >= 1; step /= 2)
      {
        stmt << "\t{ next := make([]float64, len(" << ref << ")); for i := range next { next[i] = "
             << ref << "[i] + " << ref << "[(i + " << step << ") % len(" << ref << ")] }; "
             << ref << " = next }\n";
      }
    }
    else
    {
      const auto operand2 = type == ir::OpCode::Type::negate || type == ir::OpCode::Type::square
        ? string() : references.at(term->operands()[1]->id());
      const auto ref = new_ref(term->id());
      stmt << "\t" << ref << " = make([]float64, len(" << operand << "))\n";
      if (type == ir::OpCode::Type::negate)
      {
        stmt << "\tfor i := range " << ref << " { " << ref << "[i] = -" << operand << "[i] }\n";
      }
      else if (type == ir::OpCode::Type::square)
      {
        stmt << "\tfor i := range " << ref << " { " << ref << "[i] = " << operand << "[i] * " << operand << "[i] }\n";
      }
      else
      {
        const char *op = type == ir::OpCode::Type::add ? "+" :
          type == ir::OpCode::Type::sub ? "-" : "*";
        stmt << "\tfor i := range " << ref << " { " << ref << "[i] = " << operand
             << "[i] " << op << " " << operand2 << "[i] }\n";
      }
    }
    unordered_set<size_t> dropped;
    for (const auto &operand_term : term->operands())
    {
      auto it = last_use.find(operand_term->id());
      if (it != last_use.end() && it->second == term && dropped.insert(operand_term->id()).second)
        stmt << "\t" << references.at(operand_term->id()) << " = nil\n";
    }
    emit(stmt.str());
  }
  if (n_chunks)
    funcs << "}\n\n";

  os << "\tref := make([][]float64, " << n_refs << ")\n";
  for (size_t i = 0; i < n_chunks; ++i)
    os << "\treference_" << i << "(ref, values)\n";
  os << "\texpectedOutputs := make(map[string][]float64)\n";
  for (const auto &output : func->data_flow().outputs_info())
  {
    const auto &ref = references.at(output.first->id());
    for (const auto &label : output.second.labels_)
      os << "\texpectedOutputs[\"" << label << "\"] = " << ref << "\n";
  }
}

} // namespace

void set_network_files(const string &constants, const string &network)
{
  constants_file = constants;
  network_file = network;
}

void gen_func_lattigo(
  const shared_ptr<ir::Func> &func,
  const unordered_set<int> &rotation_steps,
  ostream &os,
  const string &func_name,
  const ckks::CKKSParams* ckks_params)
{
  passes::prepare_code_gen(func);
  
  // Write Go file header with imports (include bootstrap imports if needed)
  if (ckks_params && ckks_params->enable_bootstrap)
  {
    os << header_with_readers(go_file_header_bootstrap);
  }
  else if (ckks_params && (ckks_params->ring_type == ckks::RingType::ConjugateInvariant || ckks_params->hamming_weight == 8192))
  {
    os << header_with_readers(go_file_header_ring);
  }
  else
  {
    os << header_with_readers(go_file_header);
  }
  
  gen_rotation_steps_getter_go(func_name, rotation_steps, os);
  os << "\n";
  
  gen_file_readers_go(os);
  gen_const_terms_go(func->data_flow().constants_info(), func->clear_data_evaluator().signedness(), os);

  gen_func_signature_go(func_name, os);
  os << " {\n";
  
  TermsCtxtObjectsInfo terms_ctxt_objects_info;
  gen_input_terms_go(func->data_flow().inputs_info(), os, terms_ctxt_objects_info);
  gen_op_terms_go(func, os, terms_ctxt_objects_info);
  gen_output_terms_go(func->data_flow().outputs_info(), os, terms_ctxt_objects_info);
  
  os << "}\n\n";
  
  // Collect unique cipher input labels for main() input preparation
  std::set<std::string> cipher_input_labels;
  for (const auto &input_info : func->data_flow().inputs_info())
  {
    if (input_info.first->type() == ir::Term::Type::cipher)
      cipher_input_labels.insert(input_info.second.label_);
  }

  std::size_t bootstrap_count = 0;
  for (auto term : func->get_top_sorted_terms())
    bootstrap_count += term->is_operation() && term->op_code().type() == ir::OpCode::Type::bootstrap;

  // Generate main function with setup (pass CKKS params)
  gen_main_go(func_name, rotation_steps, os, func, ckks_params, cipher_input_labels, bootstrap_count);

  ProgramExport::write(func, "lattigo", ckks_params, rotation_steps);
}

void gen_func_signature_go(const string &func_name, ostream &os)
{
  os << "func " << func_name << "(\n";
  os << "\tencryptedInputs map[string]*rlwe.Ciphertext,\n";
  os << "\tencodedInputs map[string]*rlwe.Plaintext,\n";
  os << "\tencryptedOutputs map[string]*rlwe.Ciphertext,\n";
  os << "\tencodedOutputs map[string]*rlwe.Plaintext,\n";
  os << "\tencoder *hefloat.Encoder,\n";
  os << "\tenc *rlwe.Encryptor,\n";
  os << "\teval *hefloat.Evaluator,\n";
  os << "\tparams hefloat.Parameters,\n";
  os << ")";
}

void gen_cipher_var_id_go(size_t term_id, ostream &os)
{
  os << "c" << term_id;
}

void gen_plain_var_id_go(size_t term_id, ostream &os)
{
  os << "p" << term_id;
}

void gen_input_terms_go(
  const ir::InputTermsInfo &input_terms_info,
  ostream &os,
  TermsCtxtObjectsInfo &terms_ctxt_objects_info)
{
  for (const auto &input_info : input_terms_info)
  {
    auto term = input_info.first;
    auto object_id = term->id();
    
    if (term->type() == ir::Term::Type::cipher)
    {
      terms_ctxt_objects_info.emplace(term->id(), CtxtObjectInfo{object_id, term->parents().size()});
      ProgramExport::record_object(term->id(), object_id);
      os << "\t";
      gen_cipher_var_id_go(object_id, os);
      os << " := encryptedInputs[\"" << input_info.second.label_ << "\"]\n";
      os << "\t_ = ";
      gen_cipher_var_id_go(object_id, os);
      os << "\n";
    }
    else
    {
      os << "\t";
      gen_plain_var_id_go(object_id, os);
      os << " := encodedInputs[\"" << input_info.second.label_ << "\"]\n";
      os << "\t_ = ";
      gen_plain_var_id_go(object_id, os);
      os << "\n";
    }
  }
}

void gen_const_terms_go(
  const ir::ConstTermsValues &const_terms_info,
  bool signedness,
  ostream &os)
{
  if (const_terms_info.empty())
  {
    os << "func init_constants(params hefloat.Parameters, encoder *hefloat.Encoder) {}\n\n";
    return;
  }
    
  os << "var (\n";
  for (const auto &const_info : const_terms_info)
  {
    auto term = const_info.first;
    auto object_id = term->id();
    os << "\t";
    gen_plain_var_id_go(object_id, os);
    os << " *rlwe.Plaintext\n";
  }
  os << ")\n\n";

  // The constants are encoded by chunk functions of at most ~max_chunk_lines lines, called in
  // order by init_constants: the Go compiler's time grows much faster than linearly with the
  // size of a function, and one function for thousands of constants takes hours to compile.
  // The objects and their encoding order are unchanged.
  unordered_map<size_t, size_t> entry;
  if (!constants_file.empty())
    entry = write_constants_file(const_terms_info, constants_file);
  constexpr size_t max_chunk_lines = 4000;
  size_t n_chunks = 0;
  size_t chunk_lines = 0;
  auto open_chunk = [&]() {
    os << "func init_constants_" << n_chunks++ << "(params hefloat.Parameters, encoder *hefloat.Encoder) {\n";
    os << "\tslotCount := params.MaxSlots()\n";
    os << "\t_ = slotCount\n";
    chunk_lines = 0;
  };
  open_chunk();

  for (const auto &const_info : const_terms_info)
  {
    auto term = const_info.first;
    auto object_id = term->id();

    if (chunk_lines >= max_chunk_lines)
    {
      os << "}\n\n";
      open_chunk();
    }
    os << "\t";
    gen_plain_var_id_go(object_id, os);
    if (auto it = entry.find(object_id); it != entry.end())
    {
      os << " = encodeConstant(params, encoder, " << it->second << ")\n";
      ++chunk_lines;
      continue;
    }
    os << " = hefloat.NewPlaintext(params, params.MaxLevel())\n";
    
    if (const_info.second.is_scalar_)
    {
      double scalar_val = !const_info.second.float_val_.empty() ? const_info.second.float_val_[0] : static_cast<double>(const_info.second.val_[0]);
      os << "\t{\n";
      os << "\t\tvalues := make([]float64, slotCount)\n";
      os << "\t\tfor i := range values {\n";
      os << "\t\t\tvalues[i] = float64(" << scalar_val << ")\n";
      os << "\t\t}\n";
      os << "\t\tencoder.Encode(values, ";
      gen_plain_var_id_go(object_id, os);
      os << ")\n";
      os << "\t}\n";
    }
    else
    {
      const bool has_float = !const_info.second.float_val_.empty();
      const size_t vec_size = has_float ? const_info.second.float_val_.size() : const_info.second.val_.size();
      size_t nz = 0;
      for (size_t i = 0; i < vec_size; ++i)
      {
        double v = has_float ? const_info.second.float_val_[i] : static_cast<double>(const_info.second.val_[i]);
        if (v != 0.0) ++nz;
      }
      os << "\t{\n";
      if (nz * 4 < vec_size)
      {
        os << "\t\tvalues := make([]float64, slotCount)\n";
        for (size_t i = 0; i < vec_size; ++i)
        {
          double v = has_float ? const_info.second.float_val_[i] : static_cast<double>(const_info.second.val_[i]);
          if (v != 0.0)
          {
            os << "\t\tvalues[" << i << "] = float64(" << v << ")\n";
          }
        }
        chunk_lines += nz;
      }
      else
      {
        os << "\t\tvalues := []float64{";
        for (size_t i = 0; i < vec_size; ++i)
        {
          double v = has_float ? const_info.second.float_val_[i] : static_cast<double>(const_info.second.val_[i]);
          if (i > 0) os << ", ";
          os << "float64(" << v << ")";
        }
        os << "}\n";
      }
      os << "\t\tencoder.Encode(values, ";
      gen_plain_var_id_go(object_id, os);
      os << ")\n";
      os << "\t}\n";
    }
    chunk_lines += 6;
  }
  os << "}\n\n";

  os << "func init_constants(params hefloat.Parameters, encoder *hefloat.Encoder) {\n";
  for (size_t i = 0; i < n_chunks; ++i)
    os << "\tinit_constants_" << i << "(params, encoder)\n";
  os << "}\n\n";
}

void gen_op_terms_go(
  const shared_ptr<ir::Func> &func,
  ostream &os,
  TermsCtxtObjectsInfo &terms_ctxt_objects_info)
{
  os << "\n\t// FHE Operations\n";

  std::unordered_map<size_t, std::vector<const ir::Term *>> rotation_clusters;
  for (auto term : func->get_top_sorted_terms())
    if (term->is_operation() && term->op_code().type() == ir::OpCode::Type::rotate)
      rotation_clusters[term->operands()[0]->id()].push_back(term);

  std::unordered_set<size_t> hoisted_inputs;
  for (const auto &[input_id, rotations] : rotation_clusters)
    if (rotations.size() >= 2)
    {
      hoisted_inputs.insert(input_id);
      ProgramExport::record_hoisted(input_id);
    }
  if (!hoisted_inputs.empty())
  {
    os << "\tbuffDecompQP := make([]ringqp.Poly, params.BaseRNSDecompositionVectorSize(params.MaxLevelQ(), 0))\n";
    os << "\tfor i := range buffDecompQP {\n";
    os << "\t\tbuffDecompQP[i] = params.RingQP().NewPoly()\n";
    os << "\t}\n";
    os << "\tvar lastDecompID int = -1\n";
  }
  
  for (auto term : func->get_top_sorted_terms())
  {
    if (!term->is_operation())
      continue;

    // Marks where each term's code starts, so memory probes can be placed at a given term
    if (ProgramExport::enabled())
      os << "\t// term " << term->id() << "\n";

    auto term_object_id = term->id();
    vector<size_t> operands_ctxt_objects_ids(term->operands().size());
    unordered_map<size_t, size_t> operands_multip;
    
    for (size_t i = 0; i < operands_ctxt_objects_ids.size(); ++i)
    {
      auto operand = term->operands()[i];
      if (operand->type() != ir::Term::Type::cipher)
        continue;

      auto multip = ++operands_multip[operand->id()];
      auto operand_object_info_it = terms_ctxt_objects_info.find(operand->id());
      
      if (operand_object_info_it == terms_ctxt_objects_info.end())
      {
        operands_ctxt_objects_ids[i] = term_object_id;
        continue;
      }
      
      auto &operand_object_info = operand_object_info_it->second;
      operands_ctxt_objects_ids[i] = operand_object_info.id_;
      
      if (func->data_flow().is_output(operand) || operand->type() == ir::Term::Type::plain || multip > 1)
        continue;

      --operand_object_info.dep_count_;
      if (term_object_id == term->id() && operand_object_info.dep_count_ == 0)
      {
        term_object_id = operands_ctxt_objects_ids[i];
        terms_ctxt_objects_info.erase(operand_object_info_it);
      }
    }

    if (term_object_id == term->id())
    {
      for (auto it = terms_ctxt_objects_info.begin(); it != terms_ctxt_objects_info.end(); ++it)
      {
        if (it->second.dep_count_ == 0)
        {
          term_object_id = it->second.id_;
          terms_ctxt_objects_info.erase(it);
          break;
        }
      }
    }
    
    auto dep_count = term->parents().size();
    if (func->data_flow().is_output(term))
      ++dep_count;

    terms_ctxt_objects_info.emplace(term->id(), CtxtObjectInfo{term_object_id, dep_count});
    ProgramExport::record_object(term->id(), term_object_id);

    // Declare new ciphertext if needed
    if (term_object_id == term->id())
    {
      os << "\tvar ";
      gen_cipher_var_id_go(term_object_id, os);
      os << " *rlwe.Ciphertext\n";
    }

    // Generate the operation
    vector<ir::Term::Type> operands_types;
    operands_types.reserve(term->operands().size());
    transform(
      term->operands().cbegin(), term->operands().cend(), back_inserter(operands_types),
      [](const ir::Term *operand) { return operand->type(); });

    if (term->op_code() == ir::OpCode::encrypt)
    {
      // Encrypt operation
      os << "\t";
      gen_cipher_var_id_go(term_object_id, os);
      os << ", _ = enc.EncryptNew(";
      gen_plain_var_id_go(term->operands()[0]->id(), os);
      os << ")\n";
    }
    else if (term->op_code().type() == ir::OpCode::Type::rotate)
    {
      int steps = term->op_code().steps();
      const auto input_id = term->operands()[0]->id();
      const auto input_object_id = operands_ctxt_objects_ids[0];
      if (hoisted_inputs.count(input_id) && steps != 0)
      {
        // The term, not its object: a rotation may write its result over the object it reads.
        os << "\tif lastDecompID != " << input_id << " {\n";
        os << "\t\teval.DecomposeNTT(";
        gen_cipher_var_id_go(input_object_id, os);
        os << ".Level(), params.MaxLevelP(), params.PCount(), ";
        gen_cipher_var_id_go(input_object_id, os);
        os << ".Value[1], ";
        gen_cipher_var_id_go(input_object_id, os);
        os << ".IsNTT, buffDecompQP)\n";
        os << "\t\tlastDecompID = " << input_id << "\n\t}\n";
        os << "\tif ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " == nil { ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " = rlwe.NewCiphertext(params, 1, ";
        gen_cipher_var_id_go(input_object_id, os);
        os << ".Level()) }\n";
        os << "\t_ = eval.AutomorphismHoisted(";
        gen_cipher_var_id_go(input_object_id, os);
        os << ".Level(), ";
        gen_cipher_var_id_go(input_object_id, os);
        os << ", buffDecompQP, params.GaloisElement(" << steps << "), ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
      }
      else
      {
        if (term_object_id == input_object_id)
        {
          os << "\t_ = eval.Rotate(";
          gen_cipher_var_id_go(input_object_id, os);
          os << ", " << steps << ", ";
          gen_cipher_var_id_go(input_object_id, os);
          os << ")\n";
        }
        else
        {
          os << "\tif ";
          gen_cipher_var_id_go(term_object_id, os);
          os << " == nil || ";
          gen_cipher_var_id_go(term_object_id, os);
          os << ".Level() < ";
          gen_cipher_var_id_go(input_object_id, os);
          os << ".Level() {\n\t\t";
          gen_cipher_var_id_go(term_object_id, os);
          os << ", _ = eval.RotateNew(";
          gen_cipher_var_id_go(input_object_id, os);
          os << ", " << steps << ")\n\t} else {\n\t\t_ = eval.Rotate(";
          gen_cipher_var_id_go(input_object_id, os);
          os << ", " << steps << ", ";
          gen_cipher_var_id_go(term_object_id, os);
          os << ")\n\t}\n";
        }
      }
    }
    else if (term->op_code().type() == ir::OpCode::Type::square)
    {
      if (term_object_id == operands_ctxt_objects_ids[0])
      {
        os << "\t_ = eval.MulRelin(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
      }
      else
      {
        os << "\tif ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " == nil || ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ".Level() < ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ".Level() {\n\t\t";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", _ = eval.MulRelinNew(";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ")\n\t} else {\n\t\t_ = eval.MulRelin(";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t}\n";
      }
      os << "\t_ = eval.Rescale(";
      gen_cipher_var_id_go(term_object_id, os);
      os << ", ";
      gen_cipher_var_id_go(term_object_id, os);
      os << ")\n";
    }
    else if (term->op_code().type() == ir::OpCode::Type::rescale)
    {
      if (term_object_id == operands_ctxt_objects_ids[0])
      {
        os << "\t_ = eval.Rescale(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
      }
      else
      {
        os << "\tif ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " == nil {\n\t\t";
        gen_cipher_var_id_go(term_object_id, os);
        os << " = ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ".CopyNew()\n\t\t_ = eval.Rescale(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t} else {\n\t\t_ = eval.Rescale(";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t}\n";
      }
    }
    else if (term->op_code().type() == ir::OpCode::Type::relin)
    {
      if (term_object_id == operands_ctxt_objects_ids[0])
      {
        os << "\t_ = eval.Relinearize(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
      }
      else
      {
        os << "\tif ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " == nil {\n\t\t";
        gen_cipher_var_id_go(term_object_id, os);
        os << " = ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ".CopyNew()\n\t\t_ = eval.Relinearize(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t} else {\n\t\t_ = eval.Relinearize(";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t}\n";
      }
    }
    else if (term->op_code().type() == ir::OpCode::Type::mod_switch)
    {
      // DropLevel
      os << "\teval.DropLevel(";
      gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
      os << ", 1)\n";
      os << "\t";
      gen_cipher_var_id_go(term_object_id, os);
      os << " = ";
      gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
      os << "\n";
    }
    else if (term->op_code().type() == ir::OpCode::Type::SumVec)
    {
      int size = term->op_code().size();
      if (term_object_id != operands_ctxt_objects_ids[0])
      {
        os << "\t";
        gen_cipher_var_id_go(term_object_id, os);
        os << " = ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ".CopyNew()\n";
      }
      int step = size / 2;
      while (step >= 1)
      {
        os << "\t{\n";
        os << "\t\trotated, _ := eval.RotateNew(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", " << step << ")\n";
        os << "\t\t_ = eval.Add(";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", rotated, ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
        os << "\t}\n";
        step /= 2;
      }
    }
    else if (term->op_code().type() == ir::OpCode::Type::bootstrap)
    {
      os << "\t";
      gen_cipher_var_id_go(term_object_id, os);
      os << " = bootstrap(";
      gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
      os << ", params, " << term->id() << ")\n";
    }
    else if (term->op_code().type() == ir::OpCode::Type::negate)
    {
      os << "\t";
      gen_cipher_var_id_go(term_object_id, os);
      // Lattigo v5 has no NegNew. Multiplying by the integer -1 is exact: no level consumed,
      // scale unchanged (ckks Evaluator.Mul), and one new ciphertext at the operand's level.
      os << ", _ = eval.MulNew(";
      gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
      os << ", -1)\n";
    }
    else
    {
      auto op_type = ir::OpType{term->op_code().type(), std::move(operands_types)};
      auto op_it = operation_mapping.find(op_type);
      
      if (op_it == operation_mapping.end())
      {
        continue;
      }
      
      string op_name(op_it->second);
      auto operand0 = term->operands()[0];
      auto operand1 = term->operands()[1];

      if (operand0->type() == ir::Term::Type::cipher && term_object_id == operands_ctxt_objects_ids[0])
      {
        os << "\t_ = eval." << op_name << "(";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        os << ", ";
        if (operand1->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[1], os);
        else
          gen_plain_var_id_go(operand1->id(), os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
        if (op_name == "MulRelin")
        {
          os << "\t_ = eval.Rescale(";
          gen_cipher_var_id_go(term_object_id, os);
          os << ", ";
          gen_cipher_var_id_go(term_object_id, os);
          os << ")\n";
        }
      }
      else if (op_name == "Add" && operand1->type() == ir::Term::Type::cipher &&
               term_object_id == operands_ctxt_objects_ids[1])
      {
        os << "\t_ = eval.Add(";
        if (operand0->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        else
          gen_plain_var_id_go(operand0->id(), os);
        os << ", ";
        gen_cipher_var_id_go(operands_ctxt_objects_ids[1], os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n";
      }
      else
      {
        os << "\tif ";
        gen_cipher_var_id_go(term_object_id, os);
        os << " == nil";
        if (operand0->type() == ir::Term::Type::cipher)
        {
          os << " || ";
          gen_cipher_var_id_go(term_object_id, os);
          os << ".Level() < ";
          gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
          os << ".Level()";
        }
        os << " {\n\t\t";
        gen_cipher_var_id_go(term_object_id, os);
        os << ", _ = eval." << op_name << "New(";
        if (operand0->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        else
          gen_plain_var_id_go(operand0->id(), os);
        os << ", ";
        if (operand1->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[1], os);
        else
          gen_plain_var_id_go(operand1->id(), os);
        os << ")\n\t} else {\n\t\t_ = eval." << op_name << "(";
        if (operand0->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[0], os);
        else
          gen_plain_var_id_go(operand0->id(), os);
        os << ", ";
        if (operand1->type() == ir::Term::Type::cipher)
          gen_cipher_var_id_go(operands_ctxt_objects_ids[1], os);
        else
          gen_plain_var_id_go(operand1->id(), os);
        os << ", ";
        gen_cipher_var_id_go(term_object_id, os);
        os << ")\n\t}\n";
        if (op_name == "MulRelin")
        {
          os << "\t_ = eval.Rescale(";
          gen_cipher_var_id_go(term_object_id, os);
          os << ", ";
          gen_cipher_var_id_go(term_object_id, os);
          os << ")\n";
        }
      }
    }
  }
}

void gen_output_terms_go(
  const ir::OutputTermsInfo &output_terms_info,
  ostream &os,
  const TermsCtxtObjectsInfo &terms_ctxt_objects_info)
{
  os << "\n\t// Store outputs\n";
  
  for (const auto &output_info : output_terms_info)
  {
    auto term = output_info.first;
    
    if (term->type() == ir::Term::Type::cipher)
    {
      auto ctxt_object_id = terms_ctxt_objects_info.at(term->id()).id_;
      
      for (const auto &label : output_info.second.labels_)
      {
        os << "\tencryptedOutputs[\"" << label << "\"] = ";
        gen_cipher_var_id_go(ctxt_object_id, os);
        os << "\n";
      }
    }
    else
    {
      for (const auto &label : output_info.second.labels_)
      {
        os << "\tencodedOutputs[\"" << label << "\"] = ";
        gen_plain_var_id_go(term->id(), os);
        os << "\n";
      }
    }
  }
}

void gen_rotation_steps_getter_go(
  const string &func_name,
  const unordered_set<int> &steps,
  ostream &os)
{
  os << "func getRotationSteps() []int {\n";
  os << "\treturn []int{";
  
  bool first = true;
  for (int step : steps)
  {
    if (!first) os << ", ";
    os << step;
    first = false;
  }
  
  os << "}\n";
  os << "}\n";
}

void gen_main_go(
  const string &func_name,
  const unordered_set<int> &rotation_steps,
  ostream &os,
  const shared_ptr<ir::Func> &func,
  const ckks::CKKSParams* ckks_params,
  const set<string> &cipher_input_labels,
  size_t bootstrap_count)
{
  // Use provided params or create defaults
  ckks::CKKSParams params;
  if (ckks_params) {
    params = *ckks_params;
  } else {
    // Default params for depth ~7
    params = ckks::CKKSParamSelector::default_params(7);
  }

  os << R"(
func getCurrentRSS() uint64 {
	if data, err := os.ReadFile("/proc/self/statm"); err == nil {
		fields := strings.Fields(string(data))
		if len(fields) >= 2 {
			if resident, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				return resident * uint64(os.Getpagesize())
			}
		}
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return m.Sys
}

type RamMemSampler struct {
	running  atomic.Bool
	peakUsed atomic.Uint64
	done     chan struct{}
}

func newRamMemSampler() *RamMemSampler {
	return &RamMemSampler{
		done: make(chan struct{}),
	}
}

func (s *RamMemSampler) Start() {
	s.peakUsed.Store(0)
	s.running.Store(true)
	go func() {
		defer close(s.done)
		for s.running.Load() {
			used := getCurrentRSS()
			for {
				prev := s.peakUsed.Load()
				if used <= prev {
					break
				}
				if s.peakUsed.CompareAndSwap(prev, used) {
					break
				}
			}
			time.Sleep(100 * time.Microsecond)
		}
	}()
}

func (s *RamMemSampler) Stop() {
	s.running.Store(false)
	<-s.done
}
)";

  os << "\nfunc main() {\n";
  // With the default GOGC=100, Go lets garbage pile up to about the size of the live data before
  // collecting, so the peak RSS depends on when the collections happen. GOGC=1 collects as soon as
  // the heap is 1% above the live data, so the peak RSS follows the live data. It holds for the whole
  // program: setup (keys, weight encoding) and the circuit (dead buffers, rotation temporaries) both
  // leave garbage.
  os << "\tdebug.SetGCPercent(1)\n";
  os << "\tsampler := newRamMemSampler()\n";
  os << "\tsampler.Start()\n\n";
  os << "\t// CKKS Parameters (generated from CKKSParamSelector)\n";
  os << "\t// LogN=" << params.log_n << " (n=" << params.poly_modulus_degree() << ", slots=" << params.slot_count() << ")\n";
  os << "\t// MaxLevel=" << params.max_level() << ", LogScale=" << params.log_scale << "\n";
  os << "\tparams, err := hefloat.NewParametersFromLiteral(hefloat.ParametersLiteral{\n";
  os << "\t\tLogN:            " << params.log_n << ",\n";
  
  // Generate LogQ array
  os << "\t\tLogQ:            []int{";
  for (size_t i = 0; i < params.log_q.size(); ++i) {
    if (i > 0) os << ", ";
    os << params.log_q[i];
  }
  os << "},\n";
  
  // Generate LogP array
  os << "\t\tLogP:            []int{";
  for (size_t i = 0; i < params.log_p.size(); ++i) {
    if (i > 0) os << ", ";
    os << (ckks_params ? params.log_p[i] : std::max(50, params.log_p[i]));
  }
  os << "},\n";
  
  os << "\t\tLogDefaultScale: " << params.log_scale << ",\n";
  
  if (params.ring_type == ckks::RingType::ConjugateInvariant)
  {
    os << "\t\tRingType:        ring.ConjugateInvariant,\n";
  }
  else if (params.enable_bootstrap)
  {
    os << "\t\tRingType:        ring.Standard,\n";
  }

  if (params.hamming_weight > 0 && (params.enable_bootstrap || params.hamming_weight == 8192))
  {
    os << "\t\tXs:              ring.Ternary{H: " << params.hamming_weight << "},\n";
  }
  
  os << "\t})\n";
  os << "\tif err != nil {\n";
  os << "\t\tpanic(err)\n";
  os << "\t}\n\n";
  
  os << R"(	// Key Generation
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	pk := kgen.GenPublicKeyNew(sk)
	rlk := kgen.GenRelinearizationKeyNew(sk)

	// Galois keys for rotations
	rotations := getRotationSteps()
	galoisElements := make([]uint64, len(rotations))
	for i, r := range rotations {
		galoisElements[i] = params.GaloisElement(r)
	}

	galoisKeysStart := time.Now()
	gks := kgen.GenGaloisKeysNew(galoisElements, sk)
	keys_elapsed := float64(time.Since(galoisKeysStart).Microseconds()) / 1000.0

	var galois_keys_total_size int
	for _, gk := range gks {
		galois_keys_total_size += gk.BinarySize() // same value as len(MarshalBinary()), without copying the key
	}
	fmt.Printf("rotation_keys_size_(MB): %f\n", float64(galois_keys_total_size)/(1024.0*1024.0))

	evk := rlwe.NewMemEvaluationKeySet(rlk, gks...)

	// Encoder, Encryptor, Decryptor, Evaluator
	encoder := hefloat.NewEncoder(params)
	enc := rlwe.NewEncryptor(params, pk)
	dec := rlwe.NewDecryptor(params, sk)
	eval := hefloat.NewEvaluator(params, evk)
)";

  // Add bootstrapper if enabled (Orion-compatible configuration)
  if (params.enable_bootstrap)
  {
    os << "\n\t// Bootstrapper setup (Orion-compatible full configuration)\n";
    os << "\t// This configuration matches Orion's bootstrapping parameters\n";
    os << "\tbtpParamsLit := bootstrapping.ParametersLiteral{\n";
    os << "\t\tLogN: utils.Pointy(params.LogN()),\n";
    
    // LogP for bootstrapping
    os << "\t\tLogP: []int{";
    for (size_t i = 0; i < params.log_p_boot.size(); ++i) {
      if (i > 0) os << ", ";
      os << params.log_p_boot[i];
    }
    os << "},\n";
    
    // Secret key distribution (Hamming weight) - CRITICAL for bootstrap to work
    os << "\t\tXs: ring.Ternary{H: " << params.hamming_weight << "},\n";
    
    // LogSlots - number of slots to bootstrap
    int log_slots = params.effective_log_slots();
    os << "\t\tLogSlots: utils.Pointy(" << log_slots << "),\n";
    
    os << "\t}\n";
    
    os << "\tbtpParams, err := bootstrapping.NewParametersFromLiteral(params, btpParamsLit)\n";
    os << "\tif err != nil {\n";
    os << "\t\tpanic(fmt.Errorf(\"bootstrap params error: %v\", err))\n";
    os << "\t}\n";
    
    os << "\n\t// Generate bootstrap evaluation keys\n";
    os << "\tfmt.Println(\"Generating bootstrap keys (this may take a moment)...\")\n";
    os << "\tbtpKeys, _, err := btpParams.GenEvaluationKeys(sk)\n";
    os << "\tif err != nil {\n";
    os << "\t\tpanic(fmt.Errorf(\"bootstrap keygen error: %v\", err))\n";
    os << "\t}\n";
    
    os << "\n\t// Create bootstrapper evaluator (global variable)\n";
    os << "\tbootstrapper, err = bootstrapping.NewEvaluator(btpParams, btpKeys)\n";
    os << "\tif err != nil {\n";
    os << "\t\tpanic(fmt.Errorf(\"bootstrap evaluator error: %v\", err))\n";
    os << "\t}\n";
    os << "\tfmt.Println(\"Bootstrap keys generated successfully!\")\n";
  }
  
  os << R"(
	// Deterministic inputs and timing setup.
	repetitions := flag.Int("repetitions", 1, "number of encrypted inference repetitions")
	flag.Parse()
	if *repetitions < 1 { panic("repetitions must be positive") }
	encryptedInputs := make(map[string]*rlwe.Ciphertext)
	encodedInputs := make(map[string]*rlwe.Plaintext)
	encryptedOutputs := make(map[string]*rlwe.Ciphertext)
	encodedOutputs := make(map[string]*rlwe.Plaintext)
)";

  // Generate encrypted inputs for each unique cipher input label
  os << "\tvalues := make([]float64, params.MaxSlots())\n";
  if (network_file.empty())
    os << "\tfor i := range values { values[i] = float64((i % 17) + 1) / 17.0 }\n";
  else
    os << "\timage, networkOutputs := readNetwork()\n\tcopy(values, image)\n";
  for (const auto &label : cipher_input_labels)
  {
    os << "\t{\n";
    os << "\t\tpt := hefloat.NewPlaintext(params, params.MaxLevel())\n";
    os << "\t\tif err := encoder.Encode(values, pt); err != nil { panic(err) }\n";
    os << "\t\tct, err := enc.EncryptNew(pt)\n";
    os << "\t\tif err != nil { panic(err) }\n";
    os << "\t\tencryptedInputs[\"" << label << "\"] = ct\n";
    os << "\t}\n";
  }

  // Generate encoded plaintext inputs for each unique plain input label
  std::set<std::string> plain_input_labels;
  for (const auto &input_info : func->data_flow().inputs_info())
  {
    if (input_info.first->type() == ir::Term::Type::plain)
      plain_input_labels.insert(input_info.second.label_);
  }
  for (const auto &label : plain_input_labels)
  {
    os << "\t{\n";
    os << "\t\tpt := hefloat.NewPlaintext(params, params.MaxLevel())\n";
    os << "\t\tif err := encoder.Encode(values, pt); err != nil { panic(err) }\n";
    os << "\t\tencodedInputs[\"" << label << "\"] = pt\n";
    os << "\t}\n";
  }

  os << R"(
	encryptReps := 0
	encryptBenchStart := time.Now()
	for time.Since(encryptBenchStart) < 2*time.Millisecond || encryptReps < *repetitions {
		for range encryptedInputs {
			pt := hefloat.NewPlaintext(params, params.MaxLevel())
			_ = encoder.Encode(values, pt)
			_, _ = enc.EncryptNew(pt)
		}
		encryptReps++
	}
	encryptMillis := 0.0
	if encryptReps > 0 {
		encryptMillis = (float64(time.Since(encryptBenchStart).Nanoseconds()) / 1e6) / float64(encryptReps)
	}
	precisionChecked := false
)";
  os << R"(
	init_constants(params, encoder)
	// Experiment switch: CHEHAB_GC_CIRCUIT=<percent> runs the timed circuit with that GC setting
	// (100 = Go's default) instead of GOGC=1, to measure what forcing the GC costs in execution time.
	if v, err := strconv.Atoi(os.Getenv("CHEHAB_GC_CIRCUIT")); err == nil {
		debug.SetGCPercent(v)
	}
	computeStart := time.Now()
	for i := 0; i < *repetitions; i++ {
	)";
  os << "\t\t" << func_name;
  os << R"((encryptedInputs, encodedInputs, encryptedOutputs, encodedOutputs, encoder, enc, eval, params)
	}
  elapsed := float64(time.Since(computeStart).Nanoseconds()) / 1e6
  computeMillis := elapsed / float64(*repetitions)

	// The peak RAM covers key generation, setup and the encrypted inference; the plain
	// reference and the decryption checks below are not part of it.
	sampler.Stop()
	peakRAMBytes := sampler.peakUsed.Load()
)";
  ostringstream reference_funcs;
  if (!network_file.empty())
  {
    os << "\texpectedOutputs := make(map[string][]float64)\n";
    for (const auto &output : func->data_flow().outputs_info())
      for (const auto &label : output.second.labels_)
        os << "\texpectedOutputs[\"" << label << "\"] = networkOutputs\n";
    os << "\tprecisionChecked = true\n";
  }
  else if (can_generate_primitive_reference(func))
  {
    gen_primitive_reference_go(func, os, reference_funcs);
    os << "\tprecisionChecked = true\n";
  }
  else
  {
    os << "\texpectedOutputs := make(map[string][]float64)\n";
  }
  os << R"(
	maxAbsError := 0.0
	for name, ct := range encryptedOutputs {
		pt := dec.DecryptNew(ct)
		values := make([]float64, params.MaxSlots())
		if err := encoder.Decode(pt, values); err != nil { panic(err) }
		if precisionChecked {
			for i, expected := range expectedOutputs[name] {
				maxAbsError = math.Max(maxAbsError, math.Abs(values[i]-expected))
			}
		}
		fmt.Printf("%s: [%.4f, %.4f, %.4f, ...]\n", name, values[0], values[1], values[2])
)";
  if (!network_file.empty())
    os << R"(		class := func(v []float64) (at int) {
			for i := range v { if v[i] > v[at] { at = i } }
			return
		}
		out := values[:len(networkOutputs)]
		fmt.Printf("program : %.4f\nexpected: %.4f\n", out, networkOutputs)
		fmt.Printf("NETWORK_CHECK {\"max_abs_error\":%.6g,\"precision_bits\":%.2f,\"class\":%d,\"expected_class\":%d}\n",
			maxAbsError, -math.Log2(maxAbsError), class(out), class(networkOutputs))
)";
  os << R"(	}
	decryptReps := 0
	decryptStart := time.Now()
	for time.Since(decryptStart) < 2*time.Millisecond || decryptReps < *repetitions {
		for _, ct := range encryptedOutputs {
			pt := dec.DecryptNew(ct)
			vals := make([]float64, params.MaxSlots())
			_ = encoder.Decode(pt, vals)
		}
		decryptReps++
	}
	decryptMillis := 0.0
	if decryptReps > 0 {
		decryptMillis = (float64(time.Since(decryptStart).Nanoseconds()) / 1e6) / float64(decryptReps)
	}
	levelsEnd := -1
	for _, ct := range encryptedOutputs { levelsEnd = ct.Level(); break }
	maxAbsErrorJSON := "null"
	if precisionChecked { maxAbsErrorJSON = fmt.Sprintf("%.12g", maxAbsError) }
	fmt.Printf("BENCHMARK_METRICS {\"repetitions\":%d,\"encrypt_ms\":%.3f,\"compute_ms\":%.3f,\"decrypt_ms\":%.3f,\"galois_keys\":%d,\"bootstrap_count\":)"
     << bootstrap_count
     << R"(,\"level_start\":%d,\"level_end\":%d,\"max_abs_error\":%s,\"precision_checked\":%t}\n",
		*repetitions, encryptMillis, computeMillis, decryptMillis, len(galoisElements), params.MaxLevel(), levelsEnd, maxAbsErrorJSON, precisionChecked)
	_ = encodedOutputs
	fmt.Printf("circuit_execution_time_(ms): %f\n", elapsed)
	fmt.Printf("galois_keys_generation_time_(ms): %f\n", keys_elapsed)
	fmt.Printf("total_execution_time_(ms): %f\n", elapsed+keys_elapsed)
	fmt.Println("CKKS computation completed!")

	fmt.Printf("peak_ram_memory_(MB): %f\n", float64(peakRAMBytes)/(1024.0*1024.0))
}
)";
  os << "\n" << reference_funcs.str();
}

} // namespace fheco::code_gen::lattigo
