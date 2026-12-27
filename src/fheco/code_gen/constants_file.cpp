#include "fheco/code_gen/constants_file.hpp"
#include "fheco/ir/term.hpp"
#include <cstdint>
#include <fstream>
#include <stdexcept>

using namespace std;

namespace fheco::code_gen
{
vector<double> real_values(const ir::ConstInfo &info)
{
  if (!info.float_val_.empty())
    return info.float_val_;
  return vector<double>(info.val_.begin(), info.val_.end());
}

unordered_map<size_t, size_t> write_constants_file(const ir::ConstTermsValues &constants, const string &path)
{
  unordered_map<size_t, size_t> entry;
  vector<uint64_t> start{0};
  vector<uint32_t> slots;
  vector<double> values;
  for (const auto &[term, info] : constants)
  {
    if (info.is_scalar_)
      continue;
    entry.emplace(term->id(), start.size() - 1);
    const auto vals = real_values(info);
    for (size_t i = 0; i < vals.size(); ++i)
      if (vals[i] != 0.0)
      {
        slots.push_back(static_cast<uint32_t>(i));
        values.push_back(vals[i]);
      }
    start.push_back(slots.size());
  }
  ofstream f(path, ios::binary);
  if (!f)
    throw runtime_error("cannot create " + path);
  uint64_t count = start.size() - 1;
  f.write(reinterpret_cast<const char *>(&count), sizeof count);
  f.write(reinterpret_cast<const char *>(start.data()), start.size() * sizeof(uint64_t));
  f.write(reinterpret_cast<const char *>(slots.data()), slots.size() * sizeof(uint32_t));
  f.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(double));
  if (!f)
    throw runtime_error("cannot write " + path);
  return entry;
}
} // namespace fheco::code_gen
