#pragma once

#include "fheco/ir/common.hpp"
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace fheco::code_gen
{
// A CKKS constant's values: its real values (float_val_); val_ holds them rounded to integers (a weight
// of 0.01 becomes 1). A constant without real values has only integer ones.
std::vector<double> real_values(const ir::ConstInfo &info);

// Writes the values of the non-scalar constants to `path`: the count K, then K + 1 offsets (uint64) into
// the (slot uint32, value double) pairs of their nonzero slots, then the slots, then the values. Returns
// the entry (0 .. K - 1) of each constant written, by term id. A network's constants are too many to
// compile into its program: the program reads them from this file when it runs.
std::unordered_map<std::size_t, std::size_t> write_constants_file(
  const ir::ConstTermsValues &constants, const std::string &path);
} // namespace fheco::code_gen
