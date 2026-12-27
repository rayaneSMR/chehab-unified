#pragma once

#include "fheco/ckks/ckks_params.hpp"
#include "fheco/ir/func.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace fheco::code_gen
{
/**
 * Writes the program the code generator actually emits as a JSON file, one entry per term,
 * so that its peak memory can be analysed offline.
 *
 * The export is taken inside code generation, after every pass that changes the program
 * (scale management, rotation key reduction, prepare_code_gen). The ciphertext buffer each
 * term is written into is recorded by the generator's own allocator as it runs, so the file
 * describes the buffers of the generated program, not a re-implementation of the allocator.
 *
 * Disabled unless a path is set (empty path = disabled).
 */
class ProgramExport
{
public:
  static void set_path(std::string path) { path_ = std::move(path); }

  // Also write the constants' non-zero values, as float32 in the order of their "support" runs, to
  // <path>.values; each constant then gives "values_at", its first float's index in that file.
  static void set_values(bool on) { values_ = on; }

  static bool enabled() { return !path_.empty(); }

  // Called by the generator's allocator: the result of term_id is written into the buffer of object_id.
  static void record_object(std::size_t term_id, std::size_t object_id);

  // Called by the generator: input_id is rotated several times with hoisting (one shared decomposition buffer).
  static void record_hoisted(std::size_t input_id);

  // Writes the file and clears what was recorded. backend: "lattigo" or "heongpu".
  static void write(
    const std::shared_ptr<ir::Func> &func, const std::string &backend, const ckks::CKKSParams *ckks_params,
    const std::unordered_set<int> &rotation_steps);

private:
  static std::string path_;
  static bool values_;
  static std::unordered_map<std::size_t, std::size_t> objects_;
  static std::unordered_set<std::size_t> hoisted_;
};
} // namespace fheco::code_gen
