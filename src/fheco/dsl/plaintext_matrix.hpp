#pragma once

#include "fheco/dsl/tensor.hpp"

#include <unordered_map>
#include <vector>

namespace fheco
{
class PlaintextMatrix
{
public:
  // Diagonal d holds, at each output slot, the weight of the input slot d after it.
  using Diagonals = std::unordered_map<int, std::vector<double>>;

  struct Conv2dParams
  {
    int image_height;
    int image_width;
    int kernel_size;
    int stride = 1;
    int padding = 0;
    int channels_in = 1;
    int channels_out = 1;
    PackingLayout layout = PackingLayout::ROW_MAJOR;
    int groups = 1;  // from_conv2d_multiplexed: an output channel reads the input channels of its group only
  };

  struct PoolParams
  {
    int input_height;
    int input_width;
    int kernel_size;
    int stride = 0;
    int channels = 1;
    PackingLayout layout = PackingLayout::ROW_MAJOR;
  };

  PlaintextMatrix(Diagonals diagonals,
                  int total_slots, TensorShape output_shape,
                  PackingLayout layout = PackingLayout::ROW_MAJOR,
                  int fold_count = 0, int output_gap = 1)
    : blocks_(1), total_slots_(total_slots),
      output_shape_(output_shape), layout_(layout), fold_count_(fold_count),
      output_gap_(output_gap) { blocks_[0].push_back(std::move(diagonals)); }

  PlaintextMatrix(std::vector<std::vector<Diagonals>> blocks,
                  int total_slots, TensorShape output_shape,
                  PackingLayout layout, int fold_count, int output_gap)
    : blocks_(std::move(blocks)), total_slots_(total_slots),
      output_shape_(output_shape), layout_(layout), fold_count_(fold_count),
      output_gap_(output_gap) {}

  struct MultiplexParams
  {
    int channels;
    int height;
    int width;
    int stride;

    MultiplexParams(int c = 0, int h = 0, int w = 0, int s = 1) : channels(c), height(h), width(w), stride(s) {}
  };

  static PlaintextMatrix from_conv2d(const std::vector<std::vector<double>> &kernel,
                                     Conv2dParams params, int total_slots,
                                     bool is_last_layer = true);
  static PlaintextMatrix from_conv2d(
    const std::vector<std::vector<std::vector<std::vector<double>>>> &kernel,
    Conv2dParams params, int total_slots,
    bool is_last_layer = true);
  static PlaintextMatrix from_pool(PoolParams params, int total_slots);
  static PlaintextMatrix from_dense(const std::vector<std::vector<double>> &weights,
                                    int total_slots,
                                    PackingLayout layout = PackingLayout::ROW_MAJOR,
                                    bool is_last_layer = true);
  static PlaintextMatrix from_dense(const std::vector<std::vector<double>> &weights,
                                    int total_slots,
                                    PackingLayout layout,
                                    bool is_last_layer,
                                    MultiplexParams mpx);

  // The same layers on a multiplexed input of gap `gap_in` (multiplexed_slot), any padding; the output's gap is
  // gap_in * stride. Input and output may take several ciphertexts. from_dense with MultiplexParams{C, H, W, gap} reads such a tensor.
  static PlaintextMatrix from_conv2d_multiplexed(
    const std::vector<std::vector<std::vector<std::vector<double>>>> &kernel,
    const Conv2dParams &params, int gap_in, int total_slots, bool is_last_layer = true);
  static PlaintextMatrix from_pool_multiplexed(
    const PoolParams &params, int gap_in, int total_slots, bool is_last_layer = true);

  // blocks()[i][j]: what ciphertext i of the output takes from ciphertext j of the input.
  const std::vector<std::vector<Diagonals>> &blocks() const { return blocks_; }
  const Diagonals &diagonals() const { return blocks_.at(0).at(0); }
  int non_zero_diagonal_count() const
  {
    std::size_t count = 0;
    for (const auto &row : blocks_)
      for (const auto &block : row) count += block.size();
    return static_cast<int>(count);
  }
  int total_slots() const { return total_slots_; }
  const TensorShape &output_shape() const { return output_shape_; }
  PackingLayout layout() const { return layout_; }
  int fold_count() const { return fold_count_; }
  int output_gap() const { return output_gap_; }

  // Without folding, a layer has one diagonal per distance between an input slot and an output slot. With one
  // baby step per diagonal as well (a BSGS base of all the slots), it is the plain form of a matrix-vector
  // product, the sum of rot(x, d) * diagonal d, whose rotations are left to the optimizer to share.
  static inline void disable_folding() { folding_enabled_ = false; }
  static inline bool folding_enabled() { return folding_enabled_; }

private:
  static inline bool folding_enabled_ = true;
  std::vector<std::vector<Diagonals>> blocks_;
  int total_slots_;
  TensorShape output_shape_;
  PackingLayout layout_;
  int fold_count_;
  int output_gap_;
};
} // namespace fheco
