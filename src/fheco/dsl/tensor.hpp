#pragma once

#include "fheco/dsl/ciphertext.hpp"
#include "fheco/dsl/compiler.hpp"
#include "fheco/dsl/ops_overloads.hpp"

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fheco
{
enum class PackingLayout
{
  ROW_MAJOR,
  INTERLEAVED_HWC,
  MULTIPLEXED,
};

// The slot of value (ch, row, col) under multiplexed packing with gap g (Lee et al. 2022, "Low-complexity deep
// convolutional neural networks on fully homomorphic encryption using multiplexed parallel convolutions"):
// neighbouring pixels of a channel are g slots apart and g * g channels fill the slots between them. Gap 1 is
// row-major. A layer of stride s multiplies the gap by s, so that it moves values by few distinct rotations.
// A tensor with more of these slots than a ciphertext has takes several: value slot i is slot i mod S of
// ciphertext i / S, S the slots of a ciphertext.
inline std::size_t multiplexed_slot(
  std::size_t height, std::size_t width, std::size_t gap, std::size_t ch, std::size_t row, std::size_t col)
{
  const std::size_t in_block = ch % (gap * gap);
  return (ch / (gap * gap) * height * gap + row * gap + in_block / gap) * width * gap + col * gap + in_block % gap;
}

struct TensorShape
{
  std::size_t channels = 1;
  std::size_t height = 1;
  std::size_t width = 1;

  TensorShape(std::size_t c = 1, std::size_t h = 1, std::size_t w = 1)
    : channels(c), height(h), width(w)
  {
    validate();
  }

  void validate() const
  {
    if (channels == 0 || height == 0 || width == 0)
      throw std::invalid_argument("Tensor dimensions (channels, height, width) must all be > 0");
    if (height > std::numeric_limits<std::size_t>::max() / channels)
      throw std::overflow_error("Integer overflow in TensorShape::numel (channels * height)");
    const std::size_t ch = channels * height;
    if (width > std::numeric_limits<std::size_t>::max() / ch)
      throw std::overflow_error("Integer overflow in TensorShape::numel (channels * height * width)");
  }

  std::size_t numel() const { return channels * height * width; }
};

class Tensor
{
public:
  // Slots the packing spreads the values over, empty ones between them included.
  static std::size_t extent(const TensorShape &shape, std::size_t gap)
  {
    if (gap <= 1) return shape.numel();
    const std::size_t block = gap * gap;
    return (shape.channels + block - 1) / block * block * shape.height * shape.width;
  }

  explicit Tensor(const std::string &label, TensorShape shape,
                  PackingLayout layout = PackingLayout::ROW_MAJOR)
    : shape_(shape), layout_(layout)
  {
    cts_.emplace_back(label, std::vector<std::size_t>{Compiler::active_func()->slot_count()});
    validate_simd_capacity();
  }

  Tensor(Ciphertext ct, TensorShape shape, PackingLayout layout = PackingLayout::ROW_MAJOR, std::size_t gap = 1)
    : Tensor(std::vector<Ciphertext>{std::move(ct)}, shape, layout, gap)
  {
  }

  Tensor(std::vector<Ciphertext> cts, TensorShape shape, PackingLayout layout, std::size_t gap)
    : cts_(std::move(cts)), shape_(shape), layout_(layout), gap_(gap)
  {
    validate_simd_capacity();
  }

  const std::vector<Ciphertext> &ciphertexts() const { return cts_; }
  // The ciphertext of a tensor that has one.
  Ciphertext &ciphertext() { return const_cast<Ciphertext &>(static_cast<const Tensor &>(*this).ciphertext()); }
  const Ciphertext &ciphertext() const
  {
    if (cts_.size() != 1) throw std::logic_error("Tensor: a single ciphertext is asked of a tensor that has several");
    return cts_.front();
  }
  const TensorShape &shape() const { return shape_; }
  PackingLayout layout() const { return layout_; }
  // MULTIPLEXED: the gap; 0 when the layer that made the tensor does not say (from_conv2d and from_pool).
  std::size_t gap() const { return gap_; }
  std::size_t id() const { return ciphertext().id(); }
  const Tensor &set_output(const std::string &label) const { ciphertext().set_output(label); return *this; }

  // Over all the ciphertexts: the value is in ciphertext index / S, slot index mod S.
  std::size_t slot_index(std::size_t ch, std::size_t row, std::size_t col) const
  {
    if (ch >= shape_.channels || row >= shape_.height || col >= shape_.width)
      throw std::out_of_range("Tensor slot index out of bounds");
    if (layout_ == PackingLayout::ROW_MAJOR)
      return (ch * shape_.height + row) * shape_.width + col;
    if (layout_ == PackingLayout::MULTIPLEXED)
    {
      if (gap_ == 0) throw std::logic_error("Tensor slot index: unknown gap");
      return multiplexed_slot(shape_.height, shape_.width, gap_, ch, row, col);
    }
    return (row * shape_.width + col) * shape_.channels + ch;
  }

private:
  void validate_simd_capacity() const
  {
    shape_.validate();
    const std::size_t slots = Compiler::active_func()->slot_count();
    if (extent(shape_, gap_) > slots * cts_.size())
      throw std::invalid_argument("Tensor numel exceeds available FHE SIMD slot capacity");
  }

  std::vector<Ciphertext> cts_;
  TensorShape shape_;
  PackingLayout layout_;
  std::size_t gap_ = 1;
};

// Opens a layer of the active function for as long as it lives: the terms a layer function inserts
// belong to that layer (see ir::Func::begin_layer).
class LayerScope
{
public:
  explicit LayerScope(ir::Func::LayerKind kind, std::size_t outputs = 1) : func_{Compiler::active_func()}
  {
    func_->begin_layer(kind, static_cast<int>(outputs));
  }

  ~LayerScope() { func_->end_layer(); }

  LayerScope(const LayerScope &) = delete;

  LayerScope &operator=(const LayerScope &) = delete;

private:
  std::shared_ptr<ir::Func> func_;
};

// f(k-th ciphertext of the result) for each of the ciphertexts.
template <typename F>
std::vector<Ciphertext> each_ciphertext(std::size_t count, F f)
{
  std::vector<Ciphertext> result;
  for (std::size_t k = 0; k < count; ++k) result.push_back(f(k));
  return result;
}

inline Tensor operator+(const Tensor &lhs, const Tensor &rhs)
{
  if (lhs.shape().numel() != rhs.shape().numel())
    throw std::invalid_argument("Tensor dimensions must match for addition");
  if (lhs.gap() != rhs.gap()) throw std::invalid_argument("Tensor gaps must match for addition");
  const std::size_t count = lhs.ciphertexts().size();
  LayerScope layer(ir::Func::LayerKind::add, count);
  return Tensor(each_ciphertext(count, [&](std::size_t k) { return lhs.ciphertexts()[k] + rhs.ciphertexts().at(k); }),
                lhs.shape(), lhs.layout(), lhs.gap());
}

inline Tensor operator-(const Tensor &lhs, const Tensor &rhs)
{
  if (lhs.shape().numel() != rhs.shape().numel())
    throw std::invalid_argument("Tensor dimensions must match for subtraction");
  if (lhs.gap() != rhs.gap()) throw std::invalid_argument("Tensor gaps must match for subtraction");
  const std::size_t count = lhs.ciphertexts().size();
  LayerScope layer(ir::Func::LayerKind::add, count);
  return Tensor(each_ciphertext(count, [&](std::size_t k) { return lhs.ciphertexts()[k] - rhs.ciphertexts().at(k); }),
                lhs.shape(), lhs.layout(), lhs.gap());
}
} // namespace fheco
