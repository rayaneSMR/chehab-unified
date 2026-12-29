#include "fheco/fheco.hpp"
#include "fheco/ckks/ckks_params.hpp"
#include "fheco/code_gen/program_export.hpp"
#include "fheco/code_gen/gen_func_heongpu.hpp"
#include "fheco/code_gen/gen_func_lattigo.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using namespace fheco;

namespace
{
constexpr int kDefaultSlots = 256;

vector<vector<double>> kernel3()
{
  return {{-1.0, -1.0, -1.0}, {-1.0, 8.0, -1.0}, {-1.0, -1.0, -1.0}};
}

vector<vector<double>> dense_weights(int outputs, int inputs)
{
  const double scale = 1.0 / static_cast<double>(inputs);
  vector<vector<double>> weights(outputs, vector<double>(inputs));
  for (int output = 0; output < outputs; ++output)
    for (int input = 0; input < inputs; ++input)
      weights[output][input] = static_cast<double>((output + input) % 3 - 1) * scale;
  return weights;
}

vector<vector<vector<vector<double>>>> conv_weights(int output_channels, int input_channels, int kernel_size)
{
  return vector<vector<vector<vector<double>>>>(
    output_channels, vector<vector<vector<double>>>(
      input_channels, vector<vector<double>>(kernel_size, vector<double>(kernel_size, 0.05))));
}


void build_conv2d(int slots)
{
  Tensor image("image", TensorShape{1, 16, 16});
  PlaintextMatrix::Conv2dParams params{16, 16, 3};
  params.layout = PackingLayout::MULTIPLEXED;
  matmul(image, PlaintextMatrix::from_conv2d(kernel3(), params, slots)).set_output("conv_output");
}

void build_full_dnn(int slots)
{
  Tensor image("image", TensorShape{1, 16, 16});
  PlaintextMatrix::Conv2dParams conv1{16, 16, 3};
  conv1.layout = PackingLayout::MULTIPLEXED;
  Tensor layer1 = poly_activate(matmul(image, PlaintextMatrix::from_conv2d(kernel3(), conv1, slots, false)), {0, 0, 1});
  PlaintextMatrix::PoolParams pool{14, 14, 2, 2};
  Tensor layer2 = matmul(layer1, PlaintextMatrix::from_pool(pool, slots));
  PlaintextMatrix::Conv2dParams conv2{7, 7, 3};
  conv2.layout = PackingLayout::MULTIPLEXED;
  Tensor layer3 = poly_activate(matmul(layer2, PlaintextMatrix::from_conv2d(kernel3(), conv2, slots, false)), {0, 0, 1});
  matmul(layer3, PlaintextMatrix::from_dense(dense_weights(10, 25), slots)).set_output("classification");
}

void build_cryptonets(int slots)
{
  Tensor image("image", TensorShape{1, 16, 16}, PackingLayout::INTERLEAVED_HWC);
  PlaintextMatrix::Conv2dParams conv1{16, 16, 3, 2, 0, 1, 3, PackingLayout::INTERLEAVED_HWC};
  Tensor layer1 = poly_activate(matmul(image, PlaintextMatrix::from_conv2d(conv_weights(3, 1, 3), conv1, slots)), {0, 0, 1});
  PlaintextMatrix::PoolParams pool{7, 7, 2, 2, 3, PackingLayout::INTERLEAVED_HWC};
  Tensor layer2 = matmul(layer1, PlaintextMatrix::from_pool(pool, slots));
  PlaintextMatrix::Conv2dParams conv2{3, 3, 3, 1, 0, 3, 4, PackingLayout::INTERLEAVED_HWC};
  Tensor layer3 = poly_activate(matmul(layer2, PlaintextMatrix::from_conv2d(conv_weights(4, 3, 3), conv2, slots)), {0, 0, 1});
  matmul(layer3, PlaintextMatrix::from_dense(dense_weights(10, 4), slots, PackingLayout::INTERLEAVED_HWC)).set_output("classification");
}



//LoLA: Low-Latency CryptoNet from Figure 3 of https://arxiv.org/pdf/1812.10659

void build_lola(int slots)
{
  Tensor image("image", TensorShape{1, 28, 28});
  PlaintextMatrix::Conv2dParams conv1_params{28, 28, 2, 2, 0, 1, 5, PackingLayout::MULTIPLEXED};
  Tensor conv1 = matmul(image, PlaintextMatrix::from_conv2d(conv_weights(5, 1, 2), conv1_params, slots, false));
  Tensor act1 = poly_activate(conv1, {0, 0, 1});

  Tensor dense1 = matmul(act1, PlaintextMatrix::from_dense(dense_weights(100, 980), slots, PackingLayout::MULTIPLEXED, false, {5, 14, 14, 2}));
  Tensor act2 = poly_activate(dense1, {0, 0, 1});

  matmul(act2, PlaintextMatrix::from_dense(dense_weights(10, 100), slots)).set_output("classification");
}


// MLP: Multi-Layer Perceptron from SecureML (https://eprint.iacr.org/2017/396.pdf)
 
void build_mlp(int slots)
{
  Tensor input("input", TensorShape{1, 1, 784});
  Tensor layer1 = poly_activate(matmul(input, PlaintextMatrix::from_dense(dense_weights(128, 784), slots, PackingLayout::ROW_MAJOR, false)), {0, 0, 1});
  Tensor layer2 = poly_activate(matmul(layer1, PlaintextMatrix::from_dense(dense_weights(128, 128), slots, PackingLayout::ROW_MAJOR, false)), {0, 0, 1});
  matmul(layer2, PlaintextMatrix::from_dense(dense_weights(10, 128), slots)).set_output("classification");
}

// LeNet: Orion's 28x28 grayscale network with strided convolutions.

void build_lenet(int slots)
{
  Tensor image("image", TensorShape{1, 28, 28});

  PlaintextMatrix::Conv2dParams conv1_params{28, 28, 5, 2, 2, 1, 32};
  Tensor conv1 = poly_activate(
    matmul(image, PlaintextMatrix::from_conv2d(conv_weights(32, 1, 5), conv1_params, slots, false)),
    {0, 0, 1});

  PlaintextMatrix::Conv2dParams conv2_params{14, 14, 5, 2, 2, 32, 64};
  Tensor conv2 = poly_activate(
    matmul(conv1, PlaintextMatrix::from_conv2d(conv_weights(64, 32, 5), conv2_params, slots, false)),
    {0, 0, 1});

  Tensor fc1 = poly_activate(
    matmul(conv2, PlaintextMatrix::from_dense(dense_weights(512, 7 * 7 * 64), slots,
                                               PackingLayout::ROW_MAJOR, false)),
    {0, 0, 1});
  matmul(fc1, PlaintextMatrix::from_dense(dense_weights(10, 512), slots)).set_output("classification");
}


enum class ResNetActivation { relu, silu };

vector<double> resnet_activation(ResNetActivation activation)
{
  // Integer-coefficient polynomial approximations used by the tensor DSL.
  return activation == ResNetActivation::relu ? vector<double>{0, 0, 1}
                                              : vector<double>{0, 1, 1};
}

Tensor resnet_conv(const Tensor &input, int height, int width, int kernel, int stride,
                   int input_channels, int output_channels, int slots)
{
  PlaintextMatrix::Conv2dParams params{
    height, width, kernel, stride, kernel / 2, input_channels, output_channels};
  return matmul(input, PlaintextMatrix::from_conv2d(
                         conv_weights(output_channels, input_channels, kernel),
                         params, slots));
}

Tensor resnet_block(const Tensor &input, int height, int width, int input_channels,
                    int output_channels, int stride, bool bottleneck,
                    ResNetActivation activation, int slots)
{
  const vector<double> coefficients = resnet_activation(activation);
  const int expansion = bottleneck ? 4 : 1;
  const int expanded_channels = output_channels * expansion;
  const int output_height = (height + 2 * (bottleneck ? 0 : 1) -
                             (bottleneck ? 1 : 3)) / stride + 1;
  const int output_width = output_height;

  Tensor out = input;
  if (bottleneck)
  {
    out = resnet_conv(out, height, width, 1, 1, input_channels, output_channels, slots);
    out = poly_activate(out, coefficients);
    out = resnet_conv(out, height, width, 3, stride, output_channels, output_channels, slots);
    out = poly_activate(out, coefficients);
    out = resnet_conv(out, output_height, output_width, 1, 1,
                      output_channels, expanded_channels, slots);
  }
  else
  {
    out = resnet_conv(out, height, width, 3, stride,
                      input_channels, output_channels, slots);
    out = poly_activate(out, coefficients);
    out = resnet_conv(out, output_height, output_width, 3, 1,
                      output_channels, expanded_channels, slots);
  }

  Tensor shortcut = input;
  if (stride != 1 || input_channels != expanded_channels)
    shortcut = resnet_conv(input, height, width, 1, stride,
                           input_channels, expanded_channels, slots);
  return poly_activate(out + shortcut, coefficients);
}

// image_size, initial_channels and channels default to the reduced networks; the CIFAR-10 ResNet-20
// (He et al. 2016, Sec. 4.2) takes 32x32 images and 16, 32, 64 channels.
void build_resnet(int slots, const vector<int> &blocks, bool bottleneck,
                  ResNetActivation activation, int image_size = 16, int initial_channels = 8,
                  const vector<int> &channels = {8, 16, 32, 64})
{
  Tensor out("image", TensorShape{3, image_size, image_size});
  out = resnet_conv(out, image_size, image_size, 3, 1, 3, initial_channels, slots);
  out = poly_activate(out, resnet_activation(activation));

  int height = image_size;
  int width = image_size;
  int input_channels = initial_channels;
  for (size_t stage = 0; stage < blocks.size(); ++stage)
  {
    for (int block = 0; block < blocks[stage]; ++block)
    {
      const int stride = stage == 0 || block != 0 ? 1 : 2;
      out = resnet_block(out, height, width, input_channels, channels[stage],
                         stride, bottleneck, activation, slots);
      if (stride == 2)
      {
        height /= 2;
        width /= 2;
      }
      input_channels = channels[stage] * (bottleneck ? 4 : 1);
    }
  }

  PlaintextMatrix::PoolParams gap_params{height, width, height, width, input_channels};
  Tensor gap = matmul(out, PlaintextMatrix::from_pool(gap_params, slots));
  matmul(gap, PlaintextMatrix::from_dense(dense_weights(10, input_channels), slots))
    .set_output("classification");
}

void build_resnet20(int slots, ResNetActivation activation)
{
  build_resnet(slots, {3, 3, 3}, false, activation);
}

// ResNet-20 at the shapes of the CIFAR-10 network (the weights stay placeholders).
void build_resnet20_cifar(int slots, ResNetActivation activation)
{
  build_resnet(slots, {3, 3, 3}, false, activation, 32, 16, {16, 32, 64});
}

void build_resnet34(int slots, ResNetActivation activation)
{
  build_resnet(slots, {3, 4, 6, 3}, false, activation);
}

void build_resnet50(int slots, ResNetActivation activation)
{
  build_resnet(slots, {3, 4, 6, 3}, true, activation);
}

// AlexNet: Orion's 32x32 input network with five convolutional layers.

void build_alexnet(int slots)
{
  Tensor image("image", TensorShape{3, 32, 32});

  // Conv1 + Pool1
  PlaintextMatrix::Conv2dParams c1{32, 32, 3, 1, 1, 3, 64};
  Tensor c1_out = poly_activate(
    matmul(image, PlaintextMatrix::from_conv2d(conv_weights(64, 3, 3), c1, slots, false)),
    {0, 0, 1});
  PlaintextMatrix::PoolParams p1{32, 32, 2, 2, 64};
  Tensor p1_out = matmul(c1_out, PlaintextMatrix::from_pool(p1, slots));

  // Conv2 + Pool2
  PlaintextMatrix::Conv2dParams c2{16, 16, 3, 1, 1, 64, 192};
  Tensor c2_out = poly_activate(
    matmul(p1_out, PlaintextMatrix::from_conv2d(conv_weights(192, 64, 3), c2, slots, false)),
    {0, 0, 1});
  PlaintextMatrix::PoolParams p2{16, 16, 2, 2, 192};
  Tensor p2_out = matmul(c2_out, PlaintextMatrix::from_pool(p2, slots));

  // Conv3, Conv4, Conv5
  PlaintextMatrix::Conv2dParams c3{8, 8, 3, 1, 1, 192, 384};
  Tensor c3_out = poly_activate(
    matmul(p2_out, PlaintextMatrix::from_conv2d(conv_weights(384, 192, 3), c3, slots, false)),
    {0, 0, 1});

  PlaintextMatrix::Conv2dParams c4{8, 8, 3, 1, 1, 384, 256};
  Tensor c4_out = poly_activate(
    matmul(c3_out, PlaintextMatrix::from_conv2d(conv_weights(256, 384, 3), c4, slots, false)),
    {0, 0, 1});

  PlaintextMatrix::Conv2dParams c5{8, 8, 3, 1, 1, 256, 256};
  Tensor c5_out = poly_activate(
    matmul(c4_out, PlaintextMatrix::from_conv2d(conv_weights(256, 256, 3), c5, slots, false)),
    {0, 0, 1});

  // AdaptiveAvgPool2d((2, 2)): average pool the 8x8 feature maps to 2x2.
  PlaintextMatrix::PoolParams p3{8, 8, 4, 4, 256};
  Tensor p3_out = matmul(c5_out, PlaintextMatrix::from_pool(p3, slots));

  // Flatten (256*2*2 = 1024) + classifier.
  Tensor fc1 = poly_activate(
    matmul(p3_out, PlaintextMatrix::from_dense(dense_weights(4096, 1024), slots,
                                                PackingLayout::ROW_MAJOR, false)),
    {0, 0, 1});
  Tensor fc2 = poly_activate(
    matmul(fc1, PlaintextMatrix::from_dense(dense_weights(4096, 4096), slots,
                                             PackingLayout::ROW_MAJOR, false)),
    {0, 0, 1});
  matmul(fc2, PlaintextMatrix::from_dense(dense_weights(10, 4096), slots)).set_output("classification");
}


// A network exported by real_nets/orion_export.py (--network <file>): one line per tensor,
//   <name> input C H W | conv <src> Co Ci/groups k stride pad [groups] (then a line of weights, a line of biases)
//   | relu <src> P | add <a> <b> | avgpool <src> [k, kernel and stride; default the whole image] | linear <src> out in (then weights, biases),
// "sign" lines for the coefficients of Orion's ReLU, and "output <name>".
string network_path;

vector<double> read_numbers(istream &in)
{
  string line;
  if (!getline(in, line)) throw runtime_error("network file: missing a line of numbers");
  istringstream ss(line);
  vector<double> values;
  for (double v; ss >> v;) values.push_back(v);
  return values;
}

void build_from_file(int slots, bool bootstraps)
{
  ifstream in(network_path);
  if (!in) throw runtime_error("cannot open --network " + network_path);
  vector<vector<double>> sign;
  map<string, Tensor> tensors;
  string line, output;
  while (getline(in, line))
    if (line.rfind("output ", 0) == 0) istringstream(line.substr(7)) >> output;
  if (output.empty()) throw runtime_error("network file: no output line");
  in.clear();
  in.seekg(0);
  // As Orion's hybrid embedding: every layer but the last is folded onto the power of two at or above
  // its output size, which leaves copies of the output in the other slots. A network that bootstraps
  // keeps them zero instead, so that a bootstrap can run on fewer slots.
  const auto unfolded = [&](const string &name) { return bootstraps || name == output; };
  while (getline(in, line))
  {
    if (line.empty() || line[0] == '#') continue;
    istringstream ss(line);
    string name, op;
    ss >> name;
    if (name == "sign")
    {
      vector<double> c;
      for (double v; ss >> v;) c.push_back(v);
      sign.push_back(c);
      continue;
    }
    if (name == "image" || name == "expected") continue;
    if (name == "output")
    {
      string src;
      ss >> src;
      tensors.at(src).set_output("classification");
      continue;
    }
    ss >> op;
    if (op == "input")
    {
      size_t c, h, w;
      ss >> c >> h >> w;
      tensors.emplace(name, Tensor("image", TensorShape{c, h, w}, PackingLayout::MULTIPLEXED));
    }
    else if (op == "conv")
    {
      string src;
      int co, ci, k, stride, pad, groups;
      ss >> src >> co >> ci >> k >> stride >> pad;
      if (!(ss >> groups))
      {
        groups = 1;
        ss.clear();
      }
      const Tensor &x = tensors.at(src);
      const vector<double> w = read_numbers(in), b = read_numbers(in);
      if (w.size() != static_cast<size_t>(co * ci * k * k) || b.size() != static_cast<size_t>(co))
        throw runtime_error("network file: weights of " + name + " have the wrong size");
      vector<vector<vector<vector<double>>>> kernel(
        co, vector<vector<vector<double>>>(ci, vector<vector<double>>(k, vector<double>(k))));
      size_t i = 0;
      for (auto &o : kernel)
        for (auto &c : o)
          for (auto &r : c)
            for (auto &v : r) v = w[i++];
      PlaintextMatrix::Conv2dParams params{static_cast<int>(x.shape().height), static_cast<int>(x.shape().width),
                                           k, stride, pad, ci * groups, co};
      params.groups = groups;
      tensors.emplace(name, add_bias(matmul(x, PlaintextMatrix::from_conv2d_multiplexed(
                                                   kernel, params, static_cast<int>(x.gap()), slots, unfolded(name))), b));
    }
    else if (op == "relu")
    {
      string src;
      int bound;
      ss >> src >> bound;
      tensors.emplace(name, orion_relu(tensors.at(src), bound, sign));
    }
    else if (op == "quad")
    {
      string src;
      ss >> src;
      tensors.emplace(name, poly_activate(tensors.at(src), {0, 0, 1}));
    }
    else if (op == "chebyshev")
    {
      // sum_i c_i T_i(x * prescale + constant), the coefficients on the next line (Orion's Chebyshev).
      string src;
      double prescale, constant;
      ss >> src >> prescale >> constant;
      const vector<double> c = read_numbers(in);
      Tensor x = tensors.at(src);
      if (prescale != 1.0) x = scale(x, prescale);
      if (constant != 0.0) x = add_bias(x, vector<double>(x.shape().channels, constant));
      tensors.emplace(name, chebyshev(x, c));
    }
    else if (op == "add")
    {
      string a, b;
      ss >> a >> b;
      tensors.emplace(name, tensors.at(a) + tensors.at(b));
    }
    else if (op == "avgpool")
    {
      string src;
      ss >> src;
      const Tensor &x = tensors.at(src);
      const int h = static_cast<int>(x.shape().height), w = static_cast<int>(x.shape().width);
      int k;
      if (!(ss >> k))
      {
        if (h != w) throw runtime_error("network file: avgpool of a whole image that is not square");
        k = h;
        ss.clear();
      }
      PlaintextMatrix::PoolParams params{h, w, k, k, static_cast<int>(x.shape().channels)};
      tensors.emplace(name, matmul(x, PlaintextMatrix::from_pool_multiplexed(
                                       params, static_cast<int>(x.gap()), slots, unfolded(name))));
    }
    else if (op == "linear")
    {
      string src;
      int out, inputs;
      ss >> src >> out >> inputs;
      const vector<double> w = read_numbers(in), b = read_numbers(in);
      if (w.size() != static_cast<size_t>(out * inputs) || b.size() != static_cast<size_t>(out))
        throw runtime_error("network file: weights of " + name + " have the wrong size");
      vector<vector<double>> weights(out, vector<double>(inputs));
      for (int o = 0; o < out; ++o)
        for (int c = 0; c < inputs; ++c) weights[o][c] = w[o * inputs + c];
      const Tensor &x = tensors.at(src);
      const PlaintextMatrix::MultiplexParams packing(static_cast<int>(x.shape().channels), static_cast<int>(x.shape().height),
                                                     static_cast<int>(x.shape().width), static_cast<int>(x.gap()));
      tensors.emplace(name, add_bias(matmul(x, PlaintextMatrix::from_dense(weights, slots, PackingLayout::MULTIPLEXED,
                                                                           unfolded(name), packing)), b));
    }
    else
      throw runtime_error("network file: unknown operation " + op);
    if (!ss) throw runtime_error("network file: cannot read the line of " + name);
  }
}

// A trained network read from --network: <name>_orion, its parameters and slots those of <name>. AlexNet, VGG-16
// and MobileNet take those of the ResNets, whose bootstrapping refreshes any depth.
bool is_from_file(const string &benchmark)
{
  const string suffix = "_orion";
  return benchmark.size() > suffix.size() &&
         benchmark.compare(benchmark.size() - suffix.size(), suffix.size(), suffix) == 0;
}

string parameters_of(const string &benchmark)
{
  if (!is_from_file(benchmark)) return benchmark;
  const string name = benchmark.substr(0, benchmark.size() - 6);
  return name == "alexnet" || name == "vgg16" || name == "mobilenet" ? "resnet" : name;
}

ckks::CKKSParams get_orion_ckks_params(const string &name);

void build(const string &benchmark, int slots)
{
  if (benchmark == "conv2d") build_conv2d(slots);
  else if (benchmark == "full_dnn") build_full_dnn(slots);
  else if (benchmark == "cryptonets") build_cryptonets(slots);
  else if (benchmark == "lola") build_lola(slots);
  else if (benchmark == "mlp") build_mlp(slots);
  else if (benchmark == "lenet") build_lenet(slots);
  else if (benchmark == "resnet" || benchmark == "resnet20_relu")
    build_resnet20(slots, ResNetActivation::relu);
  else if (benchmark == "resnet20_silu")
    build_resnet20(slots, ResNetActivation::silu);
  else if (benchmark == "resnet20_cifar_relu")
    build_resnet20_cifar(slots, ResNetActivation::relu);
  else if (benchmark == "resnet20_cifar_silu")
    build_resnet20_cifar(slots, ResNetActivation::silu);
  else if (benchmark == "resnet34_relu")
    build_resnet34(slots, ResNetActivation::relu);
  else if (benchmark == "resnet34_silu")
    build_resnet34(slots, ResNetActivation::silu);
  else if (benchmark == "resnet50_relu")
    build_resnet50(slots, ResNetActivation::relu);
  else if (benchmark == "resnet50_silu")
    build_resnet50(slots, ResNetActivation::silu);
  else if (is_from_file(benchmark))
    build_from_file(slots, get_orion_ckks_params(benchmark).enable_bootstrap);
  else if (benchmark == "alexnet") build_alexnet(slots);
  else throw invalid_argument("--benchmark must be conv2d, full_dnn, cryptonets, lola, mlp, lenet, "
                              "resnet20_relu, resnet20_silu, resnet20_cifar_relu, resnet20_cifar_silu, resnet34_relu, resnet34_silu, "
                              "resnet50_relu, resnet50_silu, alexnet, or <name>_orion (mlp, lenet, lola, resnet20, "
                              "resnet18, alexnet, vgg16, mobilenet, with --network)");
}

int get_default_slots(const string &name)
{
  // A program's rotations are modulo its slots, a ciphertext's modulo its own: the two must be equal.
  if (is_from_file(name)) return static_cast<int>(get_orion_ckks_params(name).slot_count());
  const string &benchmark = name;
  if (benchmark == "lola" || benchmark == "mlp") return 4096;
  if (benchmark == "lenet") return 8192;
  if (benchmark == "resnet" || benchmark.rfind("resnet", 0) == 0) return 32768;
  if (benchmark == "alexnet") return 65536;
  return kDefaultSlots;
}

bool has_orion_ckks_params(const string &name)
{
  const string benchmark = parameters_of(name);
  return benchmark == "lola" || benchmark == "mlp" || benchmark == "lenet" ||
         benchmark == "resnet" || benchmark.rfind("resnet", 0) == 0 || benchmark == "alexnet" ||
         benchmark == "conv2d" || benchmark == "full_dnn" || benchmark == "cryptonets";
}

// Parameters valid for both Lattigo and HEonGPU, so that both run the same moduli. HEonGPU needs
// 2^12 <= N <= 2^16, every Q and P prime between 30 and 60 bits, P at least as large as each group
// of |P| consecutive Q primes, and Q+P within its 128-bit security bound (2^13: 218 bits,
// 2^14: 438 bits). Orion's 26-bit scales rise to 30 bits, keeping its 3-bit headroom in the first
// prime; P primes are 50 bits, the minimum the HEonGPU generator writes.
ckks::CKKSParams get_orion_ckks_params(const string &name)
{
  const string benchmark = parameters_of(name);
  ckks::CKKSParams params;
  if (benchmark == "lola" || benchmark == "mlp")
  {
    // Orion uses N = 2^13 with the conjugate-invariant ring, which HEonGPU lacks; 2^13 cannot hold
    // the 30-bit primes within the security bound.
    params.log_n = 14;
    params.log_q = {33, 30, 30, 30, 30, 30};
    params.log_p = {50, 50};
    params.log_scale = 30;
    params.hamming_weight = 8192;
    params.ring_type = ckks::RingType::Standard;
    params.enable_bootstrap = false;
  }
  else if (benchmark == "lenet")
  {
    params.log_n = 14;
    // Orion's three 61-bit P primes exceed HEonGPU's 60 bits and the security bound (518 > 438).
    params.log_q = {55, 40, 40, 40, 40, 40, 40, 40};
    params.log_p = {50, 50};
    params.log_scale = 40;
    params.hamming_weight = 192;
    params.ring_type = ckks::RingType::Standard;
    params.enable_bootstrap = false;
  }
  else if (benchmark == "conv2d")
  {
    // Orion uses log_n = 9, below what HEonGPU supports (2^12) and not secure: the smallest log_n
    // secure at 128 bits for these 163 bits of modulus (HE standard, CKKSParamSelector).
    params.log_n = 13;
    params.log_q = {33, 30};
    params.log_p = {50, 50};
    params.log_scale = 30;
    params.hamming_weight = 192;
    params.ring_type = ckks::RingType::Standard;
    params.enable_bootstrap = false;
  }
  else if (benchmark == "full_dnn" || benchmark == "cryptonets")
  {
    // As for conv2d: the smallest log_n secure at 128 bits for these 320 bits of modulus. The first
    // prime has 10 bits above the scale: full_dnn's outputs reach about 48, which a 33-bit one
    // (3 bits above) wraps around at the last level.
    params.log_n = 14;
    params.log_q = {40, 30, 30, 30, 30, 30, 30};
    params.log_p = {50, 50};
    params.log_scale = 30;
    params.hamming_weight = 192;
    params.ring_type = ckks::RingType::Standard;
    params.enable_bootstrap = false;
  }
  else if (benchmark == "resnet" || benchmark.rfind("resnet", 0) == 0)
  {
    // Config for ResNet Parameter Set. Orion's 61-bit P primes exceed HEonGPU's 60 bits, and with
    // the 15 primes of Lattigo's default bootstrapping its Q+P would be 1764 bits, above the 1761 of
    // 128-bit security at 2^16: 60-bit P primes make it 1756.
    params.log_n = 16;
    params.log_q = {55, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};
    params.log_p = {60, 60, 60};
    params.log_scale = 40;
    params.hamming_weight = 192;
    params.ring_type = ckks::RingType::Standard;
    params.log_p_boot = {60, 60, 60, 60, 60, 60, 60, 60};
    params.enable_bootstrap = true;
  }
  else if (benchmark == "alexnet")
  {
    // Config for AlexNet. Not run on HEonGPU, which stops at N = 2^16.
    params.log_n = 17;
    params.log_q = {55, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
                    40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};
    params.log_p = {61, 61, 61};
    params.log_scale = 40;
    params.hamming_weight = 192;
    params.ring_type = ckks::RingType::Standard;
    params.enable_bootstrap = false;
  }
  return params;
}

} // namespace

int main(int argc, char **argv)
{
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  string benchmark = "cryptonets";
  string backend = "lattigo";
  bool global_bsgs = false;
  bool only_layers = false;
  bool optimize = true;
  string optimizer = "trs";
  float w_ops = 0.5f;
  int user_slots = -1;
  bool use_naf = false;
  size_t rotation_keys_threshold = 0;
  ckks::BootstrapPlacement bootstrap_placement = ckks::BootstrapPlacement::lazy;
  string joint_plan;

  for (int index = 1; index < argc; ++index)
  {
    const string argument = argv[index];
    if (argument == "--benchmark" && ++index < argc) benchmark = argv[index];
    else if (argument == "--network" && ++index < argc) network_path = argv[index];
    else if (argument == "--export-values") fheco::code_gen::ProgramExport::set_values(true);
    else if (argument == "--backend" && ++index < argc)
    {
      const string value = argv[index];
      if (value != "lattigo" && value != "heongpu")
      {
        throw invalid_argument("--backend must be lattigo or heongpu");
      }
      backend = value;
    }
    else if (argument == "--slots" && ++index < argc) user_slots = stoi(argv[index]);
    else if (argument == "--bsgs-base" && ++index < argc)
    {
      const string value = argv[index];
      if (value == "global") global_bsgs = true;
      else Compiler::set_canonical_bsgs_base(stoi(value));
    }
    else if (argument == "--no-folding") PlaintextMatrix::disable_folding();
    else if (argument == "--plain-layers" && ++index < argc)
    {
      // Only write the diagonals of each layer (dsl/matmul.hpp), the input of the search of a rotation plan
      PlaintextMatrix::disable_folding();
      write_plain_layers(argv[index]);
      only_layers = true;
    }
    else if (argument == "--rotation-plan" && ++index < argc)
    {
      // Each layer's rotations as the optimizer chose them, from the plain form (dsl/matmul.hpp)
      PlaintextMatrix::disable_folding();
      read_rotation_plan(argv[index]);
    }
    else if (argument == "--naf")
    {
      use_naf = true;
    }
    else if (argument == "--naf-threshold" && ++index < argc)
    {
      const int threshold = stoi(argv[index]);
      if (threshold < 0)
        throw invalid_argument("--naf-threshold must be non-negative");
      rotation_keys_threshold = static_cast<size_t>(threshold);
    }
    else if (argument == "--optimizer" && ++index < argc)
    {
      const string value = argv[index];
      if (value == "none") optimize = false;
      else if (value != "trs" && value != "original_rl" && value != "morl" && value != "constrained_rl")
      {
        throw invalid_argument("--optimizer must be trs, original_rl, morl, constrained_rl, or none");
      }
      optimizer = value;
    }
    else if (argument == "--bootstrap-placement" && ++index < argc)
    {
      // lazy: a bootstrap only when the next product would run out of levels; orion: Orion's
      // shortest path on the network's layer graph (src/fheco/ckks/orion_placement.hpp); optimal: the
      // fewest bootstraps for the program's operation order (src/fheco/ckks/optimal_placement.hpp)
      const string value = argv[index];
      if (value == "lazy") bootstrap_placement = ckks::BootstrapPlacement::lazy;
      else if (value == "lazy0") bootstrap_placement = ckks::BootstrapPlacement::lazy0;
      else if (value == "orion") bootstrap_placement = ckks::BootstrapPlacement::orion;
      else if (value == "optimal") bootstrap_placement = ckks::BootstrapPlacement::optimal;
      else throw invalid_argument("--bootstrap-placement must be lazy, lazy0, orion or optimal");
    }
    else if (argument == "--joint-plan" && ++index < argc)
    {
      // Also compute the joint placement of bootstraps and rescales (src/fheco/ckks/joint_placement.hpp)
      // with the textbook cost model ("work") or a latency table (its path), into --export-program
      joint_plan = argv[index];
    }
    else if (argument == "--w-ops" && ++index < argc)
    {
      w_ops = stof(argv[index]);
    }
    else if (argument == "--export-program" && ++index < argc)
    {
      // Also write the generated program (one entry per term) as JSON, for the peak-memory analysis
      fheco::code_gen::ProgramExport::set_path(argv[index]);
    }
    else throw invalid_argument("unknown argument: " + argument);
  }

  const int slots = user_slots > 0 ? user_slots : get_default_slots(benchmark);

  Compiler::enable_cse();
  Compiler::enable_order_operands();
  Compiler::enable_const_folding();
  const string function_name = "tensor_" + benchmark;
  if (global_bsgs)
  {
    Compiler::clear_diag_collector();
    Compiler::create_func(function_name, slots, 20, false, true);
    build(benchmark, slots);
    Compiler::set_canonical_bsgs_base(Compiler::compute_global_bsgs_base());
    Compiler::clear_all_funcs();
    Compiler::clear_diag_collector();
  }

  const auto &func = Compiler::create_func(function_name, slots, 20, false, true);
  const auto started = chrono::steady_clock::now();
  build(benchmark, slots);
  if (only_layers) return 0;
  if (optimizer != "none")
  {
    try
    {
      if (optimizer == "trs")
      {
        Compiler::compile(func, Compiler::Ruleset::depth, trs::RewriteHeuristic::bottom_up);
      }
      else if (optimizer == "original_rl")
      {
        Compiler::gen_vectorized_code(func, 0, 1, -1.0f, -1.0f, "original");
      }
      else if (optimizer == "morl")
      {
        Compiler::gen_vectorized_code(func, 0, 1, w_ops, 1.0f - w_ops, "morl");
      }
      else if (optimizer == "constrained_rl")
      {
        Compiler::gen_vectorized_code(func, 0, 1, -1.0f, -1.0f, "constrained");
      }
    }
    catch (const std::exception &e)
    {
      std::cerr << "CRITICAL ERROR in optimizer (" << optimizer << "): " << e.what() << std::endl;
      throw;
    }
  }

  string output;
  if (backend == "lattigo")
  {
    filesystem::create_directories("he");
    output = "he/" + function_name + "_auto.go";
    ofstream generated(output);
    if (!generated) throw runtime_error("cannot create " + output);
    if (is_from_file(benchmark))
      code_gen::lattigo::set_network_files("he/" + function_name + "_constants.bin", network_path);

    if (has_orion_ckks_params(benchmark))
    {
      ckks::CKKSParams params = get_orion_ckks_params(benchmark);
      params.bootstrap_placement = bootstrap_placement;
      params.joint_plan = joint_plan;
      if (use_naf)
        Compiler::gen_lattigo_code(func, generated, params, rotation_keys_threshold);
      else
        Compiler::gen_lattigo_code(func, generated, params);
    }
    else
    {
      if (use_naf)
        Compiler::gen_lattigo_code(func, generated, rotation_keys_threshold);
      else
        Compiler::gen_lattigo_code(func, generated);
    }
  }
  else
  {
    if (use_naf)
      std::cerr << "warning: --naf is only supported by the lattigo backend; ignoring for heongpu\n";

    filesystem::create_directories("heongpu");
    output = "heongpu/generated_fhe.cu";
    ofstream generated(output);
    if (!generated) throw runtime_error("cannot create " + output);
    // A network's constants are too many to compile into the program (nvcc took hours on a
    // ResNet): their values go to a file the program reads when it runs.
    code_gen::heongpu::set_constants_file("heongpu/generated_fhe_constants.bin");

    if (has_orion_ckks_params(benchmark))
    {
      ckks::CKKSParams params = get_orion_ckks_params(benchmark);
      params.bootstrap_placement = bootstrap_placement;
      params.joint_plan = joint_plan;
      Compiler::gen_heongpu_code(func, generated, 1, params);
    }
    else
    {
      Compiler::gen_heongpu_code(func, generated, 1);
    }

    // Also save a benchmark-named copy for reference
    const string named_output = "heongpu/" + function_name + "_auto.cu";
    try {
      filesystem::copy_file(output, named_output, filesystem::copy_options::overwrite_existing);
    } catch (...) {}
  }

  cout << "Tensor benchmark: " << benchmark << '\n'
       << "SIMD slots: " << slots << '\n'
       << "Backend: " << backend << '\n'
       << "DSL generation time: "
       << chrono::duration<double, milli>(chrono::steady_clock::now() - started).count() << " ms\n"
       << "Generated: " << output << endl;
}
