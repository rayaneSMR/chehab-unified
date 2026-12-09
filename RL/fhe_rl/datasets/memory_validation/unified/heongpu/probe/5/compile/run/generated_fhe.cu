#include <string>
#include <unordered_map>
#include <vector>
#include <heongpu/heongpu.hpp>

#include <cmath>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <algorithm>

#include <atomic>
#include <thread>
#include <cuda_runtime.h>

#include <sstream>

using namespace std;

constexpr auto SCHEME = heongpu::Scheme::CKKS;

std::vector<int> getRotationSteps() {
    return {1};
}

template <typename Operand, typename Op>
void at_same_level(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y, Op op) {
    while (x.depth() < y.depth()) ops.mod_drop_inplace(x);
    if (y.depth() == x.depth()) { op(x, y); return; }
    Operand aligned = y;
    while (aligned.depth() < x.depth()) ops.mod_drop_inplace(aligned);
    op(x, aligned);
}

void fhe(
    std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>>& encryptedInputs,
    std::unordered_map<std::string, heongpu::Plaintext<SCHEME>>& encodedInputs,
    std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>>& encryptedOutputs,
    std::unordered_map<std::string, heongpu::Plaintext<SCHEME>>& encodedOutputs,
    heongpu::HEContext<SCHEME>& context,
    heongpu::HEEncoder<SCHEME>& encoder,
    heongpu::HEEncryptor<SCHEME>& encryptor,
    heongpu::HEArithmeticOperator<SCHEME>& ops,
    heongpu::Relinkey<SCHEME>& relin_key,
    heongpu::Galoiskey<SCHEME>& galois_keys,
    double scale = 1.0) {

    // c57 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c57 = encryptedInputs.at("c26");
    // c56 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c56 = encryptedInputs.at("c11");
    // c55 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c55 = encryptedInputs.at("c27");
    // c54 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c54 = encryptedInputs.at("c18");
    // c53 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c53 = encryptedInputs.at("c22");
    // c52 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c52 = encryptedInputs.at("c48");
    // c51 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c51 = encryptedInputs.at("c19");
    // c50 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c50 = encryptedInputs.at("c41");
    // c49 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c49 = encryptedInputs.at("c17");
    // c48 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c48 = encryptedInputs.at("c14");
    // c47 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c47 = encryptedInputs.at("c10");
    // c46 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c46 = encryptedInputs.at("c24");
    // c45 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c45 = encryptedInputs.at("c23");
    // c44 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c44 = encryptedInputs.at("c32");
    // c43 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c43 = encryptedInputs.at("c15");
    // c42 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c42 = encryptedInputs.at("c21");
    // c41 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c41 = encryptedInputs.at("c33");
    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c0");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c16");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c35");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c59");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c60");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c1");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c29");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c2");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c9");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c8");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c12");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c49");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c37");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c38");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c47");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c39");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c40");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c50");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c42");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c44");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c46");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c53");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c55");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c58");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c36");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c51");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c34");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c31");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c52");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c45");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c30");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c13");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c28");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c4");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c6");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c25");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c43");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c7");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c5");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c20");
    // FHE Operations
    at_same_level(ops, c35, c40, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c33, c35, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c18, c15, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c13, c52, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    at_same_level(ops, c7, c13, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c4, c10, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c19, c5, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c4, c19, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c26);
    at_same_level(ops, c4, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c7, c4, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c50);
    at_same_level(ops, c8, c9, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c50, c8, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c50, relin_key);
    ops.rescale_inplace(c50);
    at_same_level(ops, c6, c50, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c7, c6, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    ops.negate_inplace(c11);
    at_same_level(ops, c11, c7, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c18, c11, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c16, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    at_same_level(ops, c17, c20, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c44, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c34, c44, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c34, relin_key);
    ops.rescale_inplace(c34);
    at_same_level(ops, c22, c55, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    ops.negate_inplace(c57);
    at_same_level(ops, c57, c22, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c25, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c25, relin_key);
    ops.rescale_inplace(c25);
    at_same_level(ops, c57, c25, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c57, relin_key);
    ops.rescale_inplace(c57);
    c35 = c34;
    at_same_level(ops, c35, c57, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c35, relin_key);
    ops.rescale_inplace(c35);
    at_same_level(ops, c45, c53, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c45, relin_key);
    ops.rescale_inplace(c45);
    c44 = c35;
    at_same_level(ops, c44, c45, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c44, relin_key);
    ops.rescale_inplace(c44);
    at_same_level(ops, c41, c44, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c41, relin_key);
    ops.rescale_inplace(c41);
    c17 = c16;
    at_same_level(ops, c17, c41, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    at_same_level(ops, c29, c42, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c29, relin_key);
    ops.rescale_inplace(c29);
    at_same_level(ops, c51, c54, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c51, c29, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c51, c17, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c51, relin_key);
    ops.rescale_inplace(c51);
    at_same_level(ops, c39, c49, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c43, c39, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c43, relin_key);
    ops.rescale_inplace(c43);
    at_same_level(ops, c21, c48, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c21, relin_key);
    ops.rescale_inplace(c21);
    c20 = c43;
    at_same_level(ops, c20, c21, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    c11 = c51;
    at_same_level(ops, c11, c20, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    at_same_level(ops, c30, c56, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c30);
    at_same_level(ops, c30, c11, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c14, c30, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c32, c31, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c24, c27, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c32, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);
    at_same_level(ops, c23, c28, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    c24 = c32;
    at_same_level(ops, c24, c23, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    at_same_level(ops, c47, c24, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c14, c47, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    at_same_level(ops, c12, c14, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c18, c12, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    at_same_level(ops, c3, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c3, c2, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c33, c3, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c37, c1, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c36, c37, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c33, c36, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    c36 = c33;
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    ops.rotate_rows_inplace(c36, galois_keys, 1);
    at_same_level(ops, c33, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c33, relin_key);
    ops.rescale_inplace(c33);

    // Store outputs
    encryptedOutputs["c78"] = c33;
}

struct GpuMemSampler {
    std::atomic<bool> running{false};
    std::atomic<size_t> peak_used{0};
    std::thread th;

    void start() {
        peak_used = 0;
        running = true;
        th = std::thread([this]() {
            while (running.load()) {
                size_t used = heongpu::MemoryPool::instance()
                                  .get_current_device_pool_memory_usage();
                size_t prev = peak_used.load();
                while (used > prev &&
                       !peak_used.compare_exchange_weak(prev, used)) {}
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        });
    }

    void stop() {
        running = false;
        if (th.joinable()) th.join();
    }
};

int main(int argc, char **argv) {
    int repetitions = 1;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-repetitions" || arg == "--repetitions") && i + 1 < argc) {
            repetitions = std::max(1, std::atoi(argv[++i]));
        }
    }

    GpuMemSampler sampler;
    sampler.start();

    int poly_modulus_degree = 32768;
    std::vector<int> q_bits = {55, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};
    std::vector<int> p_bits = {50, 50};
    double scale = pow(2.0, 40);
    heongpu::HEContext<SCHEME> context = heongpu::GenHEContext<SCHEME>();
    context->set_poly_modulus_degree(poly_modulus_degree);
    context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
    context->generate();

    heongpu::HEKeyGenerator<SCHEME> keygen(context);
    heongpu::Secretkey<SCHEME> secret_key(context);
    keygen.generate_secret_key(secret_key);
    heongpu::Publickey<SCHEME> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    heongpu::Relinkey<SCHEME> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);

    auto rotations = getRotationSteps();

    cudaDeviceSynchronize();
    auto t_keys_start = std::chrono::high_resolution_clock::now();
    heongpu::Galoiskey<SCHEME> galois_keys(context, rotations);
    if (!rotations.empty()) {
        keygen.generate_galois_key(galois_keys, secret_key);
    }
    cudaDeviceSynchronize();
    auto t_keys_end = std::chrono::high_resolution_clock::now();
    double keys_elapsed = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_keys_end - t_keys_start).count();

    size_t galois_keys_total_size = 0;
    if (!rotations.empty()) {
        std::ostringstream key_stream(std::ios::binary);
        galois_keys.save(key_stream);
        galois_keys_total_size = key_stream.str().size();
    }
    std::cout << "rotation_keys_size_(MB): "
              << galois_keys_total_size / (1024.0 * 1024.0) << "\n\n";

    heongpu::HEEncoder<SCHEME> encoder(context);
    heongpu::HEEncryptor<SCHEME> encryptor(context, public_key);
    heongpu::HEDecryptor<SCHEME> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<SCHEME> ops(context, encoder);

    std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>> encryptedInputs;
    std::unordered_map<std::string, heongpu::Plaintext<SCHEME>> encodedInputs;
    std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>> encryptedOutputs;
    std::unordered_map<std::string, heongpu::Plaintext<SCHEME>> encodedOutputs;

    std::size_t slot_count = encoder.slot_count();
    std::vector<double> values(slot_count);
    for (std::size_t i = 0; i < slot_count; i++) values[i] = static_cast<double>((i % 17) + 1) / 17.0;
    cudaDeviceSynchronize();
    auto t_enc_start = std::chrono::high_resolution_clock::now();
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c0"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c1"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c10"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c11"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c12"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c13"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c14"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c15"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c16"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c17"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c18"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c19"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c2"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c20"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c21"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c22"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c23"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c24"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c25"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c26"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c27"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c28"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c29"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c30"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c31"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c32"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c33"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c34"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c35"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c36"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c37"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c38"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c39"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c4"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c40"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c41"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c42"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c43"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c44"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c45"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c46"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c47"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c48"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c49"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c5"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c50"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c51"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c52"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c53"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c55"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c58"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c59"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c6"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c60"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c7"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c8"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c9"] = ct;
    }
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

    std::vector<double> ref_57 = values;
    std::vector<double> ref_56 = values;
    std::vector<double> ref_55 = values;
    std::vector<double> ref_54 = values;
    std::vector<double> ref_53 = values;
    std::vector<double> ref_52 = values;
    std::vector<double> ref_51 = values;
    std::vector<double> ref_50 = values;
    std::vector<double> ref_49 = values;
    std::vector<double> ref_48 = values;
    std::vector<double> ref_47 = values;
    std::vector<double> ref_46 = values;
    std::vector<double> ref_45 = values;
    std::vector<double> ref_44 = values;
    std::vector<double> ref_43 = values;
    std::vector<double> ref_42 = values;
    std::vector<double> ref_41 = values;
    std::vector<double> ref_40 = values;
    std::vector<double> ref_39 = values;
    std::vector<double> ref_38 = values;
    std::vector<double> ref_37 = values;
    std::vector<double> ref_36 = values;
    std::vector<double> ref_35 = values;
    std::vector<double> ref_34 = values;
    std::vector<double> ref_33 = values;
    std::vector<double> ref_32 = values;
    std::vector<double> ref_31 = values;
    std::vector<double> ref_30 = values;
    std::vector<double> ref_13 = values;
    std::vector<double> ref_12 = values;
    std::vector<double> ref_11 = values;
    std::vector<double> ref_10 = values;
    std::vector<double> ref_9 = values;
    std::vector<double> ref_8 = values;
    std::vector<double> ref_7 = values;
    std::vector<double> ref_6 = values;
    std::vector<double> ref_5 = values;
    std::vector<double> ref_4 = values;
    std::vector<double> ref_3 = values;
    std::vector<double> ref_2 = values;
    std::vector<double> ref_1 = values;
    std::vector<double> ref_14 = values;
    std::vector<double> ref_15 = values;
    std::vector<double> ref_16 = values;
    std::vector<double> ref_17 = values;
    std::vector<double> ref_18 = values;
    std::vector<double> ref_19 = values;
    std::vector<double> ref_20 = values;
    std::vector<double> ref_21 = values;
    std::vector<double> ref_22 = values;
    std::vector<double> ref_23 = values;
    std::vector<double> ref_24 = values;
    std::vector<double> ref_25 = values;
    std::vector<double> ref_26 = values;
    std::vector<double> ref_27 = values;
    std::vector<double> ref_28 = values;
    std::vector<double> ref_29 = values;
    std::vector<double> ref_59(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_59[i] = ref_35[i] - ref_40[i];
    std::vector<double> ref_60(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_60[i] = ref_33[i] + ref_59[i];
    std::vector<double> ref_61(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_61[i] = ref_18[i] - ref_15[i];
    std::vector<double> ref_62(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_62[i] = ref_13[i] * ref_52[i];
    std::vector<double> ref_153 = ref_62;
    std::vector<double> ref_63(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_63[i] = ref_7[i] + ref_153[i];
    std::vector<double> ref_64(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_64[i] = ref_4[i] + ref_10[i];
    std::vector<double> ref_65(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_65[i] = ref_19[i] - ref_5[i];
    std::vector<double> ref_66(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_66[i] = ref_64[i] - ref_65[i];
    std::vector<double> ref_67(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_67[i] = -ref_26[i];
    std::vector<double> ref_68(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_68[i] = ref_66[i] + ref_67[i];
    std::vector<double> ref_69(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_69[i] = ref_63[i] + ref_68[i];
    std::vector<double> ref_70(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_70[i] = -ref_50[i];
    std::vector<double> ref_71(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_71[i] = ref_8[i] + ref_9[i];
    std::vector<double> ref_72(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_72[i] = ref_70[i] * ref_71[i];
    std::vector<double> ref_154 = ref_72;
    std::vector<double> ref_73(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_73[i] = ref_6[i] + ref_154[i];
    std::vector<double> ref_74(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_74[i] = ref_69[i] * ref_73[i];
    std::vector<double> ref_155 = ref_74;
    std::vector<double> ref_75(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_75[i] = -ref_11[i];
    std::vector<double> ref_76(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_76[i] = ref_155[i] + ref_75[i];
    std::vector<double> ref_77(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_77[i] = ref_61[i] + ref_76[i];
    std::vector<double> ref_78(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_78[i] = ref_16[i] * ref_38[i];
    std::vector<double> ref_156 = ref_78;
    std::vector<double> ref_79(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_79[i] = ref_17[i] + ref_20[i];
    std::vector<double> ref_80(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_80[i] = ref_44[i] + ref_79[i];
    std::vector<double> ref_81(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_81[i] = ref_34[i] * ref_80[i];
    std::vector<double> ref_157 = ref_81;
    std::vector<double> ref_82(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_82[i] = ref_22[i] * ref_55[i];
    std::vector<double> ref_158 = ref_82;
    std::vector<double> ref_83(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_83[i] = ref_158[i] - ref_57[i];
    std::vector<double> ref_84(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_84[i] = ref_25[i] * ref_46[i];
    std::vector<double> ref_159 = ref_84;
    std::vector<double> ref_85(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_85[i] = ref_83[i] * ref_159[i];
    std::vector<double> ref_160 = ref_85;
    std::vector<double> ref_86(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_86[i] = ref_157[i] * ref_160[i];
    std::vector<double> ref_161 = ref_86;
    std::vector<double> ref_87(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_87[i] = ref_45[i] * ref_53[i];
    std::vector<double> ref_162 = ref_87;
    std::vector<double> ref_88(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_88[i] = ref_161[i] * ref_162[i];
    std::vector<double> ref_163 = ref_88;
    std::vector<double> ref_89(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_89[i] = ref_41[i] * ref_163[i];
    std::vector<double> ref_164 = ref_89;
    std::vector<double> ref_90(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_90[i] = ref_156[i] * ref_164[i];
    std::vector<double> ref_165 = ref_90;
    std::vector<double> ref_91(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_91[i] = ref_29[i] * ref_42[i];
    std::vector<double> ref_166 = ref_91;
    std::vector<double> ref_92(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_92[i] = ref_51[i] - ref_54[i];
    std::vector<double> ref_93(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_93[i] = ref_166[i] + ref_92[i];
    std::vector<double> ref_94(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_94[i] = ref_165[i] * ref_93[i];
    std::vector<double> ref_167 = ref_94;
    std::vector<double> ref_95(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_95[i] = ref_39[i] + ref_49[i];
    std::vector<double> ref_96(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_96[i] = ref_43[i] * ref_95[i];
    std::vector<double> ref_168 = ref_96;
    std::vector<double> ref_97(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_97[i] = ref_21[i] * ref_48[i];
    std::vector<double> ref_169 = ref_97;
    std::vector<double> ref_98(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_98[i] = ref_168[i] * ref_169[i];
    std::vector<double> ref_170 = ref_98;
    std::vector<double> ref_99(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_99[i] = ref_167[i] * ref_170[i];
    std::vector<double> ref_171 = ref_99;
    std::vector<double> ref_100(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_100[i] = ref_30[i] - ref_56[i];
    std::vector<double> ref_101(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_101[i] = ref_171[i] - ref_100[i];
    std::vector<double> ref_102(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_102[i] = ref_14[i] + ref_101[i];
    std::vector<double> ref_103(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_103[i] = ref_32[i] - ref_31[i];
    std::vector<double> ref_104(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_104[i] = ref_24[i] + ref_27[i];
    std::vector<double> ref_105(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_105[i] = ref_103[i] * ref_104[i];
    std::vector<double> ref_172 = ref_105;
    std::vector<double> ref_106(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_106[i] = ref_23[i] * ref_28[i];
    std::vector<double> ref_173 = ref_106;
    std::vector<double> ref_107(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_107[i] = ref_172[i] * ref_173[i];
    std::vector<double> ref_174 = ref_107;
    std::vector<double> ref_108(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_108[i] = ref_47[i] + ref_174[i];
    std::vector<double> ref_109(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_109[i] = ref_102[i] * ref_108[i];
    std::vector<double> ref_175 = ref_109;
    std::vector<double> ref_110(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_110[i] = ref_12[i] + ref_175[i];
    std::vector<double> ref_111(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_111[i] = ref_77[i] * ref_110[i];
    std::vector<double> ref_176 = ref_111;
    std::vector<double> ref_112(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_112[i] = ref_3[i] + ref_176[i];
    std::vector<double> ref_113(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_113[i] = ref_112[i] - ref_2[i];
    std::vector<double> ref_114(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_114[i] = ref_60[i] + ref_113[i];
    std::vector<double> ref_115(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_115[i] = ref_37[i] - ref_1[i];
    std::vector<double> ref_116(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_116[i] = ref_36[i] + ref_115[i];
    std::vector<double> ref_117(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_117[i] = ref_114[i] - ref_116[i];
    std::vector<double> ref_118(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_118[i] = ref_117[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_119(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_119[i] = ref_118[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_120(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_120[i] = ref_119[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_121(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_121[i] = ref_120[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_122(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_122[i] = ref_121[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_123(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_123[i] = ref_122[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_124(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_124[i] = ref_123[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_125(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_125[i] = ref_124[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_126(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_126[i] = ref_125[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_127(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_127[i] = ref_117[i] * ref_126[i];
    std::vector<double> ref_177 = ref_127;
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c78"] = ref_177;
    bool precision_checked = true;

    cudaDeviceSynchronize();
    auto t_start = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < repetitions; ++rep) {
        fhe(encryptedInputs, encodedInputs, encryptedOutputs, encodedOutputs, context, encoder, encryptor, ops, relin_key, galois_keys, scale);
    }
    cudaDeviceSynchronize();
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_end - t_start).count();
    double compute_ms = elapsed / repetitions;

    cudaDeviceSynchronize();
    auto t_dec_start = std::chrono::high_resolution_clock::now();
    double max_abs_error = 0.0;
    for (auto& [name, ct] : encryptedOutputs) {
        heongpu::Plaintext<SCHEME> pt_out(context);
        decryptor.decrypt(pt_out, ct);

        std::vector<double> out;
        encoder.decode(out, pt_out);

        std::cout << name << ": [" << out[0] << ", " << out[1] << ", " << out[2] << ", ...]\n";
        if (precision_checked && expectedOutputs.count(name)) {
            for (std::size_t i = 0; i < out.size() && i < expectedOutputs[name].size(); ++i) {
                double diff = std::abs(static_cast<double>(out[i]) - expectedOutputs[name][i]);
                if (diff > max_abs_error) max_abs_error = diff;
            }
        }
    }
    cudaDeviceSynchronize();
    auto t_dec_end = std::chrono::high_resolution_clock::now();
    double decrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_dec_end - t_dec_start).count();

    std::cout << "circuit_execution_time_(ms): " << compute_ms << "\n";
    std::cout << "galois_keys_generation_time_(ms): " << keys_elapsed << "\n";
    std::cout << "total_execution_time_(ms): " << (compute_ms + keys_elapsed) << "\n";
    int level_start = (SCHEME == heongpu::Scheme::CKKS) ? static_cast<int>(q_bits.size()) - 1 : 0;
    int level_end = -1;
    for (auto& [name, ct] : encryptedOutputs) {
        level_end = ct.level();
        break;
    }
    std::string max_err_json = precision_checked ? std::to_string(max_abs_error) : "null";
    std::cout << "BENCHMARK_METRICS {\"repetitions\":" << repetitions
              << ",\"encrypt_ms\":" << std::fixed << std::setprecision(3) << encrypt_ms
              << ",\"compute_ms\":" << compute_ms
              << ",\"decrypt_ms\":" << decrypt_ms
              << ",\"galois_keys\":" << rotations.size()
              << ",\"bootstrap_count\":0"
              << ",\"level_start\":" << level_start
              << ",\"level_end\":" << level_end
              << ",\"max_abs_error\":" << max_err_json
              << ",\"precision_checked\":" << (precision_checked ? "true" : "false")
              << "}\n";

    cudaDeviceSynchronize();
    sampler.stop();
    std::cout << "peak_gpu_memory_(MB): "
              << sampler.peak_used.load() / (1024.0 * 1024.0) << "\n";

    return 0;
}
