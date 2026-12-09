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

    // c61 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c61 = encryptedInputs.at("c73");
    // c60 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c60 = encryptedInputs.at("c65");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c33");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c29");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c66");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c25");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c7");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c16");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c4");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c31");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c35");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c5");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c72");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c30");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c8");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c9");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c2");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c52");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c77");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c26");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c11");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c24");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c27");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c18");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c78");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c22");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c76");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c10");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c34");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c51");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c45");
    heongpu::Plaintext<SCHEME>& p30 = encodedInputs.at("p12");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c32");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c57");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c28");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c36");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c1");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c6");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c49");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c37");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c38");
    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c19");
    // c41 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c41 = encryptedInputs.at("c47");
    // c42 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c42 = encryptedInputs.at("c41");
    // c43 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c43 = encryptedInputs.at("c17");
    // c44 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c44 = encryptedInputs.at("c39");
    // c45 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c45 = encryptedInputs.at("c0");
    // c46 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c46 = encryptedInputs.at("c40");
    // c47 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c47 = encryptedInputs.at("c42");
    // c48 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c48 = encryptedInputs.at("c44");
    // c49 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c49 = encryptedInputs.at("c46");
    // c50 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c50 = encryptedInputs.at("c53");
    // c51 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c51 = encryptedInputs.at("c54");
    // c52 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c52 = encryptedInputs.at("c55");
    // c53 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c53 = encryptedInputs.at("c56");
    // c54 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c54 = encryptedInputs.at("c71");
    // c55 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c55 = encryptedInputs.at("c61");
    // c56 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c56 = encryptedInputs.at("c48");
    // c57 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c57 = encryptedInputs.at("c43");
    // c58 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c58 = encryptedInputs.at("c64");
    // c59 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c59 = encryptedInputs.at("c70");
    // FHE Operations
    at_same_level(ops, c35, c45, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c15, c35, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c10, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    at_same_level(ops, c3, c10, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c17, c25, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c36, c20, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c17, c36, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    c36 = c3;
    at_same_level(ops, c36, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c36, p30, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    ops.negate_inplace(c36);
    at_same_level(ops, c36, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c36);
    ops.negate_inplace(c6);
    at_same_level(ops, c24, c43, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c6, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    at_same_level(ops, c40, c6, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c36, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c36, relin_key);
    ops.rescale_inplace(c36);
    ops.negate_inplace(c8);
    at_same_level(ops, c8, c36, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c41, c56, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c41, relin_key);
    ops.rescale_inplace(c41);
    at_same_level(ops, c48, c57, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c13, c48, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c47, c13, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c47, relin_key);
    ops.rescale_inplace(c47);
    at_same_level(ops, c42, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c42, relin_key);
    ops.rescale_inplace(c42);
    ops.negate_inplace(c44);
    at_same_level(ops, c44, c42, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c38, c39, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c38, relin_key);
    ops.rescale_inplace(c38);
    at_same_level(ops, c44, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c44, relin_key);
    ops.rescale_inplace(c44);
    c13 = c47;
    at_same_level(ops, c13, c44, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    at_same_level(ops, c21, c34, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c21, relin_key);
    ops.rescale_inplace(c21);
    c48 = c13;
    at_same_level(ops, c48, c21, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c48, relin_key);
    ops.rescale_inplace(c48);
    at_same_level(ops, c49, c48, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c49, relin_key);
    ops.rescale_inplace(c49);
    c40 = c41;
    at_same_level(ops, c40, c49, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c40, relin_key);
    ops.rescale_inplace(c40);
    at_same_level(ops, c11, c29, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    at_same_level(ops, c31, c22, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c31, c11, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c31, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c31, relin_key);
    ops.rescale_inplace(c31);
    at_same_level(ops, c18, c28, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c33, c18, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c33, relin_key);
    ops.rescale_inplace(c33);
    at_same_level(ops, c2, c5, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c2, relin_key);
    ops.rescale_inplace(c2);
    c18 = c33;
    at_same_level(ops, c18, c2, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    c24 = c31;
    at_same_level(ops, c24, c18, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    at_same_level(ops, c26, c4, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c26);
    at_same_level(ops, c26, c24, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c37, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c53, c52, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c50, c51, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c53, c50, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c53, relin_key);
    ops.rescale_inplace(c53);
    at_same_level(ops, c12, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    c50 = c53;
    at_same_level(ops, c50, c12, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c50, relin_key);
    ops.rescale_inplace(c50);
    at_same_level(ops, c32, c50, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c37, c32, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c37, relin_key);
    ops.rescale_inplace(c37);
    at_same_level(ops, c8, c37, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c8, relin_key);
    ops.rescale_inplace(c8);
    c32 = c8;
    at_same_level(ops, c32, c55, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c32, c15, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c60, c58, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c27, c60, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c32, c27, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c19, c54, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c23);
    at_same_level(ops, c17, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c3, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c59, c6, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c3, c59, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    at_same_level(ops, c19, c3, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c19);
    at_same_level(ops, c61, c19, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c61);
    at_same_level(ops, c1, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c9, c50, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c9, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c1, relin_key);
    ops.rescale_inplace(c1);
    at_same_level(ops, c7, c1, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c61, c7, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c61, relin_key);
    ops.rescale_inplace(c61);
    ops.negate_inplace(c55);
    at_same_level(ops, c55, c61, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c15, c55, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c15, c27, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    at_same_level(ops, c32, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);

    // Store outputs
    encryptedOutputs["c94"] = c32;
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
        encryptedInputs["c22"] = ct;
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
        encryptedInputs["c54"] = ct;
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
        encryptedInputs["c56"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c57"] = ct;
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
        encryptedInputs["c61"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c64"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c65"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c66"] = ct;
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
        encryptedInputs["c70"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c71"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c72"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c73"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c76"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c77"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c78"] = ct;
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
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p12"] = pt;
    }
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    bool precision_checked = false;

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
