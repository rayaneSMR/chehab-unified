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
    return {};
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

    // c104 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c104 = encryptedInputs.at("c58");
    // c103 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c103 = encryptedInputs.at("c56");
    // c102 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c102 = encryptedInputs.at("c101");
    // c101 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c101 = encryptedInputs.at("c55");
    // c100 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c100 = encryptedInputs.at("c54");
    // c99 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c99 = encryptedInputs.at("c53");
    // c98 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c98 = encryptedInputs.at("c46");
    // c97 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c97 = encryptedInputs.at("c89");
    // c96 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c96 = encryptedInputs.at("c44");
    // c95 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c95 = encryptedInputs.at("c63");
    // c94 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c94 = encryptedInputs.at("c42");
    // c93 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c93 = encryptedInputs.at("c23");
    // c92 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c92 = encryptedInputs.at("c99");
    // c91 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c91 = encryptedInputs.at("c50");
    // c90 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c90 = encryptedInputs.at("c14");
    // c89 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c89 = encryptedInputs.at("c97");
    // c88 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c88 = encryptedInputs.at("c40");
    // c87 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c87 = encryptedInputs.at("c0");
    // c86 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c86 = encryptedInputs.at("c39");
    // c85 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c85 = encryptedInputs.at("c17");
    // c84 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c84 = encryptedInputs.at("c41");
    // c83 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c83 = encryptedInputs.at("c47");
    // c82 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c82 = encryptedInputs.at("c19");
    // c81 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c81 = encryptedInputs.at("c38");
    // c80 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c80 = encryptedInputs.at("c37");
    // c79 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c79 = encryptedInputs.at("c15");
    // c78 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c78 = encryptedInputs.at("c80");
    // c77 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c77 = encryptedInputs.at("c49");
    // c76 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c76 = encryptedInputs.at("c6");
    // c75 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c75 = encryptedInputs.at("c1");
    // c74 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c74 = encryptedInputs.at("c86");
    // c73 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c73 = encryptedInputs.at("c36");
    // c72 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c72 = encryptedInputs.at("c28");
    // c71 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c71 = encryptedInputs.at("c51");
    // c70 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c70 = encryptedInputs.at("c34");
    // c69 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c69 = encryptedInputs.at("c31");
    // c68 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c68 = encryptedInputs.at("c4");
    // c67 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c67 = encryptedInputs.at("c16");
    // c66 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c66 = encryptedInputs.at("c52");
    // c65 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c65 = encryptedInputs.at("c88");
    // c64 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c64 = encryptedInputs.at("c45");
    // c63 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c63 = encryptedInputs.at("c30");
    // c62 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c62 = encryptedInputs.at("c72");
    // c61 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c61 = encryptedInputs.at("c25");
    // c60 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c60 = encryptedInputs.at("c43");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c94");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c59");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c75");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c60");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c61");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c71");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c62");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c65");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c73");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c66");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c68");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c69");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c70");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c92");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c74");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c76");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c103");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c98");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c96");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c95");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c102");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c93");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c91");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c90");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c84");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c83");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c82");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c81");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c77");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c26");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c11");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c27");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c87");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c18");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c78");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c22");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c10");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c24");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c85");
    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c21");
    // c41 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c41 = encryptedInputs.at("c35");
    // c42 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c42 = encryptedInputs.at("c33");
    // c43 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c43 = encryptedInputs.at("c29");
    // c44 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c44 = encryptedInputs.at("c2");
    // c45 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c45 = encryptedInputs.at("c9");
    // c46 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c46 = encryptedInputs.at("c32");
    // c47 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c47 = encryptedInputs.at("c57");
    // c48 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c48 = encryptedInputs.at("c67");
    // c49 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c49 = encryptedInputs.at("c8");
    // c50 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c50 = encryptedInputs.at("c12");
    // c51 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c51 = encryptedInputs.at("c3");
    // c52 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c52 = encryptedInputs.at("c20");
    // c53 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c53 = encryptedInputs.at("c79");
    // c54 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c54 = encryptedInputs.at("c5");
    // c55 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c55 = encryptedInputs.at("c100");
    // c56 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c56 = encryptedInputs.at("c13");
    // c57 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c57 = encryptedInputs.at("c7");
    // c58 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c58 = encryptedInputs.at("c64");
    // c59 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c59 = encryptedInputs.at("c48");
    // FHE Operations
    ops.negate_inplace(c1);
    at_same_level(ops, c5, c1, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c55, c102, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c55, relin_key);
    ops.rescale_inplace(c55);
    ops.negate_inplace(c92);
    at_same_level(ops, c92, c55, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c3);
    ops.negate_inplace(c4);
    at_same_level(ops, c3, c4, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c29, c6, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c16, c7, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c8, c16, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c29, c8, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c29, relin_key);
    ops.rescale_inplace(c29);
    at_same_level(ops, c65, c33, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c74, c65, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c74, relin_key);
    ops.rescale_inplace(c74);
    ops.negate_inplace(c39);
    at_same_level(ops, c39, c74, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c97, c39, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c97, relin_key);
    ops.rescale_inplace(c97);
    at_same_level(ops, c10, c11, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c12, c10, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    at_same_level(ops, c53, c78, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c53, relin_key);
    ops.rescale_inplace(c53);
    c10 = c12;
    at_same_level(ops, c10, c53, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    at_same_level(ops, c9, c10, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c9, c97, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    ops.negate_inplace(c35);
    at_same_level(ops, c35, c9, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c35, c29, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c35, relin_key);
    ops.rescale_inplace(c35);
    at_same_level(ops, c3, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    at_same_level(ops, c13, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    at_same_level(ops, c15, c21, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c27, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c27, relin_key);
    ops.rescale_inplace(c27);
    at_same_level(ops, c62, c24, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c17, c62, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c17);
    at_same_level(ops, c17, c27, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c17, c13, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    c15 = c3;
    at_same_level(ops, c15, c17, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c15, relin_key);
    ops.rescale_inplace(c15);
    at_same_level(ops, c89, c15, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c20, c48, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    at_same_level(ops, c58, c95, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c22, c58, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    c58 = c20;
    at_same_level(ops, c58, c22, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c58, relin_key);
    ops.rescale_inplace(c58);
    at_same_level(ops, c19, c58, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c19, relin_key);
    ops.rescale_inplace(c19);
    at_same_level(ops, c18, c19, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c23, c25, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c26);
    at_same_level(ops, c23, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c103, c101, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c47, c103, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c104, c47, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c104, relin_key);
    ops.rescale_inplace(c104);
    at_same_level(ops, c28, c104, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c28, c100, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c23, c28, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c66, c99, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c71, c91, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c71, relin_key);
    ops.rescale_inplace(c71);
    at_same_level(ops, c66, c71, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c59, c83, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c77, c59, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c98, c64, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c77, c98, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c77, relin_key);
    ops.rescale_inplace(c77);
    at_same_level(ops, c96, c60, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c96, c94, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c86, c88, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c84, c86, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c96, c84, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c96, relin_key);
    ops.rescale_inplace(c96);
    at_same_level(ops, c81, c80, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c81, c96, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c81, c77, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c81, relin_key);
    ops.rescale_inplace(c81);
    ops.negate_inplace(c73);
    ops.negate_inplace(c73);
    at_same_level(ops, c73, c81, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c41, c70, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c41, relin_key);
    ops.rescale_inplace(c41);
    at_same_level(ops, c73, c41, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c66, c73, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c23, c66, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    at_same_level(ops, c18, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c89, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c2, c89, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c46, c69, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c43, c63, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c46, c43, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c32, c30, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c61, c32, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c61, relin_key);
    ops.rescale_inplace(c61);
    at_same_level(ops, c38, c93, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c40, c52, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c36, c40, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c38, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c38, relin_key);
    ops.rescale_inplace(c38);
    ops.negate_inplace(c82);
    at_same_level(ops, c82, c38, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c82, c61, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c82, relin_key);
    ops.rescale_inplace(c82);
    ops.negate_inplace(c34);
    at_same_level(ops, c34, c82, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c67, c79, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c85, c67, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c90, c85, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c90, relin_key);
    ops.rescale_inplace(c90);
    at_same_level(ops, c50, c56, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c50, c90, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c50, relin_key);
    ops.rescale_inplace(c50);
    at_same_level(ops, c31, c37, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c31);
    at_same_level(ops, c31, c50, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c34, c31, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c72, c34, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c45, c49, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c57, c45, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c54, c68, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    ops.negate_inplace(c54);
    at_same_level(ops, c76, c54, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c75, c87, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c44, c75, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
    at_same_level(ops, c51, c44, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c76, c51, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c76, relin_key);
    ops.rescale_inplace(c76);
    at_same_level(ops, c57, c76, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c72, c57, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c72, relin_key);
    ops.rescale_inplace(c72);
    at_same_level(ops, c46, c72, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c42, c46, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c2, c42, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c2, relin_key);
    ops.rescale_inplace(c2);
    at_same_level(ops, c92, c2, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c5, c92, [&](auto& a, auto& b) { ops.add_inplace(a, b); });

    // Store outputs
    encryptedOutputs["c104"] = c5;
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
    std::vector<int> q_bits = {55, 40, 40, 40, 40, 40, 40, 40, 40};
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
        encryptedInputs["c100"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c101"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c102"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c103"] = ct;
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
        encryptedInputs["c3"] = ct;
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
        encryptedInputs["c61"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c62"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c63"] = ct;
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
        encryptedInputs["c67"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c68"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c69"] = ct;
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
        encryptedInputs["c74"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c75"] = ct;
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
        encryptedInputs["c79"] = ct;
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
        encryptedInputs["c80"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c81"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c82"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c83"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c84"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c85"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c86"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c87"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c88"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c89"] = ct;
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
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c90"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c91"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c92"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c93"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c94"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c95"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c96"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c97"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c98"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c99"] = ct;
    }
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

    std::vector<double> ref_104 = values;
    std::vector<double> ref_103 = values;
    std::vector<double> ref_102 = values;
    std::vector<double> ref_101 = values;
    std::vector<double> ref_100 = values;
    std::vector<double> ref_99 = values;
    std::vector<double> ref_98 = values;
    std::vector<double> ref_97 = values;
    std::vector<double> ref_96 = values;
    std::vector<double> ref_95 = values;
    std::vector<double> ref_94 = values;
    std::vector<double> ref_93 = values;
    std::vector<double> ref_92 = values;
    std::vector<double> ref_91 = values;
    std::vector<double> ref_90 = values;
    std::vector<double> ref_89 = values;
    std::vector<double> ref_88 = values;
    std::vector<double> ref_87 = values;
    std::vector<double> ref_86 = values;
    std::vector<double> ref_85 = values;
    std::vector<double> ref_84 = values;
    std::vector<double> ref_83 = values;
    std::vector<double> ref_82 = values;
    std::vector<double> ref_81 = values;
    std::vector<double> ref_80 = values;
    std::vector<double> ref_79 = values;
    std::vector<double> ref_78 = values;
    std::vector<double> ref_77 = values;
    std::vector<double> ref_76 = values;
    std::vector<double> ref_75 = values;
    std::vector<double> ref_74 = values;
    std::vector<double> ref_73 = values;
    std::vector<double> ref_72 = values;
    std::vector<double> ref_71 = values;
    std::vector<double> ref_70 = values;
    std::vector<double> ref_69 = values;
    std::vector<double> ref_68 = values;
    std::vector<double> ref_67 = values;
    std::vector<double> ref_66 = values;
    std::vector<double> ref_65 = values;
    std::vector<double> ref_64 = values;
    std::vector<double> ref_63 = values;
    std::vector<double> ref_62 = values;
    std::vector<double> ref_61 = values;
    std::vector<double> ref_60 = values;
    std::vector<double> ref_29 = values;
    std::vector<double> ref_28 = values;
    std::vector<double> ref_27 = values;
    std::vector<double> ref_26 = values;
    std::vector<double> ref_25 = values;
    std::vector<double> ref_24 = values;
    std::vector<double> ref_23 = values;
    std::vector<double> ref_22 = values;
    std::vector<double> ref_21 = values;
    std::vector<double> ref_20 = values;
    std::vector<double> ref_19 = values;
    std::vector<double> ref_18 = values;
    std::vector<double> ref_17 = values;
    std::vector<double> ref_16 = values;
    std::vector<double> ref_15 = values;
    std::vector<double> ref_14 = values;
    std::vector<double> ref_1 = values;
    std::vector<double> ref_2 = values;
    std::vector<double> ref_3 = values;
    std::vector<double> ref_4 = values;
    std::vector<double> ref_5 = values;
    std::vector<double> ref_6 = values;
    std::vector<double> ref_7 = values;
    std::vector<double> ref_8 = values;
    std::vector<double> ref_9 = values;
    std::vector<double> ref_10 = values;
    std::vector<double> ref_11 = values;
    std::vector<double> ref_12 = values;
    std::vector<double> ref_13 = values;
    std::vector<double> ref_30 = values;
    std::vector<double> ref_31 = values;
    std::vector<double> ref_32 = values;
    std::vector<double> ref_33 = values;
    std::vector<double> ref_34 = values;
    std::vector<double> ref_35 = values;
    std::vector<double> ref_36 = values;
    std::vector<double> ref_37 = values;
    std::vector<double> ref_38 = values;
    std::vector<double> ref_39 = values;
    std::vector<double> ref_40 = values;
    std::vector<double> ref_41 = values;
    std::vector<double> ref_42 = values;
    std::vector<double> ref_43 = values;
    std::vector<double> ref_44 = values;
    std::vector<double> ref_45 = values;
    std::vector<double> ref_46 = values;
    std::vector<double> ref_47 = values;
    std::vector<double> ref_48 = values;
    std::vector<double> ref_49 = values;
    std::vector<double> ref_50 = values;
    std::vector<double> ref_51 = values;
    std::vector<double> ref_52 = values;
    std::vector<double> ref_53 = values;
    std::vector<double> ref_54 = values;
    std::vector<double> ref_55 = values;
    std::vector<double> ref_56 = values;
    std::vector<double> ref_57 = values;
    std::vector<double> ref_58 = values;
    std::vector<double> ref_59 = values;
    std::vector<double> ref_106(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_106[i] = -ref_1[i];
    std::vector<double> ref_107(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_107[i] = ref_5[i] + ref_106[i];
    std::vector<double> ref_108(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_108[i] = ref_55[i] * ref_102[i];
    std::vector<double> ref_249 = ref_108;
    std::vector<double> ref_109(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_109[i] = ref_249[i] - ref_92[i];
    std::vector<double> ref_110(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_110[i] = -ref_3[i];
    std::vector<double> ref_111(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_111[i] = -ref_4[i];
    std::vector<double> ref_112(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_112[i] = ref_110[i] - ref_111[i];
    std::vector<double> ref_113(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_113[i] = ref_29[i] - ref_6[i];
    std::vector<double> ref_114(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_114[i] = ref_16[i] - ref_7[i];
    std::vector<double> ref_115(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_115[i] = ref_8[i] + ref_114[i];
    std::vector<double> ref_116(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_116[i] = ref_113[i] * ref_115[i];
    std::vector<double> ref_250 = ref_116;
    std::vector<double> ref_117(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_117[i] = ref_65[i] - ref_33[i];
    std::vector<double> ref_118(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_118[i] = ref_74[i] * ref_117[i];
    std::vector<double> ref_251 = ref_118;
    std::vector<double> ref_119(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_119[i] = ref_251[i] - ref_39[i];
    std::vector<double> ref_120(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_120[i] = ref_97[i] * ref_119[i];
    std::vector<double> ref_252 = ref_120;
    std::vector<double> ref_121(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_121[i] = ref_10[i] - ref_11[i];
    std::vector<double> ref_122(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_122[i] = ref_12[i] * ref_121[i];
    std::vector<double> ref_253 = ref_122;
    std::vector<double> ref_123(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_123[i] = ref_53[i] * ref_78[i];
    std::vector<double> ref_254 = ref_123;
    std::vector<double> ref_124(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_124[i] = ref_253[i] * ref_254[i];
    std::vector<double> ref_255 = ref_124;
    std::vector<double> ref_125(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_125[i] = ref_9[i] + ref_255[i];
    std::vector<double> ref_126(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_126[i] = ref_252[i] * ref_125[i];
    std::vector<double> ref_256 = ref_126;
    std::vector<double> ref_127(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_127[i] = ref_256[i] - ref_35[i];
    std::vector<double> ref_128(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_128[i] = ref_250[i] * ref_127[i];
    std::vector<double> ref_257 = ref_128;
    std::vector<double> ref_129(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_129[i] = ref_112[i] * ref_257[i];
    std::vector<double> ref_258 = ref_129;
    std::vector<double> ref_130(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_130[i] = ref_13[i] * ref_14[i];
    std::vector<double> ref_259 = ref_130;
    std::vector<double> ref_131(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_131[i] = ref_15[i] - ref_21[i];
    std::vector<double> ref_132(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_132[i] = ref_27[i] * ref_131[i];
    std::vector<double> ref_260 = ref_132;
    std::vector<double> ref_133(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_133[i] = ref_62[i] - ref_24[i];
    std::vector<double> ref_134(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_134[i] = ref_17[i] + ref_133[i];
    std::vector<double> ref_135(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_135[i] = ref_260[i] - ref_134[i];
    std::vector<double> ref_136(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_136[i] = ref_259[i] * ref_135[i];
    std::vector<double> ref_261 = ref_136;
    std::vector<double> ref_137(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_137[i] = ref_258[i] * ref_261[i];
    std::vector<double> ref_262 = ref_137;
    std::vector<double> ref_138(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_138[i] = ref_89[i] + ref_262[i];
    std::vector<double> ref_139(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_139[i] = ref_20[i] * ref_48[i];
    std::vector<double> ref_263 = ref_139;
    std::vector<double> ref_140(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_140[i] = ref_58[i] - ref_95[i];
    std::vector<double> ref_141(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_141[i] = ref_22[i] * ref_140[i];
    std::vector<double> ref_264 = ref_141;
    std::vector<double> ref_142(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_142[i] = ref_263[i] * ref_264[i];
    std::vector<double> ref_265 = ref_142;
    std::vector<double> ref_143(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_143[i] = ref_19[i] * ref_265[i];
    std::vector<double> ref_266 = ref_143;
    std::vector<double> ref_144(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_144[i] = ref_18[i] - ref_266[i];
    std::vector<double> ref_145(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_145[i] = ref_23[i] - ref_25[i];
    std::vector<double> ref_146(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_146[i] = -ref_26[i];
    std::vector<double> ref_147(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_147[i] = ref_145[i] + ref_146[i];
    std::vector<double> ref_148(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_148[i] = ref_103[i] - ref_101[i];
    std::vector<double> ref_149(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_149[i] = ref_47[i] + ref_148[i];
    std::vector<double> ref_150(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_150[i] = ref_104[i] * ref_149[i];
    std::vector<double> ref_267 = ref_150;
    std::vector<double> ref_151(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_151[i] = ref_28[i] + ref_267[i];
    std::vector<double> ref_152(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_152[i] = ref_151[i] - ref_100[i];
    std::vector<double> ref_153(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_153[i] = ref_147[i] + ref_152[i];
    std::vector<double> ref_154(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_154[i] = ref_66[i] + ref_99[i];
    std::vector<double> ref_155(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_155[i] = ref_71[i] * ref_91[i];
    std::vector<double> ref_268 = ref_155;
    std::vector<double> ref_156(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_156[i] = ref_154[i] + ref_268[i];
    std::vector<double> ref_157(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_157[i] = ref_59[i] - ref_83[i];
    std::vector<double> ref_158(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_158[i] = ref_77[i] - ref_157[i];
    std::vector<double> ref_159(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_159[i] = ref_98[i] - ref_64[i];
    std::vector<double> ref_160(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_160[i] = ref_158[i] * ref_159[i];
    std::vector<double> ref_269 = ref_160;
    std::vector<double> ref_161(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_161[i] = ref_96[i] - ref_60[i];
    std::vector<double> ref_162(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_162[i] = ref_161[i] - ref_94[i];
    std::vector<double> ref_163(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_163[i] = ref_86[i] + ref_88[i];
    std::vector<double> ref_164(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_164[i] = ref_84[i] - ref_163[i];
    std::vector<double> ref_165(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_165[i] = ref_162[i] * ref_164[i];
    std::vector<double> ref_270 = ref_165;
    std::vector<double> ref_166(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_166[i] = ref_81[i] - ref_80[i];
    std::vector<double> ref_167(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_167[i] = ref_270[i] + ref_166[i];
    std::vector<double> ref_168(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_168[i] = ref_269[i] * ref_167[i];
    std::vector<double> ref_271 = ref_168;
    std::vector<double> ref_169(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_169[i] = -ref_73[i];
    std::vector<double> ref_170(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_170[i] = ref_271[i] - ref_169[i];
    std::vector<double> ref_171(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_171[i] = ref_41[i] * ref_70[i];
    std::vector<double> ref_272 = ref_171;
    std::vector<double> ref_172(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_172[i] = ref_170[i] + ref_272[i];
    std::vector<double> ref_173(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_173[i] = ref_156[i] + ref_172[i];
    std::vector<double> ref_174(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_174[i] = ref_153[i] * ref_173[i];
    std::vector<double> ref_273 = ref_174;
    std::vector<double> ref_175(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_175[i] = ref_144[i] + ref_273[i];
    std::vector<double> ref_176(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_176[i] = ref_138[i] + ref_175[i];
    std::vector<double> ref_177(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_177[i] = ref_2[i] + ref_176[i];
    std::vector<double> ref_178(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_178[i] = ref_46[i] - ref_69[i];
    std::vector<double> ref_179(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_179[i] = ref_43[i] + ref_63[i];
    std::vector<double> ref_180(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_180[i] = ref_178[i] + ref_179[i];
    std::vector<double> ref_181(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_181[i] = ref_32[i] - ref_30[i];
    std::vector<double> ref_182(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_182[i] = ref_61[i] * ref_181[i];
    std::vector<double> ref_274 = ref_182;
    std::vector<double> ref_183(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_183[i] = ref_38[i] - ref_93[i];
    std::vector<double> ref_184(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_184[i] = ref_40[i] + ref_52[i];
    std::vector<double> ref_185(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_185[i] = ref_36[i] + ref_184[i];
    std::vector<double> ref_186(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_186[i] = ref_183[i] * ref_185[i];
    std::vector<double> ref_275 = ref_186;
    std::vector<double> ref_187(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_187[i] = ref_275[i] - ref_82[i];
    std::vector<double> ref_188(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_188[i] = ref_274[i] * ref_187[i];
    std::vector<double> ref_276 = ref_188;
    std::vector<double> ref_189(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_189[i] = -ref_34[i];
    std::vector<double> ref_190(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_190[i] = ref_276[i] + ref_189[i];
    std::vector<double> ref_191(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_191[i] = ref_67[i] + ref_79[i];
    std::vector<double> ref_192(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_192[i] = ref_85[i] + ref_191[i];
    std::vector<double> ref_193(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_193[i] = ref_90[i] * ref_192[i];
    std::vector<double> ref_277 = ref_193;
    std::vector<double> ref_194(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_194[i] = ref_50[i] + ref_56[i];
    std::vector<double> ref_195(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_195[i] = ref_277[i] * ref_194[i];
    std::vector<double> ref_278 = ref_195;
    std::vector<double> ref_196(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_196[i] = ref_31[i] + ref_37[i];
    std::vector<double> ref_197(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_197[i] = ref_278[i] - ref_196[i];
    std::vector<double> ref_198(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_198[i] = ref_190[i] + ref_197[i];
    std::vector<double> ref_199(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_199[i] = ref_72[i] + ref_198[i];
    std::vector<double> ref_200(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_200[i] = ref_45[i] - ref_49[i];
    std::vector<double> ref_201(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_201[i] = ref_57[i] + ref_200[i];
    std::vector<double> ref_202(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_202[i] = ref_54[i] - ref_68[i];
    std::vector<double> ref_203(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_203[i] = -ref_202[i];
    std::vector<double> ref_204(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_204[i] = ref_76[i] + ref_203[i];
    std::vector<double> ref_205(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_205[i] = ref_75[i] + ref_87[i];
    std::vector<double> ref_206(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_206[i] = ref_44[i] - ref_205[i];
    std::vector<double> ref_207(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_207[i] = ref_51[i] + ref_206[i];
    std::vector<double> ref_208(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_208[i] = ref_204[i] * ref_207[i];
    std::vector<double> ref_279 = ref_208;
    std::vector<double> ref_209(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_209[i] = ref_201[i] + ref_279[i];
    std::vector<double> ref_210(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_210[i] = ref_199[i] * ref_209[i];
    std::vector<double> ref_280 = ref_210;
    std::vector<double> ref_211(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_211[i] = ref_180[i] + ref_280[i];
    std::vector<double> ref_212(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_212[i] = ref_42[i] + ref_211[i];
    std::vector<double> ref_213(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_213[i] = ref_177[i] * ref_212[i];
    std::vector<double> ref_281 = ref_213;
    std::vector<double> ref_214(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_214[i] = ref_109[i] + ref_281[i];
    std::vector<double> ref_215(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_215[i] = ref_107[i] + ref_214[i];
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c104"] = ref_215;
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
