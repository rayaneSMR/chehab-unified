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

    // c45 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c45 = encryptedInputs.at("c26");
    // c44 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c44 = encryptedInputs.at("c11");
    // c43 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c43 = encryptedInputs.at("c27");
    // c42 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c42 = encryptedInputs.at("c22");
    // c41 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c41 = encryptedInputs.at("c19");
    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c3");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c41");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c17");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c14");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c10");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c16");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c35");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c24");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c23");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c15");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c29");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c28");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c31");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c33");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c34");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c36");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c37");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c38");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c39");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c40");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c42");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c44");
    heongpu::Plaintext<SCHEME>& p2 = encodedInputs.at("p45");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c46");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c12");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c8");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c6");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c25");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c43");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c7");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c5");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c20");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c9");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c2");
    heongpu::Plaintext<SCHEME>& p24 = encodedInputs.at("p1");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c0");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c52");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c30");
    heongpu::Plaintext<SCHEME>& p28 = encodedInputs.at("p4");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c13");
    // FHE Operations
    heongpu::Ciphertext<SCHEME> c253(context);
    c253 = c35;
    ops.negate_inplace(c253);
    at_same_level(ops, c253, p24, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c48(context);
    c48 = c44;
    at_same_level(ops, c48, c253, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c48, relin_key);
    ops.rescale_inplace(c48);
    at_same_level(ops, c38, c253, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c38, relin_key);
    ops.rescale_inplace(c38);
    at_same_level(ops, c31, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c31, relin_key);
    ops.rescale_inplace(c31);
    heongpu::Ciphertext<SCHEME> c51(context);
    c51 = c38;
    at_same_level(ops, c51, c31, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c255(context);
    c255 = c37;
    ops.negate_inplace(c255);
    at_same_level(ops, c255, p24, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c51, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c51, relin_key);
    ops.rescale_inplace(c51);
    heongpu::Ciphertext<SCHEME> c257(context);
    c257 = c14;
    ops.negate_inplace(c257);
    at_same_level(ops, c257, p24, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c29, c257, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c29, relin_key);
    ops.rescale_inplace(c29);
    at_same_level(ops, c44, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c44, relin_key);
    ops.rescale_inplace(c44);
    heongpu::Ciphertext<SCHEME> c57(context);
    c57 = c29;
    at_same_level(ops, c57, c44, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c57, c37, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c57, relin_key);
    ops.rescale_inplace(c57);
    heongpu::Ciphertext<SCHEME> c59(context);
    c59 = c51;
    at_same_level(ops, c59, c57, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c59, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c59, relin_key);
    ops.rescale_inplace(c59);
    heongpu::Ciphertext<SCHEME> c61(context);
    c61 = c48;
    at_same_level(ops, c61, c59, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c36);
    at_same_level(ops, c36, p28, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c61, c36, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    c36 = c15;
    ops.negate_inplace(c36);
    at_same_level(ops, c36, p28, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c65(context);
    c65 = c23;
    at_same_level(ops, c65, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c65, relin_key);
    ops.rescale_inplace(c65);
    heongpu::Ciphertext<SCHEME> c263(context);
    c263 = c16;
    ops.negate_inplace(c263);
    at_same_level(ops, c263, p28, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c22, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    at_same_level(ops, c19, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c19, relin_key);
    ops.rescale_inplace(c19);
    heongpu::Ciphertext<SCHEME> c69(context);
    c69 = c22;
    at_same_level(ops, c69, c19, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c69, c263, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c69, relin_key);
    ops.rescale_inplace(c69);
    heongpu::Ciphertext<SCHEME> c265(context);
    c265 = c40;
    ops.negate_inplace(c265);
    at_same_level(ops, c265, p28, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c20, c265, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    at_same_level(ops, c23, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    heongpu::Ciphertext<SCHEME> c74(context);
    c74 = c20;
    at_same_level(ops, c74, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c74, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c74, relin_key);
    ops.rescale_inplace(c74);
    heongpu::Ciphertext<SCHEME> c76(context);
    c76 = c69;
    at_same_level(ops, c76, c74, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c76, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c76, relin_key);
    ops.rescale_inplace(c76);
    heongpu::Ciphertext<SCHEME> c78(context);
    c78 = c65;
    at_same_level(ops, c78, c76, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c25);
    at_same_level(ops, c25, p24, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c78, c25, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c61, c78, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c61, relin_key);
    ops.rescale_inplace(c61);
    at_same_level(ops, c21, c41, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    c78 = c13;
    at_same_level(ops, c78, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c78, relin_key);
    ops.rescale_inplace(c78);
    at_same_level(ops, c12, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    at_same_level(ops, c27, c37, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c27, relin_key);
    ops.rescale_inplace(c27);
    c41 = c12;
    at_same_level(ops, c41, c27, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c41, c253, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c41, relin_key);
    ops.rescale_inplace(c41);
    at_same_level(ops, c30, c257, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c30, relin_key);
    ops.rescale_inplace(c30);
    at_same_level(ops, c13, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    c25 = c30;
    at_same_level(ops, c25, c13, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c25, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c25, relin_key);
    ops.rescale_inplace(c25);
    heongpu::Ciphertext<SCHEME> c92(context);
    c92 = c41;
    at_same_level(ops, c92, c25, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c92, c37, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c92, relin_key);
    ops.rescale_inplace(c92);
    heongpu::Ciphertext<SCHEME> c94(context);
    c94 = c78;
    at_same_level(ops, c94, c92, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c43);
    at_same_level(ops, c43, p28, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c94, c43, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c45, c263, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c45, relin_key);
    ops.rescale_inplace(c45);
    at_same_level(ops, c17, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    c43 = c45;
    at_same_level(ops, c43, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c43, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c43, relin_key);
    ops.rescale_inplace(c43);
    at_same_level(ops, c33, c265, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c33, relin_key);
    ops.rescale_inplace(c33);
    heongpu::Ciphertext<SCHEME> c102(context);
    c102 = c32;
    at_same_level(ops, c102, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c102, relin_key);
    ops.rescale_inplace(c102);
    heongpu::Ciphertext<SCHEME> c103(context);
    c103 = c33;
    at_same_level(ops, c103, c102, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c103, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c103, relin_key);
    ops.rescale_inplace(c103);
    heongpu::Ciphertext<SCHEME> c105(context);
    c105 = c43;
    at_same_level(ops, c105, c103, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c105, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c105, relin_key);
    ops.rescale_inplace(c105);
    at_same_level(ops, c32, c263, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);
    heongpu::Ciphertext<SCHEME> c108(context);
    c108 = c105;
    at_same_level(ops, c108, c32, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c42);
    at_same_level(ops, c42, p24, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c108, c42, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c94, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c94, relin_key);
    ops.rescale_inplace(c94);
    ops.negate_inplace(c3);
    at_same_level(ops, c3, p2, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c39, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c39, relin_key);
    ops.rescale_inplace(c39);
    at_same_level(ops, c5, c37, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    c108 = c39;
    at_same_level(ops, c108, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c257, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c257, relin_key);
    ops.rescale_inplace(c257);
    at_same_level(ops, c6, c253, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    at_same_level(ops, c7, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    c108 = c6;
    at_same_level(ops, c108, c7, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c14, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    c108 = c257;
    at_same_level(ops, c108, c14, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c108, c263, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c4, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    at_same_level(ops, c9, c263, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    at_same_level(ops, c16, c34, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    c108 = c9;
    at_same_level(ops, c108, c16, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c265, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c265, relin_key);
    ops.rescale_inplace(c265);
    at_same_level(ops, c10, c36, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    at_same_level(ops, c11, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    c108 = c10;
    at_same_level(ops, c108, c11, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c40, c108, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c40, relin_key);
    ops.rescale_inplace(c40);
    c108 = c265;
    at_same_level(ops, c108, c40, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c255, c108, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c8, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c8, relin_key);
    ops.rescale_inplace(c8);
    c255 = c4;
    at_same_level(ops, c255, c8, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c18, c255, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    at_same_level(ops, c3, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c3, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c94, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c21, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c21, relin_key);
    ops.rescale_inplace(c21);
    c108 = c61;
    at_same_level(ops, c108, c21, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c26, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c26, relin_key);
    ops.rescale_inplace(c26);
    c1 = c61;
    at_same_level(ops, c1, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.rotate_rows_inplace(c1, galois_keys, 1);
    ops.rotate_rows_inplace(c1, galois_keys, 1);
    at_same_level(ops, c108, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c108, relin_key);
    ops.rescale_inplace(c108);
    c37 = c108;
    ops.rotate_rows_inplace(c37, galois_keys, 1);
    at_same_level(ops, c37, c108, [&](auto& a, auto& b) { ops.add_inplace(a, b); });

    // Store outputs
    encryptedOutputs["c78"] = c37;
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

    int poly_modulus_degree = 16384;
    std::vector<int> q_bits = {55, 40, 40, 40, 40, 40, 40, 40};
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
        encryptedInputs["c46"] = ct;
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
        encryptedInputs["c52"] = ct;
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
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p1"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p4"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p45"] = pt;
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
