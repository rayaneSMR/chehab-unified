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

    // c47 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c47 = encryptedInputs.at("c31");
    // c46 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c46 = encryptedInputs.at("c34");
    // c45 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c45 = encryptedInputs.at("c51");
    // c44 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c44 = encryptedInputs.at("c30");
    // c43 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c43 = encryptedInputs.at("c52");
    // c42 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c42 = encryptedInputs.at("c26");
    // c41 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c41 = encryptedInputs.at("c20");
    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c19");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c3");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c17");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c14");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c10");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c15");
    heongpu::Plaintext<SCHEME>& p34 = encodedInputs.at("p0");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c16");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c35");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c1");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c29");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c49");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c37");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c38");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c47");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c44");
    heongpu::Plaintext<SCHEME>& p8 = encodedInputs.at("p45");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c46");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c48");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c50");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c54");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c55");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c56");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c62");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c36");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c13");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c28");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c9");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c43");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c7");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c53");
    heongpu::Plaintext<SCHEME>& p21 = encodedInputs.at("p5");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c8");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c32");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c4");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c6");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c25");
    heongpu::Plaintext<SCHEME>& p27 = encodedInputs.at("p2");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c18");
    heongpu::Plaintext<SCHEME>& p29 = encodedInputs.at("p11");
    // FHE Operations
    heongpu::Ciphertext<SCHEME> c267(context);
    c267 = c17;
    ops.negate_inplace(c267);
    at_same_level(ops, c267, p21, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c50(context);
    c50 = c39;
    at_same_level(ops, c50, c267, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c50, relin_key);
    ops.rescale_inplace(c50);
    at_same_level(ops, c36, c267, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c36, relin_key);
    ops.rescale_inplace(c36);
    at_same_level(ops, c22, c17, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    heongpu::Ciphertext<SCHEME> c53(context);
    c53 = c36;
    at_same_level(ops, c53, c22, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c269(context);
    c269 = c19;
    ops.negate_inplace(c269);
    at_same_level(ops, c269, p21, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c53, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c53, relin_key);
    ops.rescale_inplace(c53);
    heongpu::Ciphertext<SCHEME> c271(context);
    c271 = c24;
    ops.negate_inplace(c271);
    at_same_level(ops, c271, p21, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c25, c271, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c25, relin_key);
    ops.rescale_inplace(c25);
    at_same_level(ops, c39, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c39, relin_key);
    ops.rescale_inplace(c39);
    heongpu::Ciphertext<SCHEME> c59(context);
    c59 = c25;
    at_same_level(ops, c59, c39, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c59, c19, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c59, relin_key);
    ops.rescale_inplace(c59);
    heongpu::Ciphertext<SCHEME> c61(context);
    c61 = c53;
    at_same_level(ops, c61, c59, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c61, c17, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c61, relin_key);
    ops.rescale_inplace(c61);
    heongpu::Ciphertext<SCHEME> c63(context);
    c63 = c50;
    at_same_level(ops, c63, c61, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c31);
    at_same_level(ops, c31, p27, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c63, c31, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    c31 = c63;
    at_same_level(ops, c31, p29, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c276(context);
    c276 = c40;
    ops.negate_inplace(c276);
    at_same_level(ops, c276, p27, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c68(context);
    c68 = c37;
    at_same_level(ops, c68, c276, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c68, relin_key);
    ops.rescale_inplace(c68);
    heongpu::Ciphertext<SCHEME> c278(context);
    c278 = c38;
    ops.negate_inplace(c278);
    at_same_level(ops, c278, p27, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c41, c276, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c41, relin_key);
    ops.rescale_inplace(c41);
    at_same_level(ops, c28, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c28, relin_key);
    ops.rescale_inplace(c28);
    heongpu::Ciphertext<SCHEME> c72(context);
    c72 = c41;
    at_same_level(ops, c72, c28, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c72, c278, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c72, relin_key);
    ops.rescale_inplace(c72);
    heongpu::Ciphertext<SCHEME> c280(context);
    c280 = c35;
    ops.negate_inplace(c280);
    at_same_level(ops, c280, p27, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c33, c280, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c33, relin_key);
    ops.rescale_inplace(c33);
    at_same_level(ops, c37, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c37, relin_key);
    ops.rescale_inplace(c37);
    heongpu::Ciphertext<SCHEME> c77(context);
    c77 = c33;
    at_same_level(ops, c77, c37, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c77, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c77, relin_key);
    ops.rescale_inplace(c77);
    heongpu::Ciphertext<SCHEME> c79(context);
    c79 = c72;
    at_same_level(ops, c79, c77, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c79, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c79, relin_key);
    ops.rescale_inplace(c79);
    heongpu::Ciphertext<SCHEME> c81(context);
    c81 = c68;
    at_same_level(ops, c81, c79, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c15);
    at_same_level(ops, c15, p21, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c81, c15, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c31, c81, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c31, relin_key);
    ops.rescale_inplace(c31);
    c15 = c31;
    at_same_level(ops, c15, p34, [&](auto& a, auto& b) { ops.sub_plain_inplace(a, b); });
    at_same_level(ops, c15, p34, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c26, c42, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    c42 = c30;
    at_same_level(ops, c42, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c42, relin_key);
    ops.rescale_inplace(c42);
    at_same_level(ops, c23, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    at_same_level(ops, c47, c19, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c47, relin_key);
    ops.rescale_inplace(c47);
    heongpu::Ciphertext<SCHEME> c91(context);
    c91 = c23;
    at_same_level(ops, c91, c47, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c91, c267, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c91, relin_key);
    ops.rescale_inplace(c91);
    at_same_level(ops, c44, c271, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c44, relin_key);
    ops.rescale_inplace(c44);
    at_same_level(ops, c30, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c30, relin_key);
    ops.rescale_inplace(c30);
    heongpu::Ciphertext<SCHEME> c95(context);
    c95 = c44;
    at_same_level(ops, c95, c30, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c95, c17, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c95, relin_key);
    ops.rescale_inplace(c95);
    heongpu::Ciphertext<SCHEME> c97(context);
    c97 = c91;
    at_same_level(ops, c97, c95, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c97, c19, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c97, relin_key);
    ops.rescale_inplace(c97);
    heongpu::Ciphertext<SCHEME> c99(context);
    c99 = c42;
    at_same_level(ops, c99, c97, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c16);
    at_same_level(ops, c16, p27, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c99, c16, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c99, p29, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c11, c278, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    at_same_level(ops, c12, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    c16 = c11;
    at_same_level(ops, c16, c12, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c16, c276, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    at_same_level(ops, c14, c280, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    heongpu::Ciphertext<SCHEME> c108(context);
    c108 = c32;
    at_same_level(ops, c108, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c108, relin_key);
    ops.rescale_inplace(c108);
    heongpu::Ciphertext<SCHEME> c109(context);
    c109 = c14;
    at_same_level(ops, c109, c108, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c109, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c109, relin_key);
    ops.rescale_inplace(c109);
    heongpu::Ciphertext<SCHEME> c111(context);
    c111 = c16;
    at_same_level(ops, c111, c109, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c111, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c111, relin_key);
    ops.rescale_inplace(c111);
    at_same_level(ops, c32, c278, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);
    heongpu::Ciphertext<SCHEME> c114(context);
    c114 = c111;
    at_same_level(ops, c114, c32, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c46);
    at_same_level(ops, c46, p21, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c114, c46, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c99, c114, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c99, relin_key);
    ops.rescale_inplace(c99);
    c114 = c26;
    at_same_level(ops, c114, c99, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c114, relin_key);
    ops.rescale_inplace(c114);
    at_same_level(ops, c4, c267, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    at_same_level(ops, c17, c20, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    c46 = c4;
    at_same_level(ops, c46, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c24, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    at_same_level(ops, c43, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c43, relin_key);
    ops.rescale_inplace(c43);
    at_same_level(ops, c19, c45, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c19, relin_key);
    ops.rescale_inplace(c19);
    c46 = c43;
    at_same_level(ops, c46, c19, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c271, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c271, relin_key);
    ops.rescale_inplace(c271);
    c46 = c24;
    at_same_level(ops, c46, c271, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c46, c278, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c3, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    at_same_level(ops, c13, c278, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    at_same_level(ops, c6, c38, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    c46 = c13;
    at_same_level(ops, c46, c6, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c280, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c280, relin_key);
    ops.rescale_inplace(c280);
    at_same_level(ops, c10, c276, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    at_same_level(ops, c7, c40, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    c46 = c10;
    at_same_level(ops, c46, c7, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c35, c46, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c35, relin_key);
    ops.rescale_inplace(c35);
    c45 = c280;
    at_same_level(ops, c45, c35, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c269, c45, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c5, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    c269 = c3;
    at_same_level(ops, c269, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c9);
    at_same_level(ops, c9, p8, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c269, c9, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c2, c269, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c18, c2, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    at_same_level(ops, c26, c18, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c26, relin_key);
    ops.rescale_inplace(c26);
    c2 = c114;
    at_same_level(ops, c2, c26, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c15, c2, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    c269 = c99;
    at_same_level(ops, c269, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c1, relin_key);
    ops.rescale_inplace(c1);
    at_same_level(ops, c63, c81, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c63, relin_key);
    ops.rescale_inplace(c63);
    c269 = c63;
    ops.negate_inplace(c269);
    at_same_level(ops, c269, p34, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    ops.negate_inplace(c269);
    at_same_level(ops, c269, c1, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.rotate_rows_inplace(c269, galois_keys, 1);
    ops.rotate_rows_inplace(c269, galois_keys, 1);
    at_same_level(ops, c15, c269, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c15, relin_key);
    ops.rescale_inplace(c15);
    c269 = c15;
    ops.rotate_rows_inplace(c269, galois_keys, 1);
    at_same_level(ops, c269, c15, [&](auto& a, auto& b) { ops.add_inplace(a, b); });

    // Store outputs
    encryptedOutputs["c106"] = c269;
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
        encryptedInputs["c20"] = ct;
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
        encryptedInputs["c4"] = ct;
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
        encryptedInputs["c6"] = ct;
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
        encodedInputs["p0"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p11"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p2"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p45"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p5"] = pt;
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
