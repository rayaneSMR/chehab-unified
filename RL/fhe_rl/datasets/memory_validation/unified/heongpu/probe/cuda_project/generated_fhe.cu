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

// ---- CHEHAB GPU-memory probes (scripts/add_gpu_probes.py) ----
#include <cstdio>
#include <rmm/mr/device/statistics_resource_adaptor.hpp>
using ChehabStats = rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource>;
using ChehabStatsPtr = std::shared_ptr<ChehabStats>;
ChehabStatsPtr& chehab_stats();
template <ChehabStatsPtr* P> struct ChehabStatsAccess { friend ChehabStatsPtr& chehab_stats() { return *P; } };
template struct ChehabStatsAccess<&heongpu::MemoryPool::device_stats_adaptor_>;

static void chehab_probe(const char* step) {
    auto c = chehab_stats()->get_bytes_counter();
    std::fprintf(stderr, "GPROBE setup %s %lld %lld\n", step, (long long)c.value, (long long)c.peak);
}
static long long chehab_before = 0;
static int chehab_op = 0;
static void chehab_op_begin() {
    chehab_before = chehab_stats()->get_bytes_counter().value;
    chehab_stats()->push_counters();
}
static void chehab_op_end(const char* statement) {
    auto scope = chehab_stats()->pop_counters().first;  // counts from 0 at the push
    std::fprintf(stderr, "GPROBE op %d %lld %lld %lld %s\n", chehab_op++, chehab_before,
                 chehab_before + (long long)scope.value, chehab_before + (long long)scope.peak, statement);
}
static void chehab_end() {
    auto c = chehab_stats()->get_bytes_counter();
    std::fprintf(stderr, "GPROBE end %lld %lld\n", (long long)c.value, (long long)c.peak);
}
// ---- end of the probes ----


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

    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c26");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c11");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c31");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c27");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c18");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c22");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c20");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c24");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c23");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c32");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c15");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c8");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c12");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c9");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c28");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c13");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c34");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c36");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c37");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c38");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c7");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c6");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c25");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c29");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c1");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c35");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c16");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c0");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c33");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c21");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c30");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c10");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c14");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c17");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c3");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c19");
    // FHE Operations
    chehab_op_begin(); ops.negate_inplace(c21); chehab_op_end("ops.negate_inplace(c21);");
    chehab_op_begin(); ops.negate_inplace(c21); chehab_op_end("ops.negate_inplace(c21);");
    chehab_op_begin(); at_same_level(ops, c18, c21, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c18, c21, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c28, c18, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c28, c18, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c28, relin_key); chehab_op_end("ops.relinearize_inplace(c28, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c28); chehab_op_end("ops.rescale_inplace(c28);");
    chehab_op_begin(); at_same_level(ops, c1, c2, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c1, c2, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); ops.negate_inplace(c4); chehab_op_end("ops.negate_inplace(c4);");
    chehab_op_begin(); at_same_level(ops, c19, c4, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c19, c4, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c3, c19, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c3, c19, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c3, relin_key); chehab_op_end("ops.relinearize_inplace(c3, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c3); chehab_op_end("ops.rescale_inplace(c3);");
    chehab_op_begin(); at_same_level(ops, c1, c3, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c1, c3, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c11, c34, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c11, c34, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c24, c11, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c24, c11, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c24, relin_key); chehab_op_end("ops.relinearize_inplace(c24, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c24); chehab_op_end("ops.rescale_inplace(c24);");
    chehab_op_begin(); at_same_level(ops, c17, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c17, c24, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c17, relin_key); chehab_op_end("ops.relinearize_inplace(c17, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c17); chehab_op_end("ops.rescale_inplace(c17);");
    chehab_op_begin(); at_same_level(ops, c22, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c22, c17, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); ops.negate_inplace(c6); chehab_op_end("ops.negate_inplace(c6);");
    chehab_op_begin(); at_same_level(ops, c6, c33, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c6, c33, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c36, c6, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c36, c6, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c36, relin_key); chehab_op_end("ops.relinearize_inplace(c36, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c36); chehab_op_end("ops.rescale_inplace(c36);");
    chehab_op_begin(); at_same_level(ops, c16, c13, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c16, c13, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c23, c30, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c23, c30, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c31, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c31, c23, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c29, c31, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c29, c31, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c29, relin_key); chehab_op_end("ops.relinearize_inplace(c29, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c29); chehab_op_end("ops.rescale_inplace(c29);");
    chehab_op_begin(); at_same_level(ops, c12, c29, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c12, c29, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c27, c32, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c27, c32, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c27, relin_key); chehab_op_end("ops.relinearize_inplace(c27, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c27); chehab_op_end("ops.rescale_inplace(c27);");
    chehab_op_begin(); at_same_level(ops, c20, c10, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c20, c10, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c20, c27, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c20, c27, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c20, relin_key); chehab_op_end("ops.relinearize_inplace(c20, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c20); chehab_op_end("ops.rescale_inplace(c20);");
    chehab_op_begin(); ops.negate_inplace(c35); chehab_op_end("ops.negate_inplace(c35);");
    chehab_op_begin(); at_same_level(ops, c8, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c8, c35, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c8, relin_key); chehab_op_end("ops.relinearize_inplace(c8, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c8); chehab_op_end("ops.rescale_inplace(c8);");
    chehab_op_begin(); at_same_level(ops, c5, c8, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c5, c8, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c7, c9, [&](auto& a, auto& b) { ops.sub_inplace(a, b); }); chehab_op_end("at_same_level(ops, c7, c9, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c14, c7, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c14, c7, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c14, relin_key); chehab_op_end("ops.relinearize_inplace(c14, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c14); chehab_op_end("ops.rescale_inplace(c14);");
    chehab_op_begin(); at_same_level(ops, c25, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c25, c14, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c25, relin_key); chehab_op_end("ops.relinearize_inplace(c25, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c25); chehab_op_end("ops.rescale_inplace(c25);");
    chehab_op_begin(); at_same_level(ops, c5, c25, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c5, c25, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c5, relin_key); chehab_op_end("ops.relinearize_inplace(c5, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c5); chehab_op_end("ops.rescale_inplace(c5);");
    chehab_op_begin(); at_same_level(ops, c26, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c26, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); at_same_level(ops, c26, c20, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c26, c20, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c26, relin_key); chehab_op_end("ops.relinearize_inplace(c26, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c26); chehab_op_end("ops.rescale_inplace(c26);");
    chehab_op_begin(); at_same_level(ops, c12, c26, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c12, c26, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c12, relin_key); chehab_op_end("ops.relinearize_inplace(c12, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c12); chehab_op_end("ops.rescale_inplace(c12);");
    chehab_op_begin(); at_same_level(ops, c16, c12, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c16, c12, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c16, relin_key); chehab_op_end("ops.relinearize_inplace(c16, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c16); chehab_op_end("ops.rescale_inplace(c16);");
    chehab_op_begin(); c7 = c36; chehab_op_end("c7 = c36;");
    chehab_op_begin(); at_same_level(ops, c7, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c7, c16, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c7, relin_key); chehab_op_end("ops.relinearize_inplace(c7, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c7); chehab_op_end("ops.rescale_inplace(c7);");
    chehab_op_begin(); at_same_level(ops, c22, c7, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c22, c7, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c22, relin_key); chehab_op_end("ops.relinearize_inplace(c22, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c22); chehab_op_end("ops.rescale_inplace(c22);");
    chehab_op_begin(); at_same_level(ops, c15, c22, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c15, c22, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c15, relin_key); chehab_op_end("ops.relinearize_inplace(c15, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c15); chehab_op_end("ops.rescale_inplace(c15);");
    chehab_op_begin(); at_same_level(ops, c1, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c1, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c1, relin_key); chehab_op_end("ops.relinearize_inplace(c1, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c1); chehab_op_end("ops.rescale_inplace(c1);");
    chehab_op_begin(); at_same_level(ops, c18, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c18, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c18, relin_key); chehab_op_end("ops.relinearize_inplace(c18, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c18); chehab_op_end("ops.rescale_inplace(c18);");
    chehab_op_begin(); c35 = c28; chehab_op_end("c35 = c28;");
    chehab_op_begin(); at_same_level(ops, c35, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); }); chehab_op_end("at_same_level(ops, c35, c18, [&](auto& a, auto& b) { ops.add_inplace(a, b); });");
    chehab_op_begin(); c31 = c35; chehab_op_end("c31 = c35;");
    chehab_op_begin(); ops.rotate_rows_inplace(c31, galois_keys, 1); chehab_op_end("ops.rotate_rows_inplace(c31, galois_keys, 1);");
    chehab_op_begin(); at_same_level(ops, c35, c31, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); }); chehab_op_end("at_same_level(ops, c35, c31, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });");
    chehab_op_begin(); ops.relinearize_inplace(c35, relin_key); chehab_op_end("ops.relinearize_inplace(c35, relin_key);");
    chehab_op_begin(); ops.rescale_inplace(c35); chehab_op_end("ops.rescale_inplace(c35);");

    // Store outputs
    chehab_op_begin(); encryptedOutputs["c49"] = c35; chehab_op_end("encryptedOutputs[\"c49\"] = c35;");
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
    std::vector<int> q_bits = {55, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};
    std::vector<int> p_bits = {50, 50};
    double scale = pow(2.0, 40);
    heongpu::HEContext<SCHEME> context = heongpu::GenHEContext<SCHEME>();
    context->set_poly_modulus_degree(poly_modulus_degree);
    context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
    context->generate();

    chehab_probe("context");
    heongpu::HEKeyGenerator<SCHEME> keygen(context);
    heongpu::Secretkey<SCHEME> secret_key(context);
    keygen.generate_secret_key(secret_key);
    chehab_probe("secret_key");
    heongpu::Publickey<SCHEME> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    chehab_probe("public_key");
    heongpu::Relinkey<SCHEME> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);

    chehab_probe("relin_key");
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

    chehab_probe("galois_keys");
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

    chehab_probe("encoder_encryptor_ops");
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
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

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
    std::vector<double> ref_38(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_38[i] = -ref_21[i];
    std::vector<double> ref_39(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_39[i] = -ref_38[i];
    std::vector<double> ref_40(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_40[i] = ref_18[i] + ref_39[i];
    std::vector<double> ref_41(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_41[i] = ref_28[i] * ref_40[i];
    std::vector<double> ref_102 = ref_41;
    std::vector<double> ref_42(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_42[i] = ref_1[i] - ref_2[i];
    std::vector<double> ref_43(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_43[i] = -ref_4[i];
    std::vector<double> ref_44(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_44[i] = ref_19[i] - ref_43[i];
    std::vector<double> ref_45(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_45[i] = ref_3[i] * ref_44[i];
    std::vector<double> ref_103 = ref_45;
    std::vector<double> ref_46(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_46[i] = ref_42[i] - ref_103[i];
    std::vector<double> ref_47(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_47[i] = ref_11[i] + ref_34[i];
    std::vector<double> ref_48(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_48[i] = ref_24[i] * ref_47[i];
    std::vector<double> ref_104 = ref_48;
    std::vector<double> ref_49(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_49[i] = ref_17[i] * ref_104[i];
    std::vector<double> ref_105 = ref_49;
    std::vector<double> ref_50(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_50[i] = ref_22[i] + ref_105[i];
    std::vector<double> ref_51(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_51[i] = -ref_6[i];
    std::vector<double> ref_52(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_52[i] = ref_51[i] - ref_33[i];
    std::vector<double> ref_53(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_53[i] = ref_36[i] * ref_52[i];
    std::vector<double> ref_106 = ref_53;
    std::vector<double> ref_54(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_54[i] = ref_16[i] - ref_13[i];
    std::vector<double> ref_55(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_55[i] = ref_23[i] - ref_30[i];
    std::vector<double> ref_56(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_56[i] = ref_31[i] + ref_55[i];
    std::vector<double> ref_57(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_57[i] = ref_29[i] * ref_56[i];
    std::vector<double> ref_107 = ref_57;
    std::vector<double> ref_58(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_58[i] = ref_12[i] + ref_107[i];
    std::vector<double> ref_59(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_59[i] = ref_27[i] * ref_32[i];
    std::vector<double> ref_108 = ref_59;
    std::vector<double> ref_60(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_60[i] = ref_20[i] - ref_10[i];
    std::vector<double> ref_61(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_61[i] = ref_108[i] * ref_60[i];
    std::vector<double> ref_109 = ref_61;
    std::vector<double> ref_62(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_62[i] = -ref_35[i];
    std::vector<double> ref_63(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_63[i] = ref_8[i] * ref_62[i];
    std::vector<double> ref_110 = ref_63;
    std::vector<double> ref_64(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_64[i] = ref_5[i] - ref_110[i];
    std::vector<double> ref_65(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_65[i] = ref_7[i] - ref_9[i];
    std::vector<double> ref_66(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_66[i] = ref_14[i] * ref_65[i];
    std::vector<double> ref_111 = ref_66;
    std::vector<double> ref_67(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_67[i] = ref_25[i] * ref_111[i];
    std::vector<double> ref_112 = ref_67;
    std::vector<double> ref_68(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_68[i] = ref_64[i] * ref_112[i];
    std::vector<double> ref_113 = ref_68;
    std::vector<double> ref_69(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_69[i] = ref_26[i] + ref_113[i];
    std::vector<double> ref_70(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_70[i] = ref_109[i] * ref_69[i];
    std::vector<double> ref_114 = ref_70;
    std::vector<double> ref_71(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_71[i] = ref_58[i] * ref_114[i];
    std::vector<double> ref_115 = ref_71;
    std::vector<double> ref_72(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_72[i] = ref_54[i] * ref_115[i];
    std::vector<double> ref_116 = ref_72;
    std::vector<double> ref_73(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_73[i] = ref_106[i] * ref_116[i];
    std::vector<double> ref_117 = ref_73;
    std::vector<double> ref_74(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_74[i] = ref_50[i] * ref_117[i];
    std::vector<double> ref_118 = ref_74;
    std::vector<double> ref_75(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_75[i] = ref_15[i] * ref_118[i];
    std::vector<double> ref_119 = ref_75;
    std::vector<double> ref_76(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_76[i] = ref_46[i] * ref_119[i];
    std::vector<double> ref_120 = ref_76;
    std::vector<double> ref_77(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_77[i] = ref_40[i] * ref_120[i];
    std::vector<double> ref_121 = ref_77;
    std::vector<double> ref_78(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_78[i] = ref_102[i] + ref_121[i];
    std::vector<double> ref_79(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_79[i] = ref_78[(i + 1 + slot_count) % slot_count];
    std::vector<double> ref_80(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref_80[i] = ref_78[i] * ref_79[i];
    std::vector<double> ref_122 = ref_80;
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c49"] = ref_122;
    bool precision_checked = true;

    cudaDeviceSynchronize();
    chehab_probe("inputs");
    auto t_start = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < repetitions; ++rep) {
        fhe(encryptedInputs, encodedInputs, encryptedOutputs, encodedOutputs, context, encoder, encryptor, ops, relin_key, galois_keys, scale);
    }
    cudaDeviceSynchronize();
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_end - t_start).count();
    double compute_ms = elapsed / repetitions;

    cudaDeviceSynchronize();
    chehab_probe("circuit");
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
    chehab_end();
    sampler.stop();
    std::cout << "peak_gpu_memory_(MB): "
              << sampler.peak_used.load() / (1024.0 * 1024.0) << "\n";

    return 0;
}
