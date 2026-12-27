#include <deque>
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

// Primes above the circuit's, used only by bootstrapping.
constexpr int BOOT_LEVELS = 0;

template <typename Operand, typename Op>
void at_same_level(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y, Op op) {
    while (x.depth() < y.depth()) ops.mod_drop_inplace(x);
    if (y.depth() == x.depth()) { op(x, y); return; }
    Operand aligned = y;
    while (aligned.depth() < x.depth()) ops.mod_drop_inplace(aligned);
    op(x, aligned);
}

// x op= y, at the same level.
template <typename Operand>
void add_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
}
template <typename Operand>
void add_plain_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
}
template <typename Operand>
void sub_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.sub_inplace(a, b); });
}
template <typename Operand>
void sub_plain_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.sub_plain_inplace(a, b); });
}
template <typename Operand>
void multiply_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
}
template <typename Operand>
void multiply_plain_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {
    at_same_level(ops, x, y, [&](auto& a, auto& b) { ops.multiply_plain_inplace(a, b); });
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

    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c40");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c39");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c38");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c47");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c36");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c8");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c12");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c35");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c16");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c7");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c43");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c28");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c11");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c37");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c15");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c42");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c44");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c48");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c23");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c24");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c32");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c4");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c1");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c29");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c19");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c41");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c3");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c0");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c30");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c34");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c18");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c27");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c31");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c33");
    // FHE Operations
    multiply_inplace_aligned(ops, c18, c23);
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    multiply_inplace_aligned(ops, c17, c22);
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    c22 = c18;
    add_inplace_aligned(ops, c22, c17);
    multiply_inplace_aligned(ops, c9, c13);
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    add_inplace_aligned(ops, c22, c9);
    multiply_inplace_aligned(ops, c6, c12);
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    add_inplace_aligned(ops, c22, c6);
    multiply_inplace_aligned(ops, c4, c10);
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    multiply_inplace_aligned(ops, c20, c26);
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    c26 = c4;
    add_inplace_aligned(ops, c26, c20);
    add_inplace_aligned(ops, c22, c26);
    multiply_inplace_aligned(ops, c14, c15);
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    add_inplace_aligned(ops, c22, c14);
    multiply_inplace_aligned(ops, c3, c8);
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    multiply_inplace_aligned(ops, c21, c34);
    ops.relinearize_inplace(c21, relin_key);
    ops.rescale_inplace(c21);
    c26 = c3;
    add_inplace_aligned(ops, c26, c21);
    multiply_inplace_aligned(ops, c32, c33);
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);
    multiply_inplace_aligned(ops, c5, c30);
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    c10 = c32;
    add_inplace_aligned(ops, c10, c5);
    add_inplace_aligned(ops, c26, c10);
    multiply_inplace_aligned(ops, c11, c25);
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    multiply_inplace_aligned(ops, c16, c29);
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    c10 = c11;
    add_inplace_aligned(ops, c10, c16);
    multiply_inplace_aligned(ops, c24, c28);
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    multiply_inplace_aligned(ops, c7, c19);
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    c29 = c24;
    add_inplace_aligned(ops, c29, c7);
    add_inplace_aligned(ops, c10, c29);
    add_inplace_aligned(ops, c26, c10);
    add_inplace_aligned(ops, c2, c26);
    multiply_inplace_aligned(ops, c27, c2);
    ops.relinearize_inplace(c27, relin_key);
    ops.rescale_inplace(c27);
    multiply_inplace_aligned(ops, c1, c31);
    ops.relinearize_inplace(c1, relin_key);
    ops.rescale_inplace(c1);
    c2 = c27;
    add_inplace_aligned(ops, c2, c1);
    add_inplace_aligned(ops, c22, c2);

    // Store outputs
    encryptedOutputs["c51"] = c22;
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
    std::vector<int> q_bits = {55, 40, 40, 40};
    std::vector<int> p_bits = {50, 50};
    double scale = pow(2.0, 40);
    heongpu::HEContext<SCHEME> context = heongpu::GenHEContext<SCHEME>();
    context->set_poly_modulus_degree(poly_modulus_degree);
    context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
    heongpu::MemoryPoolConfig pool_config = heongpu::MemoryPoolConfig::Defaults();
    pool_config.max_host_bytes = static_cast<size_t>(16) << 30;
    context->generate(pool_config);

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
        struct ByteCounter : std::streambuf {
            size_t bytes = 0;
            std::streamsize xsputn(const char*, std::streamsize n) override { bytes += n; return n; }
            int_type overflow(int_type c) override { if (c != traits_type::eof()) ++bytes; return c; }
        } counter;
        std::ostream key_stream(&counter);
        galois_keys.save(key_stream);
        galois_keys_total_size = counter.bytes;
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
        encryptedInputs["c7"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        encryptedInputs["c8"] = ct;
    }
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

    std::vector<std::vector<double>> ref(103);
    ref[34] = values;
    ref[33] = values;
    ref[32] = values;
    ref[31] = values;
    ref[30] = values;
    ref[13] = values;
    ref[12] = values;
    ref[11] = values;
    ref[10] = values;
    ref[9] = values;
    ref[8] = values;
    ref[7] = values;
    ref[6] = values;
    ref[5] = values;
    ref[4] = values;
    ref[3] = values;
    ref[2] = values;
    ref[1] = values;
    ref[14] = values;
    ref[15] = values;
    ref[16] = values;
    ref[17] = values;
    ref[18] = values;
    ref[19] = values;
    ref[20] = values;
    ref[21] = values;
    ref[22] = values;
    ref[23] = values;
    ref[24] = values;
    ref[25] = values;
    ref[26] = values;
    ref[27] = values;
    ref[28] = values;
    ref[29] = values;
    ref[36].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[36][i] = ref[18][i] * ref[23][i];
    std::vector<double>().swap(ref[18]);
    std::vector<double>().swap(ref[23]);
    ref[86] = ref[36];
    std::vector<double>().swap(ref[36]);
    ref[37].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[37][i] = ref[17][i] * ref[22][i];
    std::vector<double>().swap(ref[17]);
    std::vector<double>().swap(ref[22]);
    ref[87] = ref[37];
    std::vector<double>().swap(ref[37]);
    ref[38].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[38][i] = ref[86][i] + ref[87][i];
    std::vector<double>().swap(ref[87]);
    std::vector<double>().swap(ref[86]);
    ref[39].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[39][i] = ref[9][i] * ref[13][i];
    std::vector<double>().swap(ref[13]);
    std::vector<double>().swap(ref[9]);
    ref[88] = ref[39];
    std::vector<double>().swap(ref[39]);
    ref[40].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[40][i] = ref[38][i] + ref[88][i];
    std::vector<double>().swap(ref[88]);
    std::vector<double>().swap(ref[38]);
    ref[41].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[41][i] = ref[6][i] * ref[12][i];
    std::vector<double>().swap(ref[12]);
    std::vector<double>().swap(ref[6]);
    ref[89] = ref[41];
    std::vector<double>().swap(ref[41]);
    ref[42].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[42][i] = ref[40][i] + ref[89][i];
    std::vector<double>().swap(ref[89]);
    std::vector<double>().swap(ref[40]);
    ref[43].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[43][i] = ref[4][i] * ref[10][i];
    std::vector<double>().swap(ref[4]);
    std::vector<double>().swap(ref[10]);
    ref[90] = ref[43];
    std::vector<double>().swap(ref[43]);
    ref[44].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[44][i] = ref[20][i] * ref[26][i];
    std::vector<double>().swap(ref[26]);
    std::vector<double>().swap(ref[20]);
    ref[91] = ref[44];
    std::vector<double>().swap(ref[44]);
    ref[45].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[45][i] = ref[90][i] + ref[91][i];
    std::vector<double>().swap(ref[90]);
    std::vector<double>().swap(ref[91]);
    ref[46].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[46][i] = ref[42][i] + ref[45][i];
    std::vector<double>().swap(ref[45]);
    std::vector<double>().swap(ref[42]);
    ref[47].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[47][i] = ref[14][i] * ref[15][i];
    std::vector<double>().swap(ref[14]);
    std::vector<double>().swap(ref[15]);
    ref[92] = ref[47];
    std::vector<double>().swap(ref[47]);
    ref[48].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[48][i] = ref[46][i] + ref[92][i];
    std::vector<double>().swap(ref[46]);
    std::vector<double>().swap(ref[92]);
    ref[49].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[49][i] = ref[3][i] * ref[8][i];
    std::vector<double>().swap(ref[3]);
    std::vector<double>().swap(ref[8]);
    ref[93] = ref[49];
    std::vector<double>().swap(ref[49]);
    ref[50].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[50][i] = ref[21][i] * ref[34][i];
    std::vector<double>().swap(ref[21]);
    std::vector<double>().swap(ref[34]);
    ref[94] = ref[50];
    std::vector<double>().swap(ref[50]);
    ref[51].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[51][i] = ref[93][i] + ref[94][i];
    std::vector<double>().swap(ref[93]);
    std::vector<double>().swap(ref[94]);
    ref[52].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[52][i] = ref[32][i] * ref[33][i];
    std::vector<double>().swap(ref[32]);
    std::vector<double>().swap(ref[33]);
    ref[95] = ref[52];
    std::vector<double>().swap(ref[52]);
    ref[53].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[53][i] = ref[5][i] * ref[30][i];
    std::vector<double>().swap(ref[30]);
    std::vector<double>().swap(ref[5]);
    ref[96] = ref[53];
    std::vector<double>().swap(ref[53]);
    ref[54].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[54][i] = ref[95][i] + ref[96][i];
    std::vector<double>().swap(ref[95]);
    std::vector<double>().swap(ref[96]);
    ref[55].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[55][i] = ref[51][i] + ref[54][i];
    std::vector<double>().swap(ref[51]);
    std::vector<double>().swap(ref[54]);
    ref[56].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[56][i] = ref[11][i] * ref[25][i];
    std::vector<double>().swap(ref[11]);
    std::vector<double>().swap(ref[25]);
    ref[97] = ref[56];
    std::vector<double>().swap(ref[56]);
    ref[57].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[57][i] = ref[16][i] * ref[29][i];
    std::vector<double>().swap(ref[29]);
    std::vector<double>().swap(ref[16]);
    ref[98] = ref[57];
    std::vector<double>().swap(ref[57]);
    ref[58].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[58][i] = ref[97][i] + ref[98][i];
    std::vector<double>().swap(ref[98]);
    std::vector<double>().swap(ref[97]);
    ref[59].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[59][i] = ref[24][i] * ref[28][i];
    std::vector<double>().swap(ref[28]);
    std::vector<double>().swap(ref[24]);
    ref[99] = ref[59];
    std::vector<double>().swap(ref[59]);
    ref[60].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[60][i] = ref[7][i] * ref[19][i];
    std::vector<double>().swap(ref[19]);
    std::vector<double>().swap(ref[7]);
    ref[100] = ref[60];
    std::vector<double>().swap(ref[60]);
    ref[61].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[61][i] = ref[99][i] + ref[100][i];
    std::vector<double>().swap(ref[100]);
    std::vector<double>().swap(ref[99]);
    ref[62].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[62][i] = ref[58][i] + ref[61][i];
    std::vector<double>().swap(ref[61]);
    std::vector<double>().swap(ref[58]);
    ref[63].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[63][i] = ref[55][i] + ref[62][i];
    std::vector<double>().swap(ref[62]);
    std::vector<double>().swap(ref[55]);
    ref[64].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[64][i] = ref[2][i] + ref[63][i];
    std::vector<double>().swap(ref[63]);
    std::vector<double>().swap(ref[2]);
    ref[65].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[65][i] = ref[27][i] * ref[64][i];
    std::vector<double>().swap(ref[64]);
    std::vector<double>().swap(ref[27]);
    ref[101] = ref[65];
    std::vector<double>().swap(ref[65]);
    ref[66].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[66][i] = ref[1][i] * ref[31][i];
    std::vector<double>().swap(ref[31]);
    std::vector<double>().swap(ref[1]);
    ref[102] = ref[66];
    std::vector<double>().swap(ref[66]);
    ref[67].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[67][i] = ref[101][i] + ref[102][i];
    std::vector<double>().swap(ref[102]);
    std::vector<double>().swap(ref[101]);
    ref[68].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[68][i] = ref[48][i] + ref[67][i];
    std::vector<double>().swap(ref[67]);
    std::vector<double>().swap(ref[48]);
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c51"] = ref[68];
    bool precision_checked = true;

    std::vector<double> rep_ms;
    for (int rep = 0; rep < repetitions; ++rep) {
        std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>> rep_ciphers;
        for (auto& [name, ct] : encryptedInputs) rep_ciphers[name] = ct;
        std::unordered_map<std::string, heongpu::Plaintext<SCHEME>> rep_plains;
        for (auto& [name, pt] : encodedInputs) rep_plains[name] = pt;
        cudaDeviceSynchronize();
        auto t_start = std::chrono::high_resolution_clock::now();
        fhe(rep_ciphers, rep_plains, encryptedOutputs, encodedOutputs, context, encoder, encryptor, ops, relin_key, galois_keys, scale);
        cudaDeviceSynchronize();
        auto t_end = std::chrono::high_resolution_clock::now();
        rep_ms.push_back(std::chrono::duration<double, std::milli>(t_end - t_start).count());
    }
    double compute_ms = 0;
    for (double x : rep_ms) compute_ms += x / repetitions;
    {
        std::vector<double> later(rep_ms.begin() + (rep_ms.size() > 1 ? 1 : 0), rep_ms.end());
        std::sort(later.begin(), later.end());
        std::cout << "first_run_(ms): " << rep_ms[0] << "\n"
                  << "median_later_run_(ms): " << later[later.size() / 2] << "\n"
                  << "fastest_later_run_(ms): " << later[0] << "\n";
    }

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
    int level_start = (SCHEME == heongpu::Scheme::CKKS) ? static_cast<int>(q_bits.size()) - 1 - BOOT_LEVELS : 0;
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
