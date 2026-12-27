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

    // c40 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c40 = encryptedInputs.at("c26");
    // c39 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c39 = encryptedInputs.at("c11");
    // c38 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c38 = encryptedInputs.at("c27");
    // c37 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c37 = encryptedInputs.at("c18");
    // c36 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c36 = encryptedInputs.at("c22");
    // c35 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c35 = encryptedInputs.at("c19");
    // c34 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c34 = encryptedInputs.at("c3");
    // c33 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c33 = encryptedInputs.at("c17");
    // c32 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c32 = encryptedInputs.at("c14");
    // c31 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c31 = encryptedInputs.at("c10");
    // c30 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c30 = encryptedInputs.at("c24");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c12");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c20");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c5");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c7");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c25");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c28");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c30");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c31");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c34");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c36");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c37");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c38");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c39");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c8");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c6");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c4");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c13");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c9");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c2");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c29");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c1");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c35");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c16");
    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c0");
    // c25 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c25 = encryptedInputs.at("c33");
    // c26 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c26 = encryptedInputs.at("c21");
    // c27 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c27 = encryptedInputs.at("c15");
    // c28 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c28 = encryptedInputs.at("c32");
    // c29 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c29 = encryptedInputs.at("c23");
    // FHE Operations
    multiply_inplace_aligned(ops, c36, c15);
    ops.relinearize_inplace(c36, relin_key);
    ops.rescale_inplace(c36);
    multiply_inplace_aligned(ops, c26, c16);
    ops.relinearize_inplace(c26, relin_key);
    ops.rescale_inplace(c26);
    heongpu::Ciphertext<SCHEME> c44(context);
    c44 = c36;
    add_inplace_aligned(ops, c44, c26);
    multiply_inplace_aligned(ops, c12, c19);
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    multiply_inplace_aligned(ops, c35, c24);
    ops.relinearize_inplace(c35, relin_key);
    ops.rescale_inplace(c35);
    heongpu::Ciphertext<SCHEME> c47(context);
    c47 = c12;
    add_inplace_aligned(ops, c47, c35);
    add_inplace_aligned(ops, c44, c47);
    multiply_inplace_aligned(ops, c44, c44);
    ops.relinearize_inplace(c44, relin_key);
    ops.rescale_inplace(c44);
    multiply_inplace_aligned(ops, c2, c44);
    ops.relinearize_inplace(c2, relin_key);
    ops.rescale_inplace(c2);
    multiply_inplace_aligned(ops, c33, c15);
    ops.relinearize_inplace(c33, relin_key);
    ops.rescale_inplace(c33);
    multiply_inplace_aligned(ops, c23, c16);
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    c47 = c33;
    add_inplace_aligned(ops, c47, c23);
    multiply_inplace_aligned(ops, c27, c19);
    ops.relinearize_inplace(c27, relin_key);
    ops.rescale_inplace(c27);
    multiply_inplace_aligned(ops, c32, c24);
    ops.relinearize_inplace(c32, relin_key);
    ops.rescale_inplace(c32);
    heongpu::Ciphertext<SCHEME> c56(context);
    c56 = c27;
    add_inplace_aligned(ops, c56, c32);
    add_inplace_aligned(ops, c47, c56);
    multiply_inplace_aligned(ops, c47, c47);
    ops.relinearize_inplace(c47, relin_key);
    ops.rescale_inplace(c47);
    multiply_inplace_aligned(ops, c3, c47);
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    c56 = c2;
    add_inplace_aligned(ops, c56, c3);
    multiply_inplace_aligned(ops, c13, c15);
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    multiply_inplace_aligned(ops, c39, c16);
    ops.relinearize_inplace(c39, relin_key);
    ops.rescale_inplace(c39);
    heongpu::Ciphertext<SCHEME> c63(context);
    c63 = c13;
    add_inplace_aligned(ops, c63, c39);
    multiply_inplace_aligned(ops, c31, c19);
    ops.relinearize_inplace(c31, relin_key);
    ops.rescale_inplace(c31);
    multiply_inplace_aligned(ops, c18, c24);
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    heongpu::Ciphertext<SCHEME> c66(context);
    c66 = c31;
    add_inplace_aligned(ops, c66, c18);
    add_inplace_aligned(ops, c63, c66);
    multiply_inplace_aligned(ops, c63, c63);
    ops.relinearize_inplace(c63, relin_key);
    ops.rescale_inplace(c63);
    multiply_inplace_aligned(ops, c4, c63);
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    multiply_inplace_aligned(ops, c10, c15);
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    multiply_inplace_aligned(ops, c11, c16);
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    c66 = c10;
    add_inplace_aligned(ops, c66, c11);
    multiply_inplace_aligned(ops, c19, c34);
    ops.relinearize_inplace(c19, relin_key);
    ops.rescale_inplace(c19);
    multiply_inplace_aligned(ops, c21, c24);
    ops.relinearize_inplace(c21, relin_key);
    ops.rescale_inplace(c21);
    c24 = c19;
    add_inplace_aligned(ops, c24, c21);
    add_inplace_aligned(ops, c66, c24);
    multiply_inplace_aligned(ops, c66, c66);
    ops.relinearize_inplace(c66, relin_key);
    ops.rescale_inplace(c66);
    multiply_inplace_aligned(ops, c22, c66);
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    c34 = c4;
    add_inplace_aligned(ops, c34, c22);
    add_inplace_aligned(ops, c56, c34);
    multiply_inplace_aligned(ops, c56, c56);
    ops.relinearize_inplace(c56, relin_key);
    ops.rescale_inplace(c56);
    multiply_inplace_aligned(ops, c1, c56);
    ops.relinearize_inplace(c1, relin_key);
    ops.rescale_inplace(c1);
    multiply_inplace_aligned(ops, c25, c44);
    ops.relinearize_inplace(c25, relin_key);
    ops.rescale_inplace(c25);
    multiply_inplace_aligned(ops, c28, c47);
    ops.relinearize_inplace(c28, relin_key);
    ops.rescale_inplace(c28);
    c34 = c25;
    add_inplace_aligned(ops, c34, c28);
    multiply_inplace_aligned(ops, c6, c63);
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    multiply_inplace_aligned(ops, c7, c66);
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    c15 = c6;
    add_inplace_aligned(ops, c15, c7);
    add_inplace_aligned(ops, c34, c15);
    multiply_inplace_aligned(ops, c34, c34);
    ops.relinearize_inplace(c34, relin_key);
    ops.rescale_inplace(c34);
    multiply_inplace_aligned(ops, c5, c34);
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    c15 = c1;
    add_inplace_aligned(ops, c15, c5);
    multiply_inplace_aligned(ops, c8, c44);
    ops.relinearize_inplace(c8, relin_key);
    ops.rescale_inplace(c8);
    multiply_inplace_aligned(ops, c38, c47);
    ops.relinearize_inplace(c38, relin_key);
    ops.rescale_inplace(c38);
    c24 = c8;
    add_inplace_aligned(ops, c24, c38);
    multiply_inplace_aligned(ops, c40, c63);
    ops.relinearize_inplace(c40, relin_key);
    ops.rescale_inplace(c40);
    multiply_inplace_aligned(ops, c9, c66);
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    c16 = c40;
    add_inplace_aligned(ops, c16, c9);
    add_inplace_aligned(ops, c24, c16);
    multiply_inplace_aligned(ops, c24, c24);
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    multiply_inplace_aligned(ops, c20, c24);
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    multiply_inplace_aligned(ops, c29, c44);
    ops.relinearize_inplace(c29, relin_key);
    ops.rescale_inplace(c29);
    multiply_inplace_aligned(ops, c37, c47);
    ops.relinearize_inplace(c37, relin_key);
    ops.rescale_inplace(c37);
    c16 = c29;
    add_inplace_aligned(ops, c16, c37);
    multiply_inplace_aligned(ops, c17, c63);
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    multiply_inplace_aligned(ops, c14, c66);
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    heongpu::Ciphertext<SCHEME> c107(context);
    c107 = c17;
    add_inplace_aligned(ops, c107, c14);
    add_inplace_aligned(ops, c16, c107);
    multiply_inplace_aligned(ops, c16, c16);
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    multiply_inplace_aligned(ops, c30, c16);
    ops.relinearize_inplace(c30, relin_key);
    ops.rescale_inplace(c30);
    c107 = c20;
    add_inplace_aligned(ops, c107, c30);
    add_inplace_aligned(ops, c15, c107);
    multiply_inplace_aligned(ops, c15, c15);
    ops.relinearize_inplace(c15, relin_key);
    ops.rescale_inplace(c15);

    // Store outputs
    encryptedOutputs["c40"] = c15;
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
        encryptedInputs["c5"] = ct;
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

    std::vector<std::vector<double>> ref(204);
    ref[40] = values;
    ref[39] = values;
    ref[38] = values;
    ref[37] = values;
    ref[36] = values;
    ref[35] = values;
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
    ref[42].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[42][i] = ref[15][i] * ref[36][i];
    std::vector<double>().swap(ref[36]);
    ref[159] = ref[42];
    std::vector<double>().swap(ref[42]);
    ref[43].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[43][i] = ref[16][i] * ref[26][i];
    std::vector<double>().swap(ref[26]);
    ref[160] = ref[43];
    std::vector<double>().swap(ref[43]);
    ref[44].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[44][i] = ref[159][i] + ref[160][i];
    std::vector<double>().swap(ref[159]);
    std::vector<double>().swap(ref[160]);
    ref[45].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[45][i] = ref[12][i] * ref[19][i];
    std::vector<double>().swap(ref[12]);
    ref[161] = ref[45];
    std::vector<double>().swap(ref[45]);
    ref[46].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[46][i] = ref[24][i] * ref[35][i];
    std::vector<double>().swap(ref[35]);
    ref[162] = ref[46];
    std::vector<double>().swap(ref[46]);
    ref[47].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[47][i] = ref[161][i] + ref[162][i];
    std::vector<double>().swap(ref[162]);
    std::vector<double>().swap(ref[161]);
    ref[48].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[48][i] = ref[44][i] + ref[47][i];
    std::vector<double>().swap(ref[47]);
    std::vector<double>().swap(ref[44]);
    ref[49].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[49][i] = ref[48][i] * ref[48][i];
    std::vector<double>().swap(ref[48]);
    ref[163] = ref[49];
    std::vector<double>().swap(ref[49]);
    ref[50].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[50][i] = ref[2][i] * ref[163][i];
    std::vector<double>().swap(ref[2]);
    ref[164] = ref[50];
    std::vector<double>().swap(ref[50]);
    ref[51].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[51][i] = ref[15][i] * ref[33][i];
    std::vector<double>().swap(ref[33]);
    ref[165] = ref[51];
    std::vector<double>().swap(ref[51]);
    ref[52].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[52][i] = ref[16][i] * ref[23][i];
    std::vector<double>().swap(ref[23]);
    ref[166] = ref[52];
    std::vector<double>().swap(ref[52]);
    ref[53].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[53][i] = ref[165][i] + ref[166][i];
    std::vector<double>().swap(ref[166]);
    std::vector<double>().swap(ref[165]);
    ref[54].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[54][i] = ref[19][i] * ref[27][i];
    std::vector<double>().swap(ref[27]);
    ref[167] = ref[54];
    std::vector<double>().swap(ref[54]);
    ref[55].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[55][i] = ref[24][i] * ref[32][i];
    std::vector<double>().swap(ref[32]);
    ref[168] = ref[55];
    std::vector<double>().swap(ref[55]);
    ref[56].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[56][i] = ref[167][i] + ref[168][i];
    std::vector<double>().swap(ref[167]);
    std::vector<double>().swap(ref[168]);
    ref[57].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[57][i] = ref[53][i] + ref[56][i];
    std::vector<double>().swap(ref[56]);
    std::vector<double>().swap(ref[53]);
    ref[58].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[58][i] = ref[57][i] * ref[57][i];
    std::vector<double>().swap(ref[57]);
    ref[169] = ref[58];
    std::vector<double>().swap(ref[58]);
    ref[59].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[59][i] = ref[3][i] * ref[169][i];
    std::vector<double>().swap(ref[3]);
    ref[170] = ref[59];
    std::vector<double>().swap(ref[59]);
    ref[60].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[60][i] = ref[164][i] + ref[170][i];
    std::vector<double>().swap(ref[170]);
    std::vector<double>().swap(ref[164]);
    ref[61].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[61][i] = ref[13][i] * ref[15][i];
    std::vector<double>().swap(ref[13]);
    ref[171] = ref[61];
    std::vector<double>().swap(ref[61]);
    ref[62].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[62][i] = ref[16][i] * ref[39][i];
    std::vector<double>().swap(ref[39]);
    ref[172] = ref[62];
    std::vector<double>().swap(ref[62]);
    ref[63].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[63][i] = ref[171][i] + ref[172][i];
    std::vector<double>().swap(ref[171]);
    std::vector<double>().swap(ref[172]);
    ref[64].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[64][i] = ref[19][i] * ref[31][i];
    std::vector<double>().swap(ref[31]);
    ref[173] = ref[64];
    std::vector<double>().swap(ref[64]);
    ref[65].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[65][i] = ref[18][i] * ref[24][i];
    std::vector<double>().swap(ref[18]);
    ref[174] = ref[65];
    std::vector<double>().swap(ref[65]);
    ref[66].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[66][i] = ref[173][i] + ref[174][i];
    std::vector<double>().swap(ref[174]);
    std::vector<double>().swap(ref[173]);
    ref[67].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[67][i] = ref[63][i] + ref[66][i];
    std::vector<double>().swap(ref[66]);
    std::vector<double>().swap(ref[63]);
    ref[68].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[68][i] = ref[67][i] * ref[67][i];
    std::vector<double>().swap(ref[67]);
    ref[175] = ref[68];
    std::vector<double>().swap(ref[68]);
    ref[69].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[69][i] = ref[4][i] * ref[175][i];
    std::vector<double>().swap(ref[4]);
    ref[176] = ref[69];
    std::vector<double>().swap(ref[69]);
    ref[70].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[70][i] = ref[10][i] * ref[15][i];
    std::vector<double>().swap(ref[15]);
    std::vector<double>().swap(ref[10]);
    ref[177] = ref[70];
    std::vector<double>().swap(ref[70]);
    ref[71].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[71][i] = ref[11][i] * ref[16][i];
    std::vector<double>().swap(ref[16]);
    std::vector<double>().swap(ref[11]);
    ref[178] = ref[71];
    std::vector<double>().swap(ref[71]);
    ref[72].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[72][i] = ref[177][i] + ref[178][i];
    std::vector<double>().swap(ref[177]);
    std::vector<double>().swap(ref[178]);
    ref[73].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[73][i] = ref[19][i] * ref[34][i];
    std::vector<double>().swap(ref[19]);
    std::vector<double>().swap(ref[34]);
    ref[179] = ref[73];
    std::vector<double>().swap(ref[73]);
    ref[74].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[74][i] = ref[21][i] * ref[24][i];
    std::vector<double>().swap(ref[24]);
    std::vector<double>().swap(ref[21]);
    ref[180] = ref[74];
    std::vector<double>().swap(ref[74]);
    ref[75].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[75][i] = ref[179][i] + ref[180][i];
    std::vector<double>().swap(ref[180]);
    std::vector<double>().swap(ref[179]);
    ref[76].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[76][i] = ref[72][i] + ref[75][i];
    std::vector<double>().swap(ref[72]);
    std::vector<double>().swap(ref[75]);
    ref[77].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[77][i] = ref[76][i] * ref[76][i];
    std::vector<double>().swap(ref[76]);
    ref[181] = ref[77];
    std::vector<double>().swap(ref[77]);
    ref[78].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[78][i] = ref[22][i] * ref[181][i];
    std::vector<double>().swap(ref[22]);
    ref[182] = ref[78];
    std::vector<double>().swap(ref[78]);
    ref[79].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[79][i] = ref[176][i] + ref[182][i];
    std::vector<double>().swap(ref[182]);
    std::vector<double>().swap(ref[176]);
    ref[80].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[80][i] = ref[60][i] + ref[79][i];
    std::vector<double>().swap(ref[60]);
    std::vector<double>().swap(ref[79]);
    ref[81].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[81][i] = ref[80][i] * ref[80][i];
    std::vector<double>().swap(ref[80]);
    ref[183] = ref[81];
    std::vector<double>().swap(ref[81]);
    ref[82].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[82][i] = ref[1][i] * ref[183][i];
    std::vector<double>().swap(ref[183]);
    std::vector<double>().swap(ref[1]);
    ref[184] = ref[82];
    std::vector<double>().swap(ref[82]);
    ref[83].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[83][i] = ref[25][i] * ref[163][i];
    std::vector<double>().swap(ref[25]);
    ref[185] = ref[83];
    std::vector<double>().swap(ref[83]);
    ref[84].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[84][i] = ref[28][i] * ref[169][i];
    std::vector<double>().swap(ref[28]);
    ref[186] = ref[84];
    std::vector<double>().swap(ref[84]);
    ref[85].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[85][i] = ref[185][i] + ref[186][i];
    std::vector<double>().swap(ref[186]);
    std::vector<double>().swap(ref[185]);
    ref[86].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[86][i] = ref[6][i] * ref[175][i];
    std::vector<double>().swap(ref[6]);
    ref[187] = ref[86];
    std::vector<double>().swap(ref[86]);
    ref[87].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[87][i] = ref[7][i] * ref[181][i];
    std::vector<double>().swap(ref[7]);
    ref[188] = ref[87];
    std::vector<double>().swap(ref[87]);
    ref[88].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[88][i] = ref[187][i] + ref[188][i];
    std::vector<double>().swap(ref[188]);
    std::vector<double>().swap(ref[187]);
    ref[89].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[89][i] = ref[85][i] + ref[88][i];
    std::vector<double>().swap(ref[85]);
    std::vector<double>().swap(ref[88]);
    ref[90].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[90][i] = ref[89][i] * ref[89][i];
    std::vector<double>().swap(ref[89]);
    ref[189] = ref[90];
    std::vector<double>().swap(ref[90]);
    ref[91].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[91][i] = ref[5][i] * ref[189][i];
    std::vector<double>().swap(ref[189]);
    std::vector<double>().swap(ref[5]);
    ref[190] = ref[91];
    std::vector<double>().swap(ref[91]);
    ref[92].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[92][i] = ref[184][i] + ref[190][i];
    std::vector<double>().swap(ref[190]);
    std::vector<double>().swap(ref[184]);
    ref[93].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[93][i] = ref[8][i] * ref[163][i];
    std::vector<double>().swap(ref[8]);
    ref[191] = ref[93];
    std::vector<double>().swap(ref[93]);
    ref[94].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[94][i] = ref[38][i] * ref[169][i];
    std::vector<double>().swap(ref[38]);
    ref[192] = ref[94];
    std::vector<double>().swap(ref[94]);
    ref[95].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[95][i] = ref[191][i] + ref[192][i];
    std::vector<double>().swap(ref[192]);
    std::vector<double>().swap(ref[191]);
    ref[96].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[96][i] = ref[40][i] * ref[175][i];
    std::vector<double>().swap(ref[40]);
    ref[193] = ref[96];
    std::vector<double>().swap(ref[96]);
    ref[97].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[97][i] = ref[9][i] * ref[181][i];
    std::vector<double>().swap(ref[9]);
    ref[194] = ref[97];
    std::vector<double>().swap(ref[97]);
    ref[98].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[98][i] = ref[193][i] + ref[194][i];
    std::vector<double>().swap(ref[194]);
    std::vector<double>().swap(ref[193]);
    ref[99].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[99][i] = ref[95][i] + ref[98][i];
    std::vector<double>().swap(ref[95]);
    std::vector<double>().swap(ref[98]);
    ref[100].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[100][i] = ref[99][i] * ref[99][i];
    std::vector<double>().swap(ref[99]);
    ref[195] = ref[100];
    std::vector<double>().swap(ref[100]);
    ref[101].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[101][i] = ref[20][i] * ref[195][i];
    std::vector<double>().swap(ref[195]);
    std::vector<double>().swap(ref[20]);
    ref[196] = ref[101];
    std::vector<double>().swap(ref[101]);
    ref[102].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[102][i] = ref[29][i] * ref[163][i];
    std::vector<double>().swap(ref[29]);
    std::vector<double>().swap(ref[163]);
    ref[197] = ref[102];
    std::vector<double>().swap(ref[102]);
    ref[103].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[103][i] = ref[37][i] * ref[169][i];
    std::vector<double>().swap(ref[37]);
    std::vector<double>().swap(ref[169]);
    ref[198] = ref[103];
    std::vector<double>().swap(ref[103]);
    ref[104].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[104][i] = ref[197][i] + ref[198][i];
    std::vector<double>().swap(ref[198]);
    std::vector<double>().swap(ref[197]);
    ref[105].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[105][i] = ref[17][i] * ref[175][i];
    std::vector<double>().swap(ref[17]);
    std::vector<double>().swap(ref[175]);
    ref[199] = ref[105];
    std::vector<double>().swap(ref[105]);
    ref[106].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[106][i] = ref[14][i] * ref[181][i];
    std::vector<double>().swap(ref[14]);
    std::vector<double>().swap(ref[181]);
    ref[200] = ref[106];
    std::vector<double>().swap(ref[106]);
    ref[107].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[107][i] = ref[199][i] + ref[200][i];
    std::vector<double>().swap(ref[200]);
    std::vector<double>().swap(ref[199]);
    ref[108].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[108][i] = ref[104][i] + ref[107][i];
    std::vector<double>().swap(ref[107]);
    std::vector<double>().swap(ref[104]);
    ref[109].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[109][i] = ref[108][i] * ref[108][i];
    std::vector<double>().swap(ref[108]);
    ref[201] = ref[109];
    std::vector<double>().swap(ref[109]);
    ref[110].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[110][i] = ref[30][i] * ref[201][i];
    std::vector<double>().swap(ref[201]);
    std::vector<double>().swap(ref[30]);
    ref[202] = ref[110];
    std::vector<double>().swap(ref[110]);
    ref[111].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[111][i] = ref[196][i] + ref[202][i];
    std::vector<double>().swap(ref[202]);
    std::vector<double>().swap(ref[196]);
    ref[112].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[112][i] = ref[92][i] + ref[111][i];
    std::vector<double>().swap(ref[111]);
    std::vector<double>().swap(ref[92]);
    ref[113].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[113][i] = ref[112][i] * ref[112][i];
    std::vector<double>().swap(ref[112]);
    ref[203] = ref[113];
    std::vector<double>().swap(ref[113]);
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c40"] = ref[203];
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
