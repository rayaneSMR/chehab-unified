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
    return {4};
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

    // c24 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c24 = encryptedInputs.at("c11");
    // c23 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c23 = encryptedInputs.at("c10");
    // c22 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c22 = encryptedInputs.at("c6");
    // c21 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c21 = encryptedInputs.at("c3");
    // c20 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c20 = encryptedInputs.at("c7");
    // c19 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c19 = encryptedInputs.at("c5");
    // c18 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c18 = encryptedInputs.at("c20");
    // c17 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c17 = encryptedInputs.at("c12");
    // c16 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c16 = encryptedInputs.at("c8");
    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c4");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c13");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c22");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c19");
    // c3 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c3 = encryptedInputs.at("c18");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c17");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c23");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c15");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c14");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c21");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c0");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c16");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c1");
    // c12 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c12 = encryptedInputs.at("c2");
    // c13 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c13 = encryptedInputs.at("c9");
    // FHE Operations
    multiply_inplace_aligned(ops, c1, c22);
    ops.relinearize_inplace(c1, relin_key);
    ops.rescale_inplace(c1);
    multiply_inplace_aligned(ops, c8, c15);
    ops.relinearize_inplace(c8, relin_key);
    ops.rescale_inplace(c8);
    heongpu::Ciphertext<SCHEME> c28(context);
    c28 = c1;
    add_inplace_aligned(ops, c28, c8);
    multiply_inplace_aligned(ops, c18, c12);
    ops.relinearize_inplace(c18, relin_key);
    ops.rescale_inplace(c18);
    multiply_inplace_aligned(ops, c2, c9);
    ops.relinearize_inplace(c2, relin_key);
    ops.rescale_inplace(c2);
    heongpu::Ciphertext<SCHEME> c31(context);
    c31 = c18;
    add_inplace_aligned(ops, c31, c2);
    add_inplace_aligned(ops, c28, c31);
    multiply_inplace_aligned(ops, c28, c28);
    ops.relinearize_inplace(c28, relin_key);
    ops.rescale_inplace(c28);
    multiply_inplace_aligned(ops, c5, c28);
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    multiply_inplace_aligned(ops, c4, c22);
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    multiply_inplace_aligned(ops, c10, c15);
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    c31 = c4;
    add_inplace_aligned(ops, c31, c10);
    multiply_inplace_aligned(ops, c6, c12);
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    multiply_inplace_aligned(ops, c7, c9);
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    heongpu::Ciphertext<SCHEME> c40(context);
    c40 = c6;
    add_inplace_aligned(ops, c40, c7);
    add_inplace_aligned(ops, c31, c40);
    multiply_inplace_aligned(ops, c31, c31);
    ops.relinearize_inplace(c31, relin_key);
    ops.rescale_inplace(c31);
    multiply_inplace_aligned(ops, c3, c31);
    ops.relinearize_inplace(c3, relin_key);
    ops.rescale_inplace(c3);
    c40 = c5;
    add_inplace_aligned(ops, c40, c3);
    multiply_inplace_aligned(ops, c17, c22);
    ops.relinearize_inplace(c17, relin_key);
    ops.rescale_inplace(c17);
    multiply_inplace_aligned(ops, c24, c15);
    ops.relinearize_inplace(c24, relin_key);
    ops.rescale_inplace(c24);
    heongpu::Ciphertext<SCHEME> c47(context);
    c47 = c17;
    add_inplace_aligned(ops, c47, c24);
    multiply_inplace_aligned(ops, c23, c12);
    ops.relinearize_inplace(c23, relin_key);
    ops.rescale_inplace(c23);
    multiply_inplace_aligned(ops, c13, c9);
    ops.relinearize_inplace(c13, relin_key);
    ops.rescale_inplace(c13);
    heongpu::Ciphertext<SCHEME> c50(context);
    c50 = c23;
    add_inplace_aligned(ops, c50, c13);
    add_inplace_aligned(ops, c47, c50);
    multiply_inplace_aligned(ops, c47, c47);
    ops.relinearize_inplace(c47, relin_key);
    ops.rescale_inplace(c47);
    multiply_inplace_aligned(ops, c14, c47);
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    multiply_inplace_aligned(ops, c20, c22);
    ops.relinearize_inplace(c20, relin_key);
    ops.rescale_inplace(c20);
    multiply_inplace_aligned(ops, c15, c19);
    ops.relinearize_inplace(c15, relin_key);
    ops.rescale_inplace(c15);
    c22 = c20;
    add_inplace_aligned(ops, c22, c15);
    multiply_inplace_aligned(ops, c12, c21);
    ops.relinearize_inplace(c12, relin_key);
    ops.rescale_inplace(c12);
    multiply_inplace_aligned(ops, c9, c11);
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    c11 = c12;
    add_inplace_aligned(ops, c11, c9);
    add_inplace_aligned(ops, c22, c11);
    multiply_inplace_aligned(ops, c22, c22);
    ops.relinearize_inplace(c22, relin_key);
    ops.rescale_inplace(c22);
    multiply_inplace_aligned(ops, c16, c22);
    ops.relinearize_inplace(c16, relin_key);
    ops.rescale_inplace(c16);
    c11 = c14;
    add_inplace_aligned(ops, c11, c16);
    add_inplace_aligned(ops, c40, c11);
    c11 = c40;
    ops.rotate_rows_inplace(c11, galois_keys, 4);
    multiply_inplace_aligned(ops, c40, c11);
    ops.relinearize_inplace(c40, relin_key);
    ops.rescale_inplace(c40);

    // Store outputs
    encryptedOutputs["c27"] = c40;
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
    std::vector<int> q_bits = {55, 40, 40, 40, 40, 40};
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
        encryptedInputs["c3"] = ct;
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

    std::vector<std::vector<double>> ref(117);
    ref[24] = values;
    ref[23] = values;
    ref[22] = values;
    ref[21] = values;
    ref[20] = values;
    ref[19] = values;
    ref[18] = values;
    ref[17] = values;
    ref[16] = values;
    ref[15] = values;
    ref[14] = values;
    ref[1] = values;
    ref[2] = values;
    ref[3] = values;
    ref[4] = values;
    ref[5] = values;
    ref[6] = values;
    ref[7] = values;
    ref[8] = values;
    ref[9] = values;
    ref[10] = values;
    ref[11] = values;
    ref[12] = values;
    ref[13] = values;
    ref[26].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[26][i] = ref[1][i] * ref[22][i];
    std::vector<double>().swap(ref[1]);
    ref[92] = ref[26];
    std::vector<double>().swap(ref[26]);
    ref[27].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[27][i] = ref[8][i] * ref[15][i];
    std::vector<double>().swap(ref[8]);
    ref[93] = ref[27];
    std::vector<double>().swap(ref[27]);
    ref[28].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[28][i] = ref[92][i] + ref[93][i];
    std::vector<double>().swap(ref[92]);
    std::vector<double>().swap(ref[93]);
    ref[29].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[29][i] = ref[12][i] * ref[18][i];
    std::vector<double>().swap(ref[18]);
    ref[94] = ref[29];
    std::vector<double>().swap(ref[29]);
    ref[30].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[30][i] = ref[2][i] * ref[9][i];
    std::vector<double>().swap(ref[2]);
    ref[95] = ref[30];
    std::vector<double>().swap(ref[30]);
    ref[31].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[31][i] = ref[94][i] + ref[95][i];
    std::vector<double>().swap(ref[95]);
    std::vector<double>().swap(ref[94]);
    ref[32].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[32][i] = ref[28][i] + ref[31][i];
    std::vector<double>().swap(ref[28]);
    std::vector<double>().swap(ref[31]);
    ref[33].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[33][i] = ref[32][i] * ref[32][i];
    std::vector<double>().swap(ref[32]);
    ref[96] = ref[33];
    std::vector<double>().swap(ref[33]);
    ref[34].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[34][i] = ref[5][i] * ref[96][i];
    std::vector<double>().swap(ref[5]);
    std::vector<double>().swap(ref[96]);
    ref[97] = ref[34];
    std::vector<double>().swap(ref[34]);
    ref[35].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[35][i] = ref[4][i] * ref[22][i];
    std::vector<double>().swap(ref[4]);
    ref[98] = ref[35];
    std::vector<double>().swap(ref[35]);
    ref[36].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[36][i] = ref[10][i] * ref[15][i];
    std::vector<double>().swap(ref[10]);
    ref[99] = ref[36];
    std::vector<double>().swap(ref[36]);
    ref[37].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[37][i] = ref[98][i] + ref[99][i];
    std::vector<double>().swap(ref[98]);
    std::vector<double>().swap(ref[99]);
    ref[38].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[38][i] = ref[6][i] * ref[12][i];
    std::vector<double>().swap(ref[6]);
    ref[100] = ref[38];
    std::vector<double>().swap(ref[38]);
    ref[39].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[39][i] = ref[7][i] * ref[9][i];
    std::vector<double>().swap(ref[7]);
    ref[101] = ref[39];
    std::vector<double>().swap(ref[39]);
    ref[40].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[40][i] = ref[100][i] + ref[101][i];
    std::vector<double>().swap(ref[100]);
    std::vector<double>().swap(ref[101]);
    ref[41].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[41][i] = ref[37][i] + ref[40][i];
    std::vector<double>().swap(ref[37]);
    std::vector<double>().swap(ref[40]);
    ref[42].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[42][i] = ref[41][i] * ref[41][i];
    std::vector<double>().swap(ref[41]);
    ref[102] = ref[42];
    std::vector<double>().swap(ref[42]);
    ref[43].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[43][i] = ref[3][i] * ref[102][i];
    std::vector<double>().swap(ref[3]);
    std::vector<double>().swap(ref[102]);
    ref[103] = ref[43];
    std::vector<double>().swap(ref[43]);
    ref[44].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[44][i] = ref[97][i] + ref[103][i];
    std::vector<double>().swap(ref[97]);
    std::vector<double>().swap(ref[103]);
    ref[45].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[45][i] = ref[17][i] * ref[22][i];
    std::vector<double>().swap(ref[17]);
    ref[104] = ref[45];
    std::vector<double>().swap(ref[45]);
    ref[46].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[46][i] = ref[15][i] * ref[24][i];
    std::vector<double>().swap(ref[24]);
    ref[105] = ref[46];
    std::vector<double>().swap(ref[46]);
    ref[47].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[47][i] = ref[104][i] + ref[105][i];
    std::vector<double>().swap(ref[104]);
    std::vector<double>().swap(ref[105]);
    ref[48].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[48][i] = ref[12][i] * ref[23][i];
    std::vector<double>().swap(ref[23]);
    ref[106] = ref[48];
    std::vector<double>().swap(ref[48]);
    ref[49].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[49][i] = ref[9][i] * ref[13][i];
    std::vector<double>().swap(ref[13]);
    ref[107] = ref[49];
    std::vector<double>().swap(ref[49]);
    ref[50].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[50][i] = ref[106][i] + ref[107][i];
    std::vector<double>().swap(ref[107]);
    std::vector<double>().swap(ref[106]);
    ref[51].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[51][i] = ref[47][i] + ref[50][i];
    std::vector<double>().swap(ref[47]);
    std::vector<double>().swap(ref[50]);
    ref[52].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[52][i] = ref[51][i] * ref[51][i];
    std::vector<double>().swap(ref[51]);
    ref[108] = ref[52];
    std::vector<double>().swap(ref[52]);
    ref[53].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[53][i] = ref[14][i] * ref[108][i];
    std::vector<double>().swap(ref[108]);
    std::vector<double>().swap(ref[14]);
    ref[109] = ref[53];
    std::vector<double>().swap(ref[53]);
    ref[54].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[54][i] = ref[20][i] * ref[22][i];
    std::vector<double>().swap(ref[20]);
    std::vector<double>().swap(ref[22]);
    ref[110] = ref[54];
    std::vector<double>().swap(ref[54]);
    ref[55].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[55][i] = ref[15][i] * ref[19][i];
    std::vector<double>().swap(ref[19]);
    std::vector<double>().swap(ref[15]);
    ref[111] = ref[55];
    std::vector<double>().swap(ref[55]);
    ref[56].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[56][i] = ref[110][i] + ref[111][i];
    std::vector<double>().swap(ref[111]);
    std::vector<double>().swap(ref[110]);
    ref[57].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[57][i] = ref[12][i] * ref[21][i];
    std::vector<double>().swap(ref[21]);
    std::vector<double>().swap(ref[12]);
    ref[112] = ref[57];
    std::vector<double>().swap(ref[57]);
    ref[58].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[58][i] = ref[9][i] * ref[11][i];
    std::vector<double>().swap(ref[11]);
    std::vector<double>().swap(ref[9]);
    ref[113] = ref[58];
    std::vector<double>().swap(ref[58]);
    ref[59].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[59][i] = ref[112][i] + ref[113][i];
    std::vector<double>().swap(ref[113]);
    std::vector<double>().swap(ref[112]);
    ref[60].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[60][i] = ref[56][i] + ref[59][i];
    std::vector<double>().swap(ref[59]);
    std::vector<double>().swap(ref[56]);
    ref[61].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[61][i] = ref[60][i] * ref[60][i];
    std::vector<double>().swap(ref[60]);
    ref[114] = ref[61];
    std::vector<double>().swap(ref[61]);
    ref[62].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[62][i] = ref[16][i] * ref[114][i];
    std::vector<double>().swap(ref[114]);
    std::vector<double>().swap(ref[16]);
    ref[115] = ref[62];
    std::vector<double>().swap(ref[62]);
    ref[63].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[63][i] = ref[109][i] + ref[115][i];
    std::vector<double>().swap(ref[115]);
    std::vector<double>().swap(ref[109]);
    ref[64].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[64][i] = ref[44][i] + ref[63][i];
    std::vector<double>().swap(ref[63]);
    std::vector<double>().swap(ref[44]);
    ref[65].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[65][i] = ref[64][(i + 4 + slot_count) % slot_count];
    ref[66].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[66][i] = ref[64][i] * ref[65][i];
    std::vector<double>().swap(ref[65]);
    std::vector<double>().swap(ref[64]);
    ref[116] = ref[66];
    std::vector<double>().swap(ref[66]);
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c27"] = ref[116];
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
