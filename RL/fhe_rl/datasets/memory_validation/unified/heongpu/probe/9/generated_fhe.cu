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

    // c15 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c15 = encryptedInputs.at("c11");
    // c14 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c14 = encryptedInputs.at("c10");
    // c1 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c1 = encryptedInputs.at("c13");
    // c2 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c2 = encryptedInputs.at("c0");
    heongpu::Plaintext<SCHEME>& p3 = encodedInputs.at("p1");
    // c4 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c4 = encryptedInputs.at("c2");
    // c5 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c5 = encryptedInputs.at("c9");
    // c6 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c6 = encryptedInputs.at("c5");
    // c7 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c7 = encryptedInputs.at("c7");
    // c8 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c8 = encryptedInputs.at("c3");
    // c9 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c9 = encryptedInputs.at("c6");
    // c10 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c10 = encryptedInputs.at("c8");
    // c11 is a REFERENCE to the live ciphertext in the map (we mutate it in place).
    heongpu::Ciphertext<SCHEME>& c11 = encryptedInputs.at("c12");
    heongpu::Plaintext<SCHEME>& p12 = encodedInputs.at("p15");
    heongpu::Plaintext<SCHEME>& p13 = encodedInputs.at("p4");
    // FHE Operations
    heongpu::Ciphertext<SCHEME> c82(context);
    c82 = c10;
    ops.negate_inplace(c82);
    at_same_level(ops, c82, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c82, c6, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c82, relin_key);
    ops.rescale_inplace(c82);
    at_same_level(ops, c7, c10, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c7, relin_key);
    ops.rescale_inplace(c7);
    c10 = c82;
    at_same_level(ops, c10, c7, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c84(context);
    c84 = c11;
    ops.negate_inplace(c84);
    at_same_level(ops, c84, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c84, c10, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c84, relin_key);
    ops.rescale_inplace(c84);
    heongpu::Ciphertext<SCHEME> c86(context);
    c86 = c15;
    ops.negate_inplace(c86);
    at_same_level(ops, c86, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c86, c6, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c86, relin_key);
    ops.rescale_inplace(c86);
    at_same_level(ops, c14, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c14, relin_key);
    ops.rescale_inplace(c14);
    c15 = c86;
    at_same_level(ops, c15, c14, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c11, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c11, relin_key);
    ops.rescale_inplace(c11);
    c15 = c84;
    at_same_level(ops, c15, c11, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c88(context);
    c88 = c5;
    ops.negate_inplace(c88);
    at_same_level(ops, c88, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    heongpu::Ciphertext<SCHEME> c30(context);
    c30 = c15;
    at_same_level(ops, c30, c88, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c30, relin_key);
    ops.rescale_inplace(c30);
    heongpu::Ciphertext<SCHEME> c90(context);
    c90 = c9;
    ops.negate_inplace(c90);
    at_same_level(ops, c90, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c10, c90, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c10, relin_key);
    ops.rescale_inplace(c10);
    c90 = c8;
    ops.negate_inplace(c90);
    at_same_level(ops, c90, p13, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c6, c90, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c6, relin_key);
    ops.rescale_inplace(c6);
    at_same_level(ops, c4, c8, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c4, relin_key);
    ops.rescale_inplace(c4);
    c90 = c6;
    at_same_level(ops, c90, c4, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c9, c90, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c9, relin_key);
    ops.rescale_inplace(c9);
    c90 = c10;
    at_same_level(ops, c90, c9, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c5, c90, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c5, relin_key);
    ops.rescale_inplace(c5);
    c90 = c30;
    at_same_level(ops, c90, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.negate_inplace(c2);
    at_same_level(ops, c2, p3, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c90, c2, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c90, c1, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c15, p12, [&](auto& a, auto& b) { ops.add_plain_inplace(a, b); });
    at_same_level(ops, c88, c15, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c88, relin_key);
    ops.rescale_inplace(c88);
    at_same_level(ops, c2, c5, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c2, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    at_same_level(ops, c1, c88, [&](auto& a, auto& b) { ops.add_inplace(a, b); });
    ops.rotate_rows_inplace(c1, galois_keys, 1);
    ops.rotate_rows_inplace(c1, galois_keys, 1);
    at_same_level(ops, c90, c1, [&](auto& a, auto& b) { ops.multiply_inplace(a, b); });
    ops.relinearize_inplace(c90, relin_key);
    ops.rescale_inplace(c90);
    c15 = c90;
    ops.rotate_rows_inplace(c15, galois_keys, 1);
    at_same_level(ops, c15, c90, [&](auto& a, auto& b) { ops.add_inplace(a, b); });

    // Store outputs
    encryptedOutputs["c34"] = c15;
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
        encryptedInputs["c2"] = ct;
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
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p1"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p15"] = pt;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        encodedInputs["p4"] = pt;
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
