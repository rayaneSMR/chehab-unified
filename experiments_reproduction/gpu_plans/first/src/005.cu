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
    return {1};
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

#include <stdexcept>

// ---- Memory plan (RL/fhe_rl/heongpu_plan_code.py)
size_t plan_setup_peak = 0;
std::vector<double> plan_ms;    // of each repetition
constexpr auto ON_GPU = heongpu::storage_type::DEVICE;
constexpr auto ON_CPU = heongpu::storage_type::HOST;

// Loads made while the GPU computes, on their own stream. A load waits for the work already queued, which may
// still use the memory it was given; the operation that needs the data waits for the load.
struct Link {
    cudaStream_t copies;
    std::unordered_map<int, cudaEvent_t> ready;
    Link() { check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking)); }
    ~Link() { cudaStreamDestroy(copies); }
    static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
    // The memory of the data is allocated by the load itself, after this event is recorded: a load must be
    // ordered after the frees queued before it, and those are all queued by then.
    void begin() {
        cudaEvent_t e;
        check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaEventRecord(e, cudaStreamDefault));
        check(cudaStreamWaitEvent(copies, e, 0));
        check(cudaEventDestroy(e));
    }
    void end(int id) {
        cudaEvent_t e;
        check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaEventRecord(e, copies));
        ready[id] = e;
    }
    void wait(int id) {
        check(cudaStreamWaitEvent(cudaStreamDefault, ready.at(id), 0));
        check(cudaEventDestroy(ready.at(id)));
        ready.erase(id);
    }
};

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

    encryptedOutputs.clear();   // of the previous repetition
    cudaDeviceSynchronize();
    std::vector<heongpu::Ciphertext<SCHEME>> c(12), h(12);   // on the GPU, on the CPU
    std::vector<heongpu::Plaintext<SCHEME>> p(12);
    const int ring_size = encryptedInputs.at("c1").ring_size(), q_size = encryptedInputs.at("c1").coeff_modulus_count();
    Link link;
    cudaDeviceSynchronize();
    auto t_plan = std::chrono::high_resolution_clock::now();
    c[1] = encryptedInputs.at("c1").copy_at(ON_GPU, 3);
    c[2] = encryptedInputs.at("c0").copy_at(ON_GPU, 3);
    // 0: mul
    c[4] = c[1].copy_at(ON_GPU, c[1].level());
    multiply_inplace_aligned(ops, c[4], c[2]);
    c[1] = heongpu::Ciphertext<SCHEME>();
    c[2] = heongpu::Ciphertext<SCHEME>();
    relin_key.load(3);
    // 1: relin
    c[11] = std::move(c[4]);
    ops.relinearize_inplace(c[11], relin_key);
    ops.rescale_inplace(c[11]);
    relin_key.evict();
    c[4] = heongpu::Ciphertext<SCHEME>();
    galois_keys.load(1, 3);
    // 2: rotate
    c[5] = c[11].copy_at(ON_GPU, c[11].level());
    ops.rotate_rows_inplace(c[5], galois_keys, 1);
    h[11] = c[11].copy_at(ON_CPU, c[11].level());
    c[11] = heongpu::Ciphertext<SCHEME>();
    // 3: rotate
    c[6] = std::move(c[5]);
    ops.rotate_rows_inplace(c[6], galois_keys, 1);
    galois_keys.evict(1);
    c[5] = heongpu::Ciphertext<SCHEME>();
    c[11] = h[11].copy_at(ON_GPU, h[11].level());
    // 4: add
    c[7] = std::move(c[11]);
    add_inplace_aligned(ops, c[7], c[6]);
    c[11] = heongpu::Ciphertext<SCHEME>();
    c[6] = heongpu::Ciphertext<SCHEME>();
    galois_keys.load(1, 3);
    // 5: rotate
    c[8] = c[7].copy_at(ON_GPU, c[7].level());
    ops.rotate_rows_inplace(c[8], galois_keys, 1);
    galois_keys.evict(1);
    // 6: add
    c[9] = std::move(c[7]);
    add_inplace_aligned(ops, c[9], c[8]);
    c[7] = heongpu::Ciphertext<SCHEME>();
    c[8] = heongpu::Ciphertext<SCHEME>();

    // Store outputs
    encryptedOutputs["c13"] = c[9];
    cudaDeviceSynchronize();
    plan_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_plan).count());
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
        keygen.generate_galois_key(galois_keys, secret_key, heongpu::ExecutionOptions().set_storage_type(ON_CPU));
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

    cudaDeviceSynchronize();
    relin_key.store_in_host();
    cudaDeviceSynchronize();
    relin_key.cut_on_host(3);
    galois_keys.cut_on_host(1, 3);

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
        ct.store_in_host();
        encryptedInputs["c0"] = ct;
    }
    {
        heongpu::Plaintext<SCHEME> pt(context);
        encoder.encode(pt, values, scale);
        heongpu::Ciphertext<SCHEME> ct(context);
        encryptor.encrypt(ct, pt);
        ct.store_in_host();
        encryptedInputs["c1"] = ct;
    }
    cudaDeviceSynchronize();
    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encrypt_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_enc_end - t_enc_start).count();

    std::vector<std::vector<double>> ref(12);
    ref[2] = values;
    ref[1] = values;
    ref[4].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[4][i] = ref[1][i] * ref[2][i];
    std::vector<double>().swap(ref[2]);
    std::vector<double>().swap(ref[1]);
    ref[11] = ref[4];
    std::vector<double>().swap(ref[4]);
    ref[5].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[5][i] = ref[11][(i + 1 + slot_count) % slot_count];
    ref[6].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[6][i] = ref[5][(i + 1 + slot_count) % slot_count];
    std::vector<double>().swap(ref[5]);
    ref[7].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[7][i] = ref[11][i] + ref[6][i];
    std::vector<double>().swap(ref[6]);
    std::vector<double>().swap(ref[11]);
    ref[8].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[8][i] = ref[7][(i + 1 + slot_count) % slot_count];
    ref[9].assign(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) ref[9][i] = ref[7][i] + ref[8][i];
    std::vector<double>().swap(ref[8]);
    std::vector<double>().swap(ref[7]);
    std::unordered_map<std::string, std::vector<double>> expectedOutputs;
    expectedOutputs["c13"] = ref[9];
    bool precision_checked = true;

    cudaDeviceSynchronize();
    plan_setup_peak = sampler.peak_used.exchange(0);
    auto t_start = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < repetitions; ++rep) {
        fhe(encryptedInputs, encodedInputs, encryptedOutputs, encodedOutputs, context, encoder, encryptor, ops, relin_key, galois_keys, scale);
    }
    cudaDeviceSynchronize();
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t_end - t_start).count();
    double compute_ms = elapsed / repetitions;

    const std::size_t plan_circuit_peak = sampler.peak_used.load();   // before the decryption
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

    std::cout << "planned_peak_(MB): 19.531\nplanned_time_(ms): 0.7890\n";
    std::cout << "plan_peak_(MB): " << plan_circuit_peak / (1024.0 * 1024.0) << "\n";
    std::cout << "setup_peak_(MB): " << plan_setup_peak / (1024.0 * 1024.0) << "\n";
    const double plan_first = plan_ms.at(0);
    if (plan_ms.size() > 1) plan_ms.erase(plan_ms.begin());
    std::sort(plan_ms.begin(), plan_ms.end());
    std::cout << "plan_first_(ms): " << plan_first << "\nplan_median_later_(ms): " << plan_ms[plan_ms.size() / 2] << "\nplan_fastest_later_(ms): " << plan_ms[0] << "\n";
    return 0;
}
