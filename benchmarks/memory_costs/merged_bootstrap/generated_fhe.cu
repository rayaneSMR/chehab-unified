// Is it faster to merge a linear layer into the bootstrap that precedes it? (HEonGPU 1.1.4, ResNet20's parameters.)
// Runs HEonGPU's real bootstrap with its last matrices (SlotsToCoeffs) replaced by ours:
//   generated_fhe <layer> <stages>     e.g.  conv135 0,5,5,5   or   conv135 2,7,6
// <stages> lists how many of the 15 DFT stages each matrix holds, the matrix applied last first. The layer is always
// in that last matrix: 0 means it stays separate, k > 0 means it is merged with k DFT stages. Each matrix costs one
// level. All variants end at the same level (9), so a variant with fewer matrices has a shorter modulus chain.
// Layer "none" is a bootstrap alone; "none stock" is HEonGPU's, untouched.
// The decrypted result is compared with layer * message: "bits" below about 8 means the variant is wrong.
// Run it with: sbatch scripts/measure_heongpu_costs.sbatch merged_bootstrap
#include <heongpu/heongpu.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "merged_matrix.hpp"

constexpr int OUT_PRIMES = 10, EVAL_MOD = 8, CTS = 4, P_PRIMES = 8, N = 1 << 16, SLOTS = N / 2, STAGES = 15;

static void check_cuda(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}

struct Times { double median, min, max; };
template <class F> static Times time_ms(int runs, F&& f) {
    f();  // warms up the memory pool, not counted
    std::vector<double> v;
    for (int i = 0; i < runs; ++i) {
        check_cuda(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f();
        check_cuda(cudaDeviceSynchronize());
        v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

namespace heongpu {
// Gives access to the protected matrices of the bootstrap.
class OpenBootstrap : public HEArithmeticOperator<Scheme::CKKS> {
    HEContext<Scheme::CKKS> ctx_;

  public:
    OpenBootstrap(HEContext<Scheme::CKKS> context, HEEncoder<Scheme::CKKS>& encoder)
        : HEArithmeticOperator<Scheme::CKKS>(context, encoder), ctx_(context) {}

    int diagonals = 0, babies = 0, giants = 0;

    double scaling() const { return scale_boot_ / (eval_mod_config_.scaling_factor_ / eval_mod_config_.message_ratio_); }

    // Replaces the SlotsToCoeffs matrices. matrices[m] runs on a ciphertext with OUT_PRIMES + 1 + m primes.
    void install(const std::vector<merged::Matrix>& matrices) {
        V_matrixs_rotated_encoded_.clear();
        V_matrixs_index_.clear();
        diags_matrices_bsgs_.clear();
        diags_matrices_bsgs_rot_n1_.clear();
        diags_matrices_bsgs_rot_n2_.clear();
        StoC_piece_ = static_cast<int>(matrices.size());
        const std::vector<Modulus64> primes = ctx_->get_key_modulus();
        const size_t q_size = ctx_->get_ciphertext_modulus_count(), all = ctx_->get_key_modulus_count(), p_size = all - q_size;
        DeviceVector<Data64> full(all * N);
        DeviceVector<Complex64> values(SLOTS);
        static_assert(sizeof(Complex64) == sizeof(merged::C), "complex layout");
        for (size_t m = 0; m < matrices.size(); ++m) {
            const merged::Split s = merged::split(matrices[m]);
            const size_t q = OUT_PRIMES + 1 + m, limbs = q + p_size;
            if (matrices[m].size() * limbs >= 32768) throw std::runtime_error("too many diagonals for HEonGPU's 32-bit offsets");
            DeviceVector<Data64> encoded(matrices[m].size() * limbs * N);
            size_t at = 0;
            for (size_t g = 0; g < s.groups.size(); ++g)
                for (int d : s.groups[g]) {
                    // The giant step rotates the partial sum, so the diagonal is rotated back in advance.
                    const std::vector<merged::C>& v = matrices[m].at(d);
                    std::vector<merged::C> r(SLOTS);
                    for (int i = 0; i < SLOTS; ++i) r[i] = v[(i - s.giants[g] + SLOTS) % SLOTS];
                    check_cuda(cudaMemcpy(values.data(), r.data(), SLOTS * sizeof(merged::C), cudaMemcpyHostToDevice));
                    quick_ckks_encoder_vec_complex(values.data(), full.data(), static_cast<double>(primes[q - 1].value), static_cast<int>(all));
                    check_cuda(cudaMemcpy(encoded.data() + at, full.data(), q * N * sizeof(Data64), cudaMemcpyDeviceToDevice));
                    check_cuda(cudaMemcpy(encoded.data() + at + q * N, full.data() + q_size * N, p_size * N * sizeof(Data64), cudaMemcpyDeviceToDevice));
                    at += limbs * N;
                }
            V_matrixs_rotated_encoded_.push_back(std::move(encoded));
            diags_matrices_bsgs_.push_back(s.groups);
            diags_matrices_bsgs_rot_n1_.push_back(s.giants);
            diags_matrices_bsgs_rot_n2_.push_back(s.babies);
        }
    }

    // Rotation steps of the installed matrices and of CoeffsToSlots; also counts the operations of the former.
    std::vector<int> steps() {
        std::set<int> all;
        auto collect = [&](const std::vector<std::vector<std::vector<int>>>& groups, const std::vector<std::vector<int>>& shifts) {
            for (size_t m = 0; m < groups.size(); ++m)
                for (size_t g = 0; g < groups[m].size(); ++g) {
                    all.insert(shifts[m][g]);
                    for (int d : groups[m][g]) all.insert(d - shifts[m][g]);
                }
        };
        collect(diags_matrices_bsgs_, diags_matrices_bsgs_rot_n1_);
        collect(diags_matrices_inv_bsgs_, diags_matrices_inv_bsgs_rot_n1_);
        all.erase(0);
        diagonals = babies = giants = 0;
        for (size_t m = 0; m < diags_matrices_bsgs_.size(); ++m) {
            for (const auto& g : diags_matrices_bsgs_[m]) diagonals += static_cast<int>(g.size());
            babies += static_cast<int>(diags_matrices_bsgs_rot_n2_[m].size());
            giants += static_cast<int>(diags_matrices_bsgs_rot_n1_[m].size());
        }
        return std::vector<int>(all.begin(), all.end());
    }

    Ciphertext<Scheme::CKKS> last_matrices(Ciphertext<Scheme::CKKS>& in, Galoiskey<Scheme::CKKS>& keys) {
        return multiply_matrix(in, V_matrixs_rotated_encoded_, diags_matrices_bsgs_, diags_matrices_bsgs_rot_n1_,
                               diags_matrices_bsgs_rot_n2_, keys);
    }
};
}  // namespace heongpu

static std::vector<int> read_layer(const std::string& path, const std::string& name) {
    if (name == "none") return {};
    std::ifstream in(path);
    std::string line, word;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        int count = 0, x = 0;
        if (!(s >> word) || word != name || !(s >> count)) continue;
        std::vector<int> v;
        while (s >> x) v.push_back(x);
        if (static_cast<int>(v.size()) != count) throw std::runtime_error("layer " + name + " is truncated");
        return v;
    }
    throw std::runtime_error("no layer " + name + " in " + path);
}

static void run(const std::string& name, const std::string& spec) {
    constexpr auto SCHEME = heongpu::Scheme::CKKS;
    const bool stock = spec == "stock";
    std::vector<int> stages;
    std::istringstream list(stock ? "5,5,5" : spec);
    for (std::string part; std::getline(list, part, ',');) stages.push_back(std::stoi(part));
    int total = 0;
    for (int s : stages) total += s;
    if (total != STAGES) throw std::runtime_error("the stages must add up to 15");
    const char* folder = std::getenv("TEST_DIR");
    const std::vector<int> offsets = read_layer(std::string(folder ? folder : ".") + "/layers.txt", name);
    const int levels = static_cast<int>(stages.size());

    std::vector<int> q_bits(OUT_PRIMES, 40), p_bits(P_PRIMES, 60);
    q_bits[0] = 55;
    q_bits.insert(q_bits.end(), levels, 39);
    q_bits.insert(q_bits.end(), EVAL_MOD, 60);
    q_bits.insert(q_bits.end(), CTS, 56);
    const double scale = std::pow(2.0, 40);

    heongpu::HEContext<SCHEME> context = heongpu::GenHEContext<SCHEME>();
    context->set_poly_modulus_degree(N);
    context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
    heongpu::MemoryPoolConfig pool = heongpu::MemoryPoolConfig::Defaults();
    pool.max_host_bytes = static_cast<size_t>(16) << 30;
    context->generate(pool);

    heongpu::HEKeyGenerator<SCHEME> keygen(context);
    heongpu::Secretkey<SCHEME> secret_key(context, 192), sparse_key(context, 32);
    keygen.generate_secret_key(secret_key);
    keygen.generate_secret_key(sparse_key);
    heongpu::Publickey<SCHEME> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    heongpu::Relinkey<SCHEME> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);
    heongpu::Switchkey<SCHEME> to_sparse(context), to_dense(context);
    keygen.generate_switch_key(to_sparse, sparse_key, secret_key);
    keygen.generate_switch_key(to_dense, secret_key, sparse_key);

    heongpu::HEEncoder<SCHEME> encoder(context);
    heongpu::HEEncryptor<SCHEME> encryptor(context, public_key);
    heongpu::HEDecryptor<SCHEME> decryptor(context, secret_key);
    heongpu::OpenBootstrap ops(context, encoder);

    const int stc = OUT_PRIMES + levels - 1, eval_mod = stc + EVAL_MOD, cts = eval_mod + CTS;
    heongpu::BootstrappingConfig config(
        heongpu::EncodingMatrixConfig(heongpu::LinearTransformType::SLOTS_TO_COEFFS, stc),
        heongpu::EvalModConfig(eval_mod),
        heongpu::EncodingMatrixConfig(heongpu::LinearTransformType::COEFFS_TO_SLOTS, cts));
    ops.generate_bootstrapping_params(scale, config);
    const merged::Matrix layer = merged::random_layer(offsets, SLOTS);
    if (!stock) ops.install(merged::build(layer, stages, SLOTS, ops.scaling()));
    std::vector<int> steps = ops.steps();
    heongpu::Galoiskey<SCHEME> keys(context, steps);
    keygen.generate_galois_key(keys, secret_key);

    std::vector<double> values(SLOTS);
    for (int i = 0; i < SLOTS; ++i) values[i] = ((i * 7919L) % 17 + 1) / 17.0;
    heongpu::Plaintext<SCHEME> plain(context);
    encoder.encode(plain, values, scale);
    heongpu::Ciphertext<SCHEME> top(context);
    encryptor.encrypt(top, plain);
    for (int i = 0; i < EVAL_MOD + CTS; ++i) ops.mod_drop_inplace(top);
    heongpu::Ciphertext<SCHEME> bottom = top;
    for (int i = 0; i < OUT_PRIMES + levels - 1; ++i) ops.mod_drop_inplace(bottom);

    // The input is copied, since it may be modified.
    auto bootstrap = [&] {
        heongpu::Ciphertext<SCHEME> in = bottom;
        return ops.regular_bootstrapping(in, keys, relin_key, &to_sparse, &to_dense);
    };
    const Times last = time_ms(21, [&] { ops.last_matrices(top, keys); });
    const Times boot = time_ms(21, [&] { bootstrap(); });

    heongpu::Ciphertext<SCHEME> out = bootstrap();
    if (out.level() != OUT_PRIMES - 1) throw std::runtime_error("the result is at level " + std::to_string(out.level()));
    heongpu::Plaintext<SCHEME> decrypted(context);
    decryptor.decrypt(decrypted, out);
    std::vector<double> got;
    encoder.decode(got, decrypted);
    std::vector<merged::C> want(values.begin(), values.end());
    if (!layer.empty()) want = merged::times(layer, want);
    double worst = 0;
    for (int i = 0; i < SLOTS; ++i) worst = std::max(worst, std::abs(got.at(i) - want[i].real()));

    std::printf("COST\t%s\t%s\t%d\t%d\t%d\t%d\t%zu\t%.2f\t%.2f\t%.2f\t%.2f\t%.1f\n", name.c_str(), spec.c_str(), levels, ops.diagonals,
                ops.babies, ops.giants, steps.size(), last.median, boot.median, boot.min, boot.max, -std::log2(worst));
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <layer> <stages>\n", argv[0]); return 2; }
    try {
        run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::printf("COST\t%s\t%s\tfailed: %s\n", argv[1], argv[2], e.what());
        std::fflush(stdout);
        std::_Exit(1);
    }
    return 0;
}
