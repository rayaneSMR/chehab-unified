// Stand-in for HEonGPU v1.1.4 with scripts/patch_heongpu_cut_keys.py, for tests/test_heongpu_plan_code.py.
// It computes on the values themselves and counts the GPU memory with the buffers of the library's code
// (keys, ciphertexts, plaintexts, and the temporaries of each operation). An operation fails if its data is
// not on the GPU, is still being loaded, is empty, or if a key was cut below its level.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Data64 = std::uint64_t;

namespace heongpu {
enum class sec_level_type { none, sec128 };
enum class Scheme { BFV, CKKS };
enum class storage_type { HOST, DEVICE };
struct ExecutionOptions {
    storage_type storage_ = storage_type::DEVICE;
    ExecutionOptions& set_storage_type(storage_type s) { storage_ = s; return *this; }
};
struct MemoryPoolConfig { size_t max_host_bytes = 0; static MemoryPoolConfig Defaults() { return {}; } };
struct MemoryPool {
    size_t used = 0, peak = 0;
    static MemoryPool& instance() { static MemoryPool p; return p; }
    size_t get_current_device_pool_memory_usage() { return used; }
    void add(size_t b) { used += b; peak = std::max(peak, used); }
};
[[noreturn]] inline void fail(const std::string& why) { std::cout << "STUB ERROR: " << why << std::endl; std::_Exit(3); }

struct Gpu {                                                // words on the GPU
    size_t words = 0;
    std::shared_ptr<bool> loading;
    Gpu() = default;
    explicit Gpu(size_t w) : words(w) { MemoryPool::instance().add(8 * w); }
    Gpu(const Gpu&) = delete;
    Gpu(Gpu&& o) noexcept : words(std::exchange(o.words, 0)), loading(std::move(o.loading)) {}
    Gpu& operator=(Gpu&& o) noexcept { if (this != &o) { clear(); words = std::exchange(o.words, 0); loading = std::move(o.loading); } return *this; }
    ~Gpu() { clear(); }
    void clear() {
        if (words && loading && *loading) fail("memory freed during its load");
        MemoryPool::instance().used -= 8 * words;
        words = 0;
    }
    void load(cudaStream_t s) {
        if (!s) return;
        if (!stub_ordered) fail("a load does not wait for the memory's previous use");
        loading = std::make_shared<bool>(true);
        stub_loads.push_back(loading);
    }
    void ready(const char* what) const {
        if (!words) fail(std::string(what) + " is not on the GPU");
        if (loading && *loading) fail(std::string(what) + " is still being loaded");
    }
};

template <Scheme S> struct ContextData {
    int n = 0, q = 0, p = 0;
    void set_poly_modulus_degree(int v) { n = v; }
    int get_poly_modulus_degree() const { return n; }
    void set_coeff_modulus_bit_sizes(std::vector<int> a, std::vector<int> b) { q = a.size(); p = b.size(); }
    void generate(MemoryPoolConfig = {}) {}
    size_t digits(int k) const { return (k + p - 1) / p; }
    size_t key(int k) const { return 2 * digits(k) * (k + p) * size_t(n); }     // words of a key cut to k primes
};
template <Scheme S> using HEContext = std::shared_ptr<ContextData<S>>;
template <Scheme S> HEContext<S> GenHEContext() { return std::make_shared<ContextData<S>>(); }
template <Scheme S> HEContext<S> GenHEContext(sec_level_type) { return GenHEContext<S>(); }

template <Scheme S> struct Data {
    std::vector<double> v;
    int n_ = 0, q_ = 0, depth_ = 0, polys = 0;
    double scale_ = 0;
    bool unrescaled = false;
    storage_type at = storage_type::DEVICE;
    Gpu gpu;
    std::shared_ptr<bool> arriving;                         // on its way to the CPU
    void arrived() const { if (arriving && *arriving) fail("read on the CPU before its data has arrived"); }
    Data() = default;
    Data(const Data& o) { *this = o; }
    Data(Data&&) = default;
    Data& operator=(Data&&) = default;
    size_t words(int depth) const { return size_t(polys) * (q_ - depth) * n_; }
    Data& operator=(const Data& o) {
        if (this == &o) return *this;
        o.arrived();
        if (o.at == storage_type::DEVICE && !o.v.empty()) o.gpu.ready("a copied object");
        v = o.v; n_ = o.n_; q_ = o.q_; depth_ = o.depth_; polys = o.polys; scale_ = o.scale_; unrescaled = o.unrescaled;
        if (o.at == storage_type::HOST) gpu = Gpu();
        else if (gpu.words != o.gpu.words) gpu = Gpu(o.gpu.words);
        at = o.at;
        return *this;
    }
    void store_in_host() { gpu.ready("a stored object"); gpu = Gpu(); at = storage_type::HOST; }
    int depth() const { return depth_; }
    int level() const { return q_ - 1 - depth_; }
    void get_data(std::vector<Data64>& out) const { out.clear(); for (double x : v) out.push_back(static_cast<Data64>(std::llround(x * 1e9))); }
    void copy_to(Data& out, storage_type where, int level, cudaStream_t s) const {
        if (v.empty()) fail("copy of an empty object");
        arrived();
        if (at == storage_type::DEVICE) gpu.ready("a copied object");
        out.v = v; out.n_ = n_; out.q_ = q_; out.polys = polys; out.scale_ = scale_; out.unrescaled = unrescaled;
        out.depth_ = std::max(depth_, q_ - 1 - level);
        out.at = where;
        if (where == storage_type::DEVICE) { out.gpu = Gpu(out.words(out.depth_)); out.gpu.load(s); }
    }
};
template <Scheme S> struct Ciphertext : Data<S> {
    Ciphertext() = default;
    explicit Ciphertext(HEContext<S> c) { this->n_ = c->n; this->q_ = c->q; this->polys = 2; this->gpu = Gpu(this->words(0)); }
    int ring_size() const { return this->n_; }
    int coeff_modulus_count() const { return this->q_; }
    Ciphertext copy_at(storage_type w, int level, cudaStream_t s = 0) const { Ciphertext o; this->copy_to(o, w, level, s); return o; }
};
template <Scheme S> struct Plaintext : Data<S> {
    Plaintext() = default;
    explicit Plaintext(HEContext<S> c) { this->n_ = c->n; this->q_ = c->q; this->polys = 1; }
    void store_in_host() {                                  // v1.1.4 does not wait for the copy, unlike a ciphertext
        Data<S>::store_in_host();
        stub_stores.push_back(this->arriving = std::make_shared<bool>(true));
    }
    Plaintext copy_at(storage_type w, int level, int n, int q, cudaStream_t s = 0) const {
        if (n != this->n_ || q != this->q_) fail("wrong ring or modulus for a plaintext");
        Plaintext o; this->copy_to(o, w, level, s); return o;
    }
};
template <Scheme S> struct Secretkey { explicit Secretkey(HEContext<S>, int = 0) {} };
template <Scheme S> struct Publickey { explicit Publickey(HEContext<S>) {} };

struct Key {                                                // a switching key: its primes on each side
    int host = 0, here = 0;
    Gpu gpu;
    Key() = default;
    Key(const Key& o) : host(o.host), here(o.here), gpu(o.gpu.words) {}
};
template <Scheme S> struct KeyOps {
    HEContext<S> c;
    bool on_cpu = false;
    void cut(Key& k, int level) { if (!on_cpu) fail("key not stored on the CPU"); k.host = std::min(k.host, level + 1); }
    void load(Key& k, int level, cudaStream_t s) {
        if (!on_cpu) fail("key not stored on the CPU");
        const int from = k.gpu.words ? k.here : k.host;
        if (k.gpu.words) k.gpu.ready("a cut key");
        if (level + 1 > from) fail("key cut below the level asked");
        if (k.gpu.words && from == level + 1) return;
        Gpu g(c->key(level + 1));
        if (!k.gpu.words) g.load(s);
        k.gpu = std::move(g);
        k.here = level + 1;
    }
    void use(const Key& k, int primes) const {
        k.gpu.ready("a switching key");
        if (k.here < primes) fail("key cut below the ciphertext's level");
    }
};
template <Scheme S> struct Relinkey : KeyOps<S> {
    Key k;
    explicit Relinkey(HEContext<S> x) { this->c = x; }
    Gpu not_freed;                                          // v1.1.4: store_in_host resizes the key to 0 without freeing its memory
    void store_in_host() { this->on_cpu = true; k.host = k.here; not_freed = std::move(k.gpu); }
    void cut_on_host(int level) { this->cut(k, level); }
    void load(int level, cudaStream_t s = 0) { KeyOps<S>::load(k, level, s); not_freed = Gpu(); }
    void evict() { k.gpu = Gpu(); not_freed = Gpu(); }
};
template <Scheme S> struct Galoiskey : KeyOps<S> {
    std::map<int, Key> keys;
    Galoiskey(HEContext<S> x, std::vector<int>& steps) { this->c = x; for (int s : steps) keys[s]; }
    void cut_on_host(int shift, int level) { this->cut(keys.at(shift), level); }
    void load(int shift, int level, cudaStream_t s = 0) { KeyOps<S>::load(keys.at(shift), level, s); }
    void evict(int shift) { keys.at(shift).gpu = Gpu(); }
    void save(std::ostream&) {}
};
template <Scheme S> struct HEKeyGenerator {
    HEContext<S> c;
    explicit HEKeyGenerator(HEContext<S> x) : c(x) {}
    void generate_secret_key(Secretkey<S>&) {}
    void generate_public_key(Publickey<S>&, Secretkey<S>&) {}
    void generate_relin_key(Relinkey<S>& r, Secretkey<S>&) { r.k.here = c->q; r.k.gpu = Gpu(c->key(c->q)); }
    void generate_galois_key(Galoiskey<S>& g, Secretkey<S>&, ExecutionOptions o = {}) {
        g.on_cpu = o.storage_ == storage_type::HOST;
        for (auto& [s, k] : g.keys) {
            k.host = k.here = c->q;
            Gpu made(c->key(c->q));
            if (!g.on_cpu) k.gpu = std::move(made);
        }
    }
};
template <Scheme S> struct HEEncoder {
    HEContext<S> c;
    explicit HEEncoder(HEContext<S> x) : c(x) {}
    size_t slot_count() const { return c->n / 2; }
    void encode(Plaintext<S>& p, const std::vector<double>& v, double scale) {
        p.v = v; p.v.resize(slot_count(), 0.0); p.scale_ = scale; p.depth_ = 0; p.at = storage_type::DEVICE; p.gpu = Gpu(p.words(0));
    }
    void decode(std::vector<double>& out, const Plaintext<S>& p) { out = p.v; }
};
template <Scheme S> struct HEEncryptor {
    HEEncryptor(HEContext<S>, Publickey<S>&) {}
    void encrypt(Ciphertext<S>& c, const Plaintext<S>& p) { c.v = p.v; c.scale_ = p.scale_; }
};
template <Scheme S> struct HEDecryptor {
    HEDecryptor(HEContext<S>, Secretkey<S>&) {}
    void decrypt(Plaintext<S>& p, const Ciphertext<S>& c) { p.v = c.v; }
};
template <Scheme S> struct HEArithmeticOperator {
    using C = Ciphertext<S>; using P = Plaintext<S>;
    HEContext<S> c;
    HEArithmeticOperator(HEContext<S> x, HEEncoder<S>&) : c(x) {}
    size_t n() const { return c->n; }
    size_t full() const { return c->q + c->p; }
    void check(const C& x) const { if (x.v.empty()) fail("empty ciphertext"); x.gpu.ready("a ciphertext"); }
    template <class T> void pair(const C& x, const T& y) const {
        check(x);
        if (y.v.empty()) fail("empty operand");
        y.gpu.ready("an operand");
        if (x.depth_ != y.depth_) fail("operands at different levels");
    }
    template <class T, class F> void each(C& x, const T& y, F f) { for (size_t i = 0; i < x.v.size(); ++i) x.v[i] = f(x.v[i], y.v[i]); }
    template <class T> void sum(const C& x, const T& y) const { if (x.unrescaled != y.unrescaled) fail("addition at different scales"); }
    // add, sub, negate and multiply_plain compute into a new buffer, swapped in
    void swap_in(C& x) { Gpu out(x.words(x.depth_)); x.gpu = std::move(out); }
    void add_inplace(C& x, C& y) { pair(x, y); sum(x, y); each(x, y, [](double a, double b) { return a + b; }); x.polys = std::max(x.polys, y.polys); swap_in(x); }
    void sub_inplace(C& x, C& y) { pair(x, y); sum(x, y); each(x, y, [](double a, double b) { return a - b; }); x.polys = std::max(x.polys, y.polys); swap_in(x); }
    void add_plain_inplace(C& x, P& y) { pair(x, y); each(x, y, [](double a, double b) { return a + b; }); }
    void sub_plain_inplace(C& x, P& y) { pair(x, y); each(x, y, [](double a, double b) { return a - b; }); }
    void negate_inplace(C& x) { check(x); for (double& a : x.v) a = -a; swap_in(x); }
    void multiply_plain_inplace(C& x, P& y) { pair(x, y); if (x.unrescaled) fail("product of a product"); each(x, y, [](double a, double b) { return a * b; }); x.unrescaled = true; swap_in(x); }
    void multiply_inplace(C& x, C& y) {
        pair(x, y);
        if (x.unrescaled || y.unrescaled || x.polys != 2 || y.polys != 2) fail("product of a product");
        Gpu out(3 * (c->q - x.depth_) * n());
        for (size_t i = 0; i < x.v.size(); ++i) x.v[i] *= y.v[i];
        x.polys = 3; x.unrescaled = true; x.gpu = std::move(out);
    }
    void relinearize_inplace(C& x, Relinkey<S>& k) {
        check(x); k.use(k.k, c->q - x.depth_);
        if (x.polys != 3) fail("nothing to relinearize");
        Gpu temp(n() * c->q * full() + 2 * n() * full());
        x.polys = 2;
    }
    void rescale_inplace(C& x) {
        check(x);
        if (!x.unrescaled) fail("Ciphertexts can not be rescaled!");
        if (x.depth_ >= c->q - 1) fail("no prime left to rescale");
        Gpu temp(4 * n() * full());
        ++x.depth_; x.unrescaled = false;
    }
    void mod_drop_inplace(C& x) { check(x); Gpu temp(n() * c->q); ++x.depth_; }
    void mod_drop_inplace(P& x) { ++x.depth_; }
    void rotate_rows_inplace(C& x, Galoiskey<S>& g, int step) {
        check(x);
        if (x.polys != 2) fail("rotation before relinearization");
        const Key& k = g.keys.at(step);
        g.use(k, c->q - x.depth_);
        Gpu out(2 * n() * (c->q - x.depth_));
        Gpu temp(5 * n() * c->q + 2 * n() * c->digits(c->q) * full() + 2 * n() * full());
        std::vector<double> v(x.v.size());
        const long s = static_cast<long>(v.size());
        for (long i = 0; i < s; ++i) v[i] = x.v[((i + step) % s + s) % s];
        x.v = std::move(v); x.gpu = std::move(out);
    }
};
}  // namespace heongpu
