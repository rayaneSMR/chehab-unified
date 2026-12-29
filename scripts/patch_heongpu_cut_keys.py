"""Adds to HEonGPU v1.1.4 what a memory plan needs (Claude outputs/Planner_coding_plan.md, step 6).

    git clone -b v1.1.4 https://github.com/Alisah-Ozcan/HEonGPU.git && python patch_heongpu_cut_keys.py HEonGPU

- Rotation and relinearization with a key cut to a level ("option B"). A key cut to level l keeps the digits
  used at l and, in each, the primes 0..l then P. The GPU kernels do not change: they use one index for the
  prime and for its place in the key, so they are given the list of primes cut in the same way.
  How much a key is cut is read from its size, so a full key works as before.
- Galoiskey, Relinkey: cut_on_host(level), load(level), evict(). The copy on the CPU always stays, so evicting
  transfers nothing.
- Ciphertext, Plaintext: copy_at(where, level), a copy on the GPU or the CPU, cut to a level.

Levels count from 0, the last prime. ``copies`` is the stream of the transfer: memory is always allocated and
freed on the default stream; with another stream, the caller orders the two with events.
The script changes nothing if a text it expects is missing."""
import re
import sys
from pathlib import Path

HOST = "src/include/heongpu/host/ckks/", "src/lib/host/ckks/"

DECLARE_GALOIS = '''
        // The key of a rotation, cut to a level: on the CPU for good; on the GPU, then freed there.
        void cut_on_host(int shift, int level);
        void load(int shift, int level, cudaStream_t copies = cudaStreamDefault);
        void evict(int shift);
'''
DECLARE_RELIN = DECLARE_GALOIS.replace("int shift, ", "").replace("int shift", "").replace("key of a rotation", "key")

DEFINE = '''
    // A switching key cut to a level: for each digit still used and each of its 2 polynomials, the primes
    // still in use, then those of P. digits: digits in use at that level.
    static void copy_cut_key(Data64* to, const Data64* from, int from_q, int to_q, int p, int digits,
                             size_t n, cudaMemcpyKind kind, cudaStream_t stream)
    {
        const size_t from_rows = from_q + p, to_rows = to_q + p;
        for (int i = 0; i < 2 * digits; i++)
        {
            HEONGPU_CUDA_CHECK(cudaMemcpyAsync(to + i * to_rows * n, from + i * from_rows * n,
                                               to_q * n * sizeof(Data64), kind, stream));
            HEONGPU_CUDA_CHECK(cudaMemcpyAsync(to + (i * to_rows + to_q) * n,
                                               from + (i * from_rows + from_q) * n,
                                               p * n * sizeof(Data64), kind, stream));
        }
    }

    // The primes of Q in a key of this size. digits(q): digits in use with q primes.
    template <typename Digits>
    static int cut_key_primes(size_t size, int q, int p, size_t n, Digits digits)
    {
        for (; q > 0; q--)
            if (size == 2 * size_t(digits(q)) * (q + p) * n)
                return q;
        throw std::invalid_argument("This is not the size of a switching key!");
    }

    void Galoiskey<Scheme::CKKS>::cut_on_host(int shift, int level)
    {
        if (storage_type_ != storage_type::HOST)
            throw std::logic_error("Store the keys on the CPU first!");
        HEONGPU_CUDA_CHECK(cudaDeviceSynchronize());
        HostVector<Data64>& key = host_location_.at(galois_elt.at(shift));
        auto digits = [&](int q) { return static_cast<int>(key_type) == 1   // method I: one prime per digit
                                              ? q : context_->d_leveled->operator[](Q_size_ - q); };
        const int p = Q_prime_size_ - Q_size_, to_q = level + 1;
        const int from_q = cut_key_primes(key.size(), Q_size_, p, ring_size, digits);
        if (to_q >= from_q)
            return;
        HostVector<Data64> cut(2 * size_t(digits(to_q)) * (to_q + p) * ring_size);
        copy_cut_key(cut.data(), key.data(), from_q, to_q, p, digits(to_q), ring_size, cudaMemcpyHostToHost,
                     cudaStreamDefault);
        HEONGPU_CUDA_CHECK(cudaDeviceSynchronize());
        key = std::move(cut);
    }

    void Galoiskey<Scheme::CKKS>::load(int shift, int level, cudaStream_t copies)
    {
        if (storage_type_ != storage_type::HOST)
            throw std::logic_error("Store the keys on the CPU first!");
        const int elt = galois_elt.at(shift);
        auto digits = [&](int q) { return static_cast<int>(key_type) == 1   // method I: one prime per digit
                                              ? q : context_->d_leveled->operator[](Q_size_ - q); };
        const int p = Q_prime_size_ - Q_size_, to_q = level + 1;
        auto resident = device_location_.find(elt);
        const bool here = resident != device_location_.end();     // then it is cut, on the GPU
        const HostVector<Data64>& host = host_location_.at(elt);
        const Data64* from = here ? resident->second.data() : host.data();
        const int from_q = cut_key_primes(here ? resident->second.size() : host.size(), Q_size_, p, ring_size, digits);
        if (to_q > from_q)
            throw std::invalid_argument("This key was cut below this level!");
        if (here && to_q == from_q)
            return;
        DeviceVector<Data64> key(2 * size_t(digits(to_q)) * (to_q + p) * ring_size, cudaStreamDefault);
        copy_cut_key(key.data(), from, from_q, to_q, p, digits(to_q), ring_size,
                     here ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, copies);
        device_location_[elt] = std::move(key);
    }

    void Galoiskey<Scheme::CKKS>::evict(int shift)
    {
        if (storage_type_ != storage_type::HOST)
            throw std::logic_error("Store the keys on the CPU first!");
        device_location_.erase(galois_elt.at(shift));
    }

    void Relinkey<Scheme::CKKS>::cut_on_host(int level)
    {
        if (storage_type_ != storage_type::HOST || relinkey_size_leveled_.size() != 0)
            throw std::logic_error("Store the key on the CPU first!");
        HEONGPU_CUDA_CHECK(cudaDeviceSynchronize());
        auto digits = [&](int q) { return static_cast<int>(key_type) == 1   // method I: one prime per digit
                                              ? q : context_->d_leveled->operator[](Q_size_ - q); };
        const int p = Q_prime_size_ - Q_size_, to_q = level + 1;
        const int from_q = cut_key_primes(host_location_.size(), Q_size_, p, ring_size, digits);
        if (to_q >= from_q)
            return;
        HostVector<Data64> cut(2 * size_t(digits(to_q)) * (to_q + p) * ring_size);
        copy_cut_key(cut.data(), host_location_.data(), from_q, to_q, p, digits(to_q), ring_size,
                     cudaMemcpyHostToHost, cudaStreamDefault);
        HEONGPU_CUDA_CHECK(cudaDeviceSynchronize());
        host_location_ = std::move(cut);
    }

    void Relinkey<Scheme::CKKS>::load(int level, cudaStream_t copies)
    {
        if (host_location_.size() == 0 || relinkey_size_leveled_.size() != 0)
            throw std::logic_error("Store the key on the CPU first!");
        auto digits = [&](int q) { return static_cast<int>(key_type) == 1   // method I: one prime per digit
                                              ? q : context_->d_leveled->operator[](Q_size_ - q); };
        const int p = Q_prime_size_ - Q_size_, to_q = level + 1;
        const bool here = device_location_.size() != 0;
        const Data64* from = here ? device_location_.data() : host_location_.data();
        const int from_q = cut_key_primes(here ? device_location_.size() : host_location_.size(), Q_size_, p,
                                          ring_size, digits);
        if (to_q > from_q)
            throw std::invalid_argument("This key was cut below this level!");
        if (!here || to_q != from_q)
        {
            DeviceVector<Data64> key(2 * size_t(digits(to_q)) * (to_q + p) * ring_size, cudaStreamDefault);
            copy_cut_key(key.data(), from, from_q, to_q, p, digits(to_q), ring_size,
                         here ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, copies);
            device_location_ = std::move(key);
        }
        storage_type_ = storage_type::DEVICE;
    }

    void Relinkey<Scheme::CKKS>::evict()
    {
        if (host_location_.size() == 0)
            throw std::logic_error("This key has no copy on the CPU!");
        device_location_ = DeviceVector<Data64>();
        storage_type_ = storage_type::HOST;   // remove_from_device does not set it
    }

'''

# Before the kernel that uses a key: %(size)s its number of words, %(digits)s the digits in use with %(k)s primes less.
CUT = '''        // A key cut to a level (scripts/patch_heongpu_cut_keys.py): cut_primes fewer primes and the digits they
        // leave. The kernels then read the primes from the same list without them.
        const size_t switching_key_size = %(size)s;
        int cut_primes = 0;
        while (cut_primes < input1.depth_ &&
               switching_key_size < 2 * size_t(%(digits)s) * (first_rns_mod_count - cut_primes) * context_->n)
            cut_primes++;
        if (switching_key_size != 2 * size_t(%(digits)s) * (first_rns_mod_count - cut_primes) * context_->n)
            throw std::invalid_argument("This key does not reach the level of the ciphertext!");
        DeviceVector<Modulus64> cut_modulus;
        Modulus64* key_modulus = context_->modulus_->data();
        if (cut_primes > 0)
        {
            const int kept = first_decomp_count - cut_primes;
            cut_modulus = DeviceVector<Modulus64>(first_rns_mod_count - cut_primes, stream);
            HEONGPU_CUDA_CHECK(cudaMemcpyAsync(cut_modulus.data(), key_modulus, kept * sizeof(Modulus64),
                                               cudaMemcpyDeviceToDevice, stream));
            HEONGPU_CUDA_CHECK(cudaMemcpyAsync(cut_modulus.data() + kept, key_modulus + first_decomp_count,
                                               context_->P_size * sizeof(Modulus64), cudaMemcpyDeviceToDevice, stream));
            key_modulus = cut_modulus.data();
        }
'''

COPY_AT = '''
        /**
         * @brief A copy on the CPU or the GPU, cut to a level (scripts/patch_heongpu_cut_keys.py). A copy
         * made on the CPU is complete when the function returns.
         */
        %(cls)s copy_at(storage_type where, int level, %(args)scudaStream_t copies = cudaStreamDefault) const
        {
            const bool here = storage_type_ == storage_type::DEVICE, there = where == storage_type::DEVICE;
            const size_t polys = %(polys)s, n = %(n)s, rows = %(rows)s;
            const size_t kept = std::min<size_t>(level + 1, rows);
            %(cls)s out;
%(fields)s
            out.storage_type_ = where;
            out.depth_ = depth_ + static_cast<int>(rows - kept);
            if (there)
                out.device_locations_ = DeviceVector<Data64>(polys * kept * n, cudaStreamDefault);
            else
                out.host_locations_ = HostVector<Data64>(polys * kept * n);
            Data64* to = there ? out.device_locations_.data() : out.host_locations_.data();
            const Data64* from = here ? device_locations_.data() : host_locations_.data();
            for (size_t i = 0; i < polys; i++)
                HEONGPU_CUDA_CHECK(cudaMemcpyAsync(
                    to + i * kept * n, from + i * rows * n, kept * n * sizeof(Data64),
                    here ? (there ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)
                         : (there ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost), copies));
            if (!there)
                HEONGPU_CUDA_CHECK(cudaStreamSynchronize(copies));
            return out;
        }
'''


def once(text, old, new, start=0, end=None):
    end = len(text) if end is None else end
    if text.count(old, start, end) != 1:
        sys.exit(f"found {text.count(old, start, end)} times, expected once; nothing was changed:\n{old}")
    i = text.index(old, start, end)
    return text[:i] + new + text[i + len(old):]


def operator(t):
    """The 4 functions that use a relinearization or a rotation key."""
    for name, key, size, digits in (
            ("relinearize_seal_method_inplace_ckks", "relin_key", "relin_key.memory_size()", "first_decomp_count - cut_primes"),
            ("relinearize_external_product_method2_inplace_ckks", "relin_key", "relin_key.memory_size()", "context_->d_leveled->operator[](cut_primes)"),
            ("apply_galois_ckks_method_I", "galois_key", None, "first_decomp_count - cut_primes"),
            ("apply_galois_ckks_method_II", "galois_key", None, "context_->d_leveled->operator[](cut_primes)")):
        heads = [m.start() for m in re.finditer(r"HEOperator<Scheme::CKKS>::" + name + r"\(", t)]
        if len(heads) != 1:
            sys.exit(f"{name}: found {len(heads)} times; nothing was changed")
        start = heads[0]
        end = t.index("\n    }\n", start)
        body = t[start:end]
        test = f"        if ({key}.storage_type_ == storage_type::DEVICE)\n"
        if size is None:                     # on the CPU, a key may also have been loaded
            size = "key_on_device ? galois_key.device_location_[galois_elt].size() : galois_key.host_location_[galois_elt].size()"
            new = "        const bool key_on_device = galois_key.device_location_.count(galois_elt) != 0;\n"
            body = once(body, test, new + CUT % dict(size=size, digits=digits) + "        if (key_on_device)\n")
        else:
            body = once(body, test, CUT % dict(size=size, digits=digits) + test)
        i = body.index("cut_modulus.data();")
        head, calls = body[:i], body[i:]
        calls, n = re.subn(r"context_->modulus_->data\(\),(\s+)first_rns_mod_count,(\s+)current_decomp_count,",
                           r"key_modulus,\1first_rns_mod_count - cut_primes,\2current_decomp_count,", calls)
        if n != 2:
            sys.exit(f"{name}: {n} uses of the key, expected 2; nothing was changed")
        if "method2" in name or name.endswith("_II"):
            calls, n = re.subn(r"iteration_count_2,(\s+)input1\.depth_,", r"iteration_count_2,\1input1.depth_ - cut_primes,", calls)
            if n != 2:
                sys.exit(f"{name}: {n} uses of the level, expected 2; nothing was changed")
        t = t[:start] + head + calls + t[end:]
    return t


def key_header(t):
    for cls, new in (("Relinkey", DECLARE_RELIN), ("Galoiskey", DECLARE_GALOIS)):
        start = t.index(f"template <> class {cls}<Scheme::CKKS>")
        t = once(t, "        void store_in_host(cudaStream_t stream = cudaStreamDefault);\n",
                 "        void store_in_host(cudaStream_t stream = cudaStreamDefault);\n" + new, start, t.index("\n    };\n", start))
    return t


def key_source(t):
    return once(t, "    void Galoiskey<Scheme::CKKS>::store_in_device(cudaStream_t stream)\n",
                DEFINE.lstrip("\n") + "    void Galoiskey<Scheme::CKKS>::store_in_device(cudaStream_t stream)\n")


def data_header(cls, fields, polys, n, rows, args=""):
    lines = "\n".join(f"            out.{f} = {f};" for f in fields)
    new = COPY_AT % dict(cls=cls, polys=polys, n=n, rows=rows, fields=lines, args=args)
    if args:                                 # a plaintext: its size is the words of all its primes
        new = new.replace("            out.storage_type_ = where;\n", "            out.plain_size_ = static_cast<int>(kept * n);\n            out.storage_type_ = where;\n")
    def edit(t):
        t = once(t, "        void store_in_host(cudaStream_t stream = cudaStreamDefault);\n",
                 "        void store_in_host(cudaStream_t stream = cudaStreamDefault);\n" + new)
        return once(t, "#include <heongpu/host/ckks/context.cuh>\n", "#include <heongpu/host/ckks/context.cuh>\n#include <algorithm>\n")
    return edit


EDITS = {
    HOST[1] + "operator.cu": operator,
    HOST[0] + "evaluationkey.cuh": key_header,
    HOST[1] + "evaluationkey.cu": key_source,
    HOST[0] + "ciphertext.cuh": data_header(
        "Ciphertext", ("scheme_", "ring_size_", "coeff_modulus_count_", "cipher_size_", "in_ntt_domain_", "scale_", "encoding_",
                       "rescale_required_", "relinearization_required_", "ciphertext_generated_"),
        "cipher_size_", "ring_size_", "coeff_modulus_count_ - depth_"),
    HOST[0] + "plaintext.cuh": data_header(
        "Plaintext", ("scheme_", "scale_", "in_ntt_domain_", "encoding_", "plaintext_generated_"),
        "1", "ring_size", "q_size - depth_", "int ring_size, int q_size, "),
}


def main(root):
    root = Path(root)
    new = {}
    for name, edit in EDITS.items():
        text = (root / name).read_text(encoding="utf-8")
        if "patch_heongpu_cut_keys" in text or "cut_on_host" in text:
            sys.exit(f"{name} is already patched; nothing was changed")
        new[name] = edit(text)
    for name, text in new.items():
        (root / name).write_bytes(text.encode("utf-8"))      # write_text(newline=) needs Python 3.10
        print("patched", name)


if __name__ == "__main__":
    main(sys.argv[1])
