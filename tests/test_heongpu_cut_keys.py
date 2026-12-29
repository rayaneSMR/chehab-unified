"""The key words read by HEonGPU v1.1.4's kernels with a key cut to a level, against those read with the full key.

The two functions below are the index formulas of keyswitch_multiply_accumulate_leveled(_method_II)_kernel
(src/lib/kernel/switchkey.cu), unchanged by scripts/patch_heongpu_cut_keys.py. This checks the addresses, not the
library: the patched library still has to be run on a GPU."""
import pytest


def kernel_1(key, primes, rows, q_now, digits, block):
    index = rows - 1 if block == q_now else block
    return primes[index], [(key[index + 2 * rows * i], key[index + 2 * rows * i + rows]) for i in range(digits)]


def kernel_2(key, primes, rows, q_now, digits, block, level):
    index = block if block < q_now else block + level
    return primes[index], [(key[index + 2 * rows * i], key[index + 2 * rows * i + rows]) for i in range(digits)]


def cut(key, from_q, to_q, p, digits):      # copy_cut_key
    out = []
    for i in range(2 * digits):
        row = i * (from_q + p)
        out += key[row:row + to_q] + key[row + from_q:row + from_q + p]
    return out


@pytest.mark.parametrize("q, p", [(2, 1), (6, 1), (2, 2), (6, 2), (11, 3), (26, 8)])
def test_same_words(q, p):
    digits = (lambda n: n) if p == 1 else (lambda n: -(-n // p))
    primes = [f"q{i}" for i in range(q)] + [f"p{i}" for i in range(p)]
    full = [(d, c, prime) for d in range(digits(q)) for c in range(2) for prime in primes]
    sizes = [2 * digits(n) * (n + p) for n in range(1, q + 1)]
    assert sorted(set(sizes)) == sizes      # so the size tells the cut
    for key_q in range(1, q + 1):
        key = cut(full, q, key_q, p, digits(key_q))
        assert len(key) == sizes[key_q - 1]
        lost = q - key_q                    # cut_primes
        key_primes = primes[:key_q] + primes[q:]
        for now in range(1, key_q + 1):     # primes of the ciphertext
            assert cut(key, key_q, now, p, digits(now)) == cut(full, q, now, p, digits(now))
            for block in range(now + p):
                d, depth = digits(now), q - now
                if p == 1:
                    a = kernel_1(full, primes, q + p, now, d, block)
                    b = kernel_1(key, key_primes, q + p - lost, now, d, block)
                else:
                    a = kernel_2(full, primes, q + p, now, d, block, depth)
                    b = kernel_2(key, key_primes, q + p - lost, now, d, block, depth - lost)
                assert a == b
                assert all(x == (i, 0, a[0]) and y == (i, 1, a[0]) for i, (x, y) in enumerate(a[1]))
