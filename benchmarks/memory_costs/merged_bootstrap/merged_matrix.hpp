// Matrices of the bootstrap's last step (SlotsToCoeffs) and of a linear layer, stored by diagonals, in plain C++:
// (M x)[i] = sum over d of M[d][i] * x[(i + d) mod n].
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace merged {
using C = std::complex<double>;
using Matrix = std::map<int, std::vector<C>>;

// Diagonals of A * B (B is applied first).
inline Matrix product(const Matrix& A, const Matrix& B, int n) {
    Matrix R;
    for (const auto& [a, u] : A)
        for (const auto& [b, v] : B) {
            auto& r = R[(a + b) % n];
            if (r.empty()) r.assign(n, C(0));
            for (int i = 0; i < n; ++i) r[i] += u[i] * v[(i + a) % n];
        }
    return R;
}

inline std::vector<C> times(const Matrix& M, const std::vector<C>& x) {
    const int n = static_cast<int>(x.size());
    std::vector<C> y(n);
    for (const auto& [d, v] : M)
        for (int i = 0; i < n; ++i) y[i] += v[i] * x[(i + d) % n];
    return y;
}

// Stage b of HEonGPU's SlotsToCoeffs DFT (E_diagonal_generate_kernel); stage 0 is applied last.
inline Matrix dft_stage(int n, int b) {
    const int v = n >> (b + 1);
    const double pi = std::acos(-1.0);
    std::vector<uint64_t> five(2 * v);
    five[0] = 1;
    for (int j = 1; j < 2 * v; ++j) five[j] = five[j - 1] * 5 % (4ull * n);
    std::vector<C> d0(n), d1(n), d2(n);
    for (int i = 0; i < n; ++i) {
        const int j = i & (2 * v - 1);
        const C w = std::polar(1.0, pi / (4.0 * v) * static_cast<double>(five[j] % (8ull * v)));
        if (j >= v) { d0[i] = w; d2[i] = 1; }
        else        { d0[i] = 1; d1[i] = w; }
    }
    Matrix M;
    M[0] = d0;
    if (b == 0) { for (int i = 0; i < n; ++i) d1[i] += d2[i]; M[v] = d1; }
    else        { M[v] = d1; M[n - v] = d2; }
    return M;
}

// A layer with the given rotation offsets and random weights; its outputs stay around 1.
inline Matrix random_layer(const std::vector<int>& offsets, int n, unsigned seed = 1) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> w(-1.0, 1.0);
    Matrix M;
    for (int d : offsets) {
        auto& v = M[d];
        v.resize(n);
        for (auto& c : v) c = w(gen) / std::sqrt(static_cast<double>(offsets.size()));
    }
    return M;
}

// Baby-step giant-step split: groups[g] holds the diagonals giants[g] + (one of babies).
struct Split { std::vector<std::vector<int>> groups; std::vector<int> giants, babies; };

// Tries both orientations of every power of two. A giant step costs about 2.5 baby steps in HEonGPU
// (it has its own decomposition); the same rule is used for every variant.
inline Split split(const Matrix& M) {
    Split best;
    double best_cost = 1e300;
    for (int N = 1; N <= 1 << 15; N <<= 1)
        for (bool small_giants : {false, true}) {
            std::map<int, std::vector<int>> groups;
            std::set<int> babies;
            for (const auto& [d, v] : M) {
                const int low = d % N, high = d - low;
                groups[small_giants ? low : high].push_back(d);
                babies.insert(small_giants ? high : low);
            }
            const double cost = babies.size() + 2.5 * groups.size();
            if (cost >= best_cost) continue;
            best_cost = cost;
            best = Split{};
            best.babies.assign(babies.begin(), babies.end());
            for (auto& [g, ds] : groups) { best.giants.push_back(g); best.groups.push_back(ds); }
        }
    return best;
}

// matrices[0] is applied last. stages[i] is the number of DFT stages in matrix i; the layer is merged into
// matrix 0, so stages[0] = 0 leaves it alone (not merged). An empty layer gives a plain bootstrap.
inline std::vector<Matrix> build(const Matrix& layer, const std::vector<int>& stages, int n, double scaling) {
    std::vector<Matrix> out;
    int b = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        Matrix M;
        if (i == 0 && !layer.empty()) M = layer;
        for (int k = 0; k < stages[i]; ++k, ++b) M = M.empty() ? dft_stage(n, b) : product(M, dft_stage(n, b), n);
        const double s = std::pow(scaling, 1.0 / stages.size());
        for (auto& [d, v] : M) for (auto& c : v) c *= s;
        out.push_back(std::move(M));
    }
    return out;
}
}  // namespace merged
