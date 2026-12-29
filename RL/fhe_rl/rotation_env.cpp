// The layers an agent of rotation_agent.py rewrites, many at a time: a fast copy of share(b) (rotation_plan.step)
// and of the fold (rotation_plan.split) on the distances only. tests/test_rotation_agent.py compares the two.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>
using namespace std;

static const int OFFSET = 1 << 18, SHARES = 80, FOLDS = 16, ACTIONS = SHARES + FOLDS + 1, FEATURES = 16;

struct Layer {
  vector<int> small, big;  // sorted; small may hold 0, big always does
  int used, n, may_fold, block, folds, low;
  double plain;            // rotations of the plain form
  vector<int> shares, blocks;
};
static vector<Layer> layers;
static thread_local vector<char> present(2 * OFFSET, 0);

static void mark(const vector<int> &v, char value) { for (int x : v) present[OFFSET + x] = value; present[OFFSET] = value; }
static bool has(long d) { return labs(d) < OFFSET && present[OFFSET + d]; }
static int rotations(const vector<int> &v) { int c = 0; for (int x : v) c += x != 0; return c; }
static int total(const Layer &l) { return rotations(l.small) + rotations(l.big) + l.folds; }

// The small rotations after share(b); `present` marks l.small and 0.
static vector<int> small_after(const vector<int> &small, int b, bool &changed)
{
  vector<int> moved, left, back, out;
  for (int d : small)
    if (d && has(long(d) - b)) { moved.push_back(d); present[OFFSET + d] = 0; }
  for (int d : moved) { present[OFFSET + d] = 1; back.push_back(d - b); }
  set_difference(small.begin(), small.end(), moved.begin(), moved.end(), back_inserter(left));
  set_union(left.begin(), left.end(), back.begin(), back.end(), back_inserter(out));
  changed = !moved.empty();
  return out;
}

static vector<int> big_after(const vector<int> &big, int b)
{
  vector<int> shifted(big), out;
  for (int &g : shifted) g += b;
  set_union(big.begin(), big.end(), shifted.begin(), shifted.end(), back_inserter(out));
  return out;
}

static int folds_of(const Layer &l, int block)  // 0: this block cannot be used
{
  const long span = long(l.small.back()) - l.small.front() + 1;
  if (block < l.used || block >= span) return 0;
  int k = 1;
  while ((long(block) << k) < span) k++;
  return (long(block) << k) <= l.n ? k : 0;
}

static vector<int> small_folded(const Layer &l, int block)
{
  vector<int> out;
  const int low = l.small.front();
  for (int d : l.small) out.push_back((d - low) % block + low);
  sort(out.begin(), out.end());
  out.erase(unique(out.begin(), out.end()), out.end());
  return out;
}

// How many pairs of distances are b apart, 64 distances at a time.
struct PairCounter {
  vector<uint64_t> bits;
  explicit PairCounter(const vector<int> &v) : bits((v.back() - v.front()) / 64 + 2, 0)
  {
    for (int x : v) bits[(x - v.front()) / 64] |= uint64_t(1) << ((x - v.front()) % 64);
  }
  int operator()(int b) const
  {
    int c = 0;
    const size_t words = b / 64, rest = b % 64;
    for (size_t i = 0; i + words + 1 < bits.size(); i++) {
      const uint64_t shifted = rest ? bits[i + words] >> rest | bits[i + words + 1] << (64 - rest) : bits[i + words];
      c += __builtin_popcountll(bits[i] & shifted);
    }
    return c;
  }
};

static void observe(Layer &l, float *f, float *mask)
{
  memset(f, 0, sizeof(float) * ACTIONS * FEATURES);
  memset(mask, 0, sizeof(float) * ACTIONS);
  const double s = rotations(l.small), g = rotations(l.big), now = total(l);
  const float common[5] = {float(log2(s + 1) / 10), float(log2(g + 1) / 10), float(log2(max(1.0, now) / l.plain) / 5),
                           float(l.folds / 15.0), float(log2(double(l.used) / l.n) / 15)};
  for (int a = 0; a < ACTIONS; a++) copy(common, common + 5, f + a * FEATURES);

  vector<pair<int, int>> pairs;
  mark(l.small, 1);
  const PairCounter count(l.small);
  for (int b : l.small) if (b) pairs.push_back({-count(abs(b)), b});
  sort(pairs.begin(), pairs.end());
  if (pairs.size() > size_t(SHARES)) pairs.resize(SHARES);
  l.shares.clear();
  for (size_t i = 0; i < pairs.size(); i++) {
    const int b = pairs[i].second;
    float *x = f + i * FEATURES;
    bool changed;
    const double s2 = rotations(small_after(l.small, b, changed)), g2 = rotations(big_after(l.big, b));
    int twice = 0, four = 0, half = 0;
    for (int a : l.small) { twice += has(a + 2L * b); four += has(a + 4L * b); if (b % 2 == 0) half += has(a + long(b / 2)); }
    x[5] = (s - s2) / s; x[6] = log2((g2 + 1) / (g + 1)); x[7] = log2(max(1.0, s2 + g2 + l.folds) / max(1.0, now));
    x[8] = log2(abs(b) + 1.0) / 15; x[9] = b < 0; x[10] = -pairs[i].first / s; x[11] = twice / s; x[12] = four / s; x[13] = half / s;
    mask[i] = changed && s2 + g2 + l.folds <= l.plain;  // never more rotations than the plain form
    l.shares.push_back(b);
  }
  mark(l.small, 0);

  l.blocks.clear();
  if (l.may_fold && !l.folds && l.big.size() == 1) {  // the smallest block, and every power of two
    vector<int> blocks{l.used};
    for (int b = 1; b < l.n; b *= 2) if (b > l.used) blocks.push_back(b);
    for (int b : blocks) {
      const int k = folds_of(l, b);
      if (!k || int(l.blocks.size()) == FOLDS) continue;
      const int a = SHARES + l.blocks.size();
      float *x = f + a * FEATURES;
      const double s2 = rotations(small_folded(l, b));
      x[5] = (s - s2) / s; x[7] = log2(max(1.0, s2 + k) / max(1.0, now)); x[8] = log2(b + 1.0) / 15; x[10] = k / 15.0; x[14] = 1;
      mask[a] = s2 + k <= l.plain;
      l.blocks.push_back(b);
    }
  }
  f[(ACTIONS - 1) * FEATURES + 15] = 1;
  mask[ACTIONS - 1] = 1;
}

static void plain_form(Layer &l, const int *diagonals, int count, int used, int n, int may_fold)
{
  l.small.assign(diagonals, diagonals + count);
  sort(l.small.begin(), l.small.end());
  l.big = {0};
  l.used = used; l.n = n; l.may_fold = may_fold; l.block = l.folds = l.low = 0;
  l.plain = max(1, rotations(l.small));
}

// An action other than the last one, on the layer whose actions were just observed.
static void apply(Layer &l, int action)
{
  if (action >= SHARES) {
    const int block = l.blocks[action - SHARES], k = folds_of(l, block), low = l.small.front();
    l.small = small_folded(l, block);
    l.block = block; l.folds = k; l.low = low;
  } else {
    const int b = l.shares[action];
    bool changed;
    mark(l.small, 1);
    vector<int> next = small_after(l.small, b, changed);
    mark(l.small, 0);
    l.small = next;
    l.big = big_after(l.big, b);
  }
}

extern "C" {
void sizes(int *out) { out[0] = SHARES; out[1] = ACTIONS; out[2] = FEATURES; }
void create(int count) { layers.assign(count, Layer()); }

void reset(int i, const int *diagonals, int count, int used, int n, int may_fold)
{
  plain_form(layers[i], diagonals, count, used, n, may_fold);
}

void observe_all(int count, float *f, float *mask)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) observe(layers[i], f + size_t(i) * ACTIONS * FEATURES, mask + size_t(i) * ACTIONS);
}

// reward: log2(rotations before / after), so that an episode's sum is the whole reduction. The last action stops.
void step_all(int count, const int *actions, float *reward)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) {
    Layer &l = layers[i];
    reward[i] = 0;
    if (actions[i] == ACTIONS - 1) continue;
    const double before = max(1, total(l));
    apply(l, actions[i]);
    reward[i] = log2(before / max(1, total(l)));
  }
}

int chosen(int i, int action) { return action >= SHARES ? layers[i].blocks[action - SHARES] : layers[i].shares[action]; }
void fold_of(int i, int *out) { out[0] = layers[i].block; out[1] = layers[i].folds; out[2] = layers[i].low; }
int distances(int i, int big, int *out)
{
  const vector<int> &v = big ? layers[i].big : layers[i].small;
  if (out) copy(v.begin(), v.end(), out);
  return v.size();
}
}
