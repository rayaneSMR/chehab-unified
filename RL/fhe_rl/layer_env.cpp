// The linear layers of the merged agent (merged_agent.py): the rewrites of rotation_env.cpp, the choice of the
// rotation keys, and the time and the peak RAM of the program a layer compiles to (matmul.cpp, planned_matmul).
// tests/test_merged_agent.py compares them with the operations and the peak of that program.
#include "rotation_env.cpp"

#include <functional>
#include <set>

static const int KEYS = 24, CHOICES = SHARES + FOLDS + KEYS, WIDTH = 20, STATE = 12;

struct Sizes {  // words of 8 bytes, and modular multiplications per coefficient (merged_agent.Context)
  double fixed, key, ciphertext, plaintext, hoisting, decompose, rotate, product, rescale;
};
struct Program {
  int keys = 0, rotations = 0, decompositions = 0, products = 0, live = 0, hoisted = 0;
  double time = 0, ram = 0;
};
struct State {
  vector<int> diagonals, steps, offered;  // steps: the keys the agent chose, offered: those it can choose now
  Sizes size;
  double budget, first_time;  // budget 0: no limit
  Program now;
};
static vector<State> states;

// What the diagonals need of a form: d = small + big on its block, the big rotation the smallest possible one.
struct Needs {
  vector<pair<int, int>> products;  // (big, small), sorted
  vector<int> sets[2];              // the distances other than 0 of the small and of the big rotations, sorted
};

static Needs needs_of(const Layer &l, const State &s)
{
  static thread_local vector<char> in_small(2 * OFFSET, 0);
  vector<int> bigs(l.big);
  sort(bigs.begin(), bigs.end(), [](int a, int b) { return make_pair(abs(a), a) < make_pair(abs(b), b); });
  for (int a : l.small) in_small[OFFSET + a] = 1;
  in_small[OFFSET] = 1;
  Needs out;
  for (int d : s.diagonals) {
    const int r = l.folds ? (d - l.low) % l.block + l.low : d;
    for (int g : bigs)
      if (labs(long(r) - g) < OFFSET && in_small[OFFSET + r - g]) {
        out.products.push_back({g, r - g});
        if (r - g) out.sets[0].push_back(r - g);
        if (g) out.sets[1].push_back(g);
        break;
      }
  }
  for (int a : l.small) in_small[OFFSET + a] = 0;
  in_small[OFFSET] = 0;
  const auto unique_sorted = [](auto &v) { sort(v.begin(), v.end()); v.erase(unique(v.begin(), v.end()), v.end()); };
  unique_sorted(out.products); unique_sorted(out.sets[0]); unique_sorted(out.sets[1]);
  return out;
}

// The rotations of a set, breadth first from 0 (rotation_sharing.chain): from 0 by any key, from another distance by
// a step the agent chose. Positions in the set; -1: from 0, -2: not reached.
struct Chain {
  vector<int> from, order;
};
static Chain chain(const vector<int> &set, const vector<int> &keys, const vector<int> &steps, vector<int> &at)
{
  Chain c;
  c.from.assign(set.size(), -2);
  const auto reach = [&](long d, int from) {
    if (labs(d) >= OFFSET || !at[OFFSET + d]) return;
    const int i = at[OFFSET + d] - 1;
    if (c.from[i] != -2) return;
    c.from[i] = from;
    c.order.push_back(i);
  };
  for (int k : keys) reach(k, -1);
  for (size_t next = 0; next < c.order.size() && c.order.size() < set.size(); next++)
    for (int s : steps) reach(long(set[c.order[next]]) + s, c.order[next]);
  return c;
}

// The program of a form: the operations in the order of the generated code (depth first from the output); a result
// takes the buffer of an operand read for the last time. The keys are the chosen steps, those of the fold, and an own
// key for each distance no chosen step reaches from its set (or, when only cycles are left, for the smallest one).
static Program program_of(const Layer &l, const State &s, const Needs &needs, vector<int> steps, vector<int> *own = nullptr)
{
  static thread_local vector<int> at[2] = {vector<int>(2 * OFFSET, 0), vector<int>(2 * OFFSET, 0)};
  const auto unique_sorted = [](vector<int> &v) { sort(v.begin(), v.end()); v.erase(unique(v.begin(), v.end()), v.end()); };
  for (int i = 0; i < l.folds; i++) steps.push_back(l.block << i);
  unique_sorted(steps);
  vector<int> keys(steps);
  for (int i = 0; i < 2; i++) {
    for (size_t j = 0; j < needs.sets[i].size(); j++) at[i][OFFSET + needs.sets[i][j]] = j + 1;
    for (int v : needs.sets[i]) {
      bool reached = false;
      for (int k : steps) reached |= v == k || (labs(long(v) - k) < OFFSET && at[i][OFFSET + v - k]);
      if (!reached) keys.push_back(v);
    }
  }
  unique_sorted(keys);
  Chain chains[2];
  for (int i = 0; i < 2; i++)
    while (true) {
      chains[i] = chain(needs.sets[i], keys, steps, at[i]);
      if (chains[i].order.size() == needs.sets[i].size()) break;
      int missing = 0;
      for (size_t j = 0; j < needs.sets[i].size(); j++)
        if (const int v = needs.sets[i][j]; chains[i].from[j] == -2 && (!missing || make_pair(abs(v), v) < make_pair(abs(missing), missing)))
          missing = v;
      keys.insert(lower_bound(keys.begin(), keys.end(), missing), missing);
    }
  if (chains[0].order.size()) chains[0] = chain(needs.sets[0], keys, steps, at[0]);  // with the keys the big ones added
  const vector<int> &small = needs.sets[0], &big = needs.sets[1];
  const int input = small.size();  // the position of the input among the small rotations
  vector<int> uses(input + 1, 0), rotated(input + 1, 0);
  const auto position = [&](int a) { return a ? at[0][OFFSET + a] - 1 : input; };
  for (const auto &[g, a] : needs.products) uses[position(a)]++;
  for (int i : chains[0].order) { const int u = chains[0].from[i] < 0 ? input : chains[0].from[i]; uses[u]++; rotated[u]++; }
  vector<vector<int>> children(big.size() + 1);  // the last one: added to the output
  for (auto it = chains[1].order.rbegin(); it != chains[1].order.rend(); ++it)
    children[chains[1].from[*it] < 0 ? big.size() : chains[1].from[*it]].push_back(*it);

  Program p;
  int live = 0, decomposed = -1;
  vector<char> done(input + 1, 0);
  done[input] = 1;
  const auto grow = [&]() { p.live = max(p.live, ++live); };
  const auto read = [&](int i) { return --uses[i] == 0 && i != input; };  // the input keeps its buffer
  const function<void(int)> rotation = [&](int i) {
    if (done[i]) return;
    done[i] = 1;
    const int u = chains[0].from[i] < 0 ? input : chains[0].from[i];
    rotation(u);
    p.rotations++;
    if (rotated[u] < 2) p.decompositions++;
    else if (decomposed != u) { p.decompositions++; decomposed = u; }
    if (!read(u)) grow();
  };
  const function<void(int)> sum = [&](int i) {
    const int g = i < int(big.size()) ? big[i] : 0;
    bool first = true;
    for (auto it = lower_bound(needs.products.begin(), needs.products.end(), make_pair(g, -OFFSET));
         it != needs.products.end() && it->first == g; ++it) {
      const int a = position(it->second);
      rotation(a);
      p.products++;
      if (!read(a)) grow();
      if (!first) live--;
      first = false;
    }
    for (int c : children[i]) {
      sum(c);
      p.rotations++; p.decompositions++;
      if (!first) live--;
      first = false;
    }
  };
  sum(big.size());
  for (int i = 0; i < l.folds; i++) { grow(); live--; p.rotations++; p.decompositions++; }
  for (int i = 0; i < 2; i++) for (int v : needs.sets[i]) at[i][OFFSET + v] = 0;
  p.keys = keys.size();
  p.hoisted = decomposed >= 0;
  p.time = p.decompositions * s.size.decompose + p.rotations * s.size.rotate + p.products * s.size.product + s.size.rescale;
  p.ram = s.size.fixed + p.keys * s.size.key + p.products * s.size.plaintext + p.live * s.size.ciphertext + p.hoisted * s.size.hoisting;
  if (own) set_difference(keys.begin(), keys.end(), steps.begin(), steps.end(), back_inserter(*own));
  return p;
}

// Feasible states rank by speed, above the others, which rank by how far they are over the budget (Deb 2000).
static double score(const State &s)
{
  if (s.budget > 0 && s.now.ram > s.budget) return -log(s.now.ram / s.budget);
  return log(1 + s.first_time / s.now.time);
}

static void observe_layer(Layer &l, State &s, float *f, float *mask, float *state)
{
  float old[ACTIONS * FEATURES], old_mask[ACTIONS];
  observe(l, old, old_mask);
  memset(f, 0, sizeof(float) * CHOICES * WIDTH);
  memset(mask, 0, sizeof(float) * CHOICES);
  for (int a = 0; a < SHARES + FOLDS; a++) {
    copy(old + a * FEATURES, old + (a + 1) * FEATURES, f + a * WIDTH);
    mask[a] = old_mask[a];
  }

  // Keys: a step among the distances left and the gaps between neighbours, those with the most pairs first.
  set<int> found;
  vector<pair<int, int>> ranked;
  for (const vector<int> *v : {&l.small, &l.big}) {
    for (size_t i = 0; i < v->size(); i++) {
      if ((*v)[i]) found.insert((*v)[i]);
      if (i) found.insert((*v)[i] - (*v)[i - 1]);
    }
  }
  for (int k : s.steps) found.erase(k);
  const PairCounter small(l.small), big(l.big);
  for (int k : found) ranked.push_back({-small(abs(k)) - big(abs(k)), k});
  sort(ranked.begin(), ranked.end());
  if (ranked.size() > size_t(KEYS)) ranked.resize(KEYS);
  s.offered.clear();
  const double distances = l.small.size() + l.big.size();
  vector<int> steps(s.steps);
  steps.push_back(0);
  const Needs needs = needs_of(l, s);
  for (size_t i = 0; i < ranked.size(); i++) {
    const int k = steps.back() = ranked[i].second, a = SHARES + FOLDS + i;
    s.offered.push_back(k);
    const Program p = program_of(l, s, needs, steps);
    float *x = f + a * WIDTH;
    copy(old, old + 5, x);
    x[8] = log2(abs(k) + 1.0) / 15; x[9] = k < 0; x[10] = -ranked[i].first / distances;
    x[16] = 1; x[17] = log2(p.time / s.now.time); x[18] = log2(p.ram / s.now.ram); x[19] = log2(double(p.keys) / max(1, s.now.keys));
    mask[a] = p.keys < s.now.keys;  // a step that saves no key is not offered
  }

  const Program &p = s.now;
  const float now[STATE] = {
    float(s.budget > 0 ? max(-4.0, min(8.0, log2(p.ram / s.budget))) : -4.0), float(s.budget <= 0),
    float(log2(s.first_time / p.time) / 5), float(p.keys * s.size.key / p.ram), float(p.live * s.size.ciphertext / p.ram),
    float(p.products * s.size.plaintext / p.ram), float(log2(p.rotations + 1.0) / 10), float(log2(p.keys + 1.0) / 10),
    float(p.decompositions / max(1.0, double(p.rotations))), float(log2(s.size.key / s.size.ciphertext) / 5),
    float(log2(s.size.decompose / s.size.rotate)), float(log2(s.diagonals.size() + 1.0) / 10)};
  copy(now, now + STATE, state);
}

extern "C" {
void layer_sizes(int *out) { out[0] = SHARES; out[1] = FOLDS; out[2] = KEYS; out[3] = WIDTH; out[4] = STATE; }
void create_layers(int count) { create(count); states.assign(count, State()); }

void reset_layer(int i, const int *diagonals, int count, int used, int n, int may_fold, const double *size)
{
  reset(i, diagonals, count, used, n, may_fold);
  State &s = states[i];
  s.diagonals.assign(diagonals, diagonals + count);
  s.steps.clear();
  s.size = {size[0], size[1], size[2], size[3], size[4], size[5], size[6], size[7], size[8]};
  s.budget = 0;
  s.now = program_of(layers[i], s, needs_of(layers[i], s), s.steps);
  s.first_time = s.now.time;
}
void set_budget(int i, double words) { states[i].budget = words; }

void observe_layers(int count, float *f, float *mask, float *state)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++)
    observe_layer(layers[i], states[i], f + size_t(i) * CHOICES * WIDTH, mask + size_t(i) * CHOICES, state + size_t(i) * STATE);
}

// The reward of an action: the change of the score. An action below 0 changes nothing.
void step_layers(int count, const int *actions, float *reward)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) {
    const int a = actions[i];
    reward[i] = 0;
    if (a < 0) continue;
    State &s = states[i];
    const double before = score(s);
    if (a < SHARES + FOLDS) apply(layers[i], a);
    else s.steps.push_back(s.offered[a - SHARES - FOLDS]);
    s.now = program_of(layers[i], s, needs_of(layers[i], s), s.steps);
    reward[i] = score(s) - before;
  }
}

// keys, rotations, decompositions, products, ciphertexts alive, hoisted; time, RAM
void program_now(int i, int *counts, double *costs)
{
  const Program &p = states[i].now;
  const int c[6] = {p.keys, p.rotations, p.decompositions, p.products, p.live, p.hoisted};
  copy(c, c + 6, counts);
  costs[0] = p.time; costs[1] = p.ram;
}
// The keys of rotations that no chosen step reaches (own = 1), or the chosen steps and those of the fold.
int keys_now(int i, int own, int *out)
{
  const Layer &l = layers[i];
  vector<int> keys;
  if (own) program_of(l, states[i], needs_of(l, states[i]), states[i].steps, &keys);
  else {
    keys = states[i].steps;
    for (int k = 0; k < l.folds; k++) keys.push_back(l.block << k);
  }
  if (out) copy(keys.begin(), keys.end(), out);
  return keys.size();
}
}
