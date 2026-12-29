// The networks of the merged agent (merged_agent.py), as their linear layers one after another: the rewrites of
// rotation_env.cpp, the choice of the rotation keys, which all the layers share, and the time and the peak RAM of the
// program they compile to (matmul.cpp, planned_matmul).
// tests/test_merged_agent.py compares them with the operations and the peak of that program.
#include "rotation_env.cpp"

#include <functional>
#include <set>

static const int KEYS = 24, CHOICES = SHARES + FOLDS + KEYS, WIDTH = 21, STATE = 20;

struct Sizes {  // words of 8 bytes, and modular multiplications per coefficient (merged_agent.Context)
  double fixed, key, ciphertext, plaintext, hoisting, decompose, rotate, product, rescale;
};
struct Outside {  // what the network needs besides its linear layers (network_ram.py): words, and numbers of ciphertexts
  double held, ciphertext, during, setup, carried, live;
};
struct Program {
  int rotations = 0, decompositions = 0, products = 0, live = 0, hoisted = 0;
  double time = 0;
};
struct Needs {  // what the diagonals need of a form: d = small + big on its block, the big rotation the smallest one
  vector<pair<int, int>> products;  // (big, small), sorted
  vector<int> sets[2];              // the distances other than 0 of the small and of the big rotations, sorted
};
struct Part {  // one linear layer of a network
  Layer form;
  vector<int> diagonals;
  Sizes size;
  Needs needs;
  int twin;  // the layer before that reads the same ciphertext, -1 if none
  bool visited;
};
struct Total {  // the program of a network
  double time = 0, ram = 0, ciphertexts = 0;
  int keys = 0, rotations = 0, decompositions = 0, products = 0;
  vector<Program> parts;
  vector<vector<int>> own;  // of each layer, the distances that no chosen step reaches
};
struct Network {
  vector<Part> parts;
  Outside outside;
  vector<int> steps, offered;  // steps: the keys the agent chose, sorted; offered: those it can choose now
  Total now;
  int at, quiet;            // the layer being rewritten; how many layers in a row were left as they were
  bool acted;
  double budget, first_time;  // budget 0: no limit
};
static vector<Network> networks;

static void unique_sorted(vector<int> &v) { sort(v.begin(), v.end()); v.erase(unique(v.begin(), v.end()), v.end()); }

static Needs needs_of(const Layer &l, const vector<int> &diagonals)
{
  static thread_local vector<char> in_small(2 * OFFSET, 0);
  vector<int> bigs(l.big);
  sort(bigs.begin(), bigs.end(), [](int a, int b) { return make_pair(abs(a), a) < make_pair(abs(b), b); });
  for (int a : l.small) in_small[OFFSET + a] = 1;
  in_small[OFFSET] = 1;
  Needs out;
  for (int d : diagonals) {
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
  sort(out.products.begin(), out.products.end());
  out.products.erase(unique(out.products.begin(), out.products.end()), out.products.end());
  unique_sorted(out.sets[0]); unique_sorted(out.sets[1]);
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

// Positions of the distances of a set, from 1, by distance (+ OFFSET), while it is in scope.
struct Positions {
  vector<int> &at;
  const vector<int> &set;
  Positions(int i, const vector<int> &set) : at(table(i)), set(set) { for (size_t j = 0; j < set.size(); j++) at[OFFSET + set[j]] = j + 1; }
  ~Positions() { for (int v : set) at[OFFSET + v] = 0; }
  static vector<int> &table(int i)
  {
    static thread_local vector<int> tables[2] = {vector<int>(2 * OFFSET, 0), vector<int>(2 * OFFSET, 0)};
    return tables[i];
  }
};

// The distances of a layer that need a key of their own: no step reaches them from their set (or, when only cycles are
// left, the smallest one).
static vector<int> own_keys(const Needs &needs, const vector<int> &steps)
{
  vector<int> own;
  for (const vector<int> &set : needs.sets) {
    Positions p(0, set);
    vector<int> direct(steps);
    for (int v : set) {
      bool reached = false;
      for (int k : steps) reached |= v == k || (labs(long(v) - k) < OFFSET && p.at[OFFSET + v - k]);
      if (!reached) direct.push_back(v);
    }
    while (true) {
      const Chain c = chain(set, direct, steps, p.at);
      if (c.order.size() == set.size()) break;
      int missing = 0;
      for (size_t j = 0; j < set.size(); j++)
        if (const int v = set[j]; c.from[j] == -2 && (!missing || make_pair(abs(v), v) < make_pair(abs(missing), missing))) missing = v;
      direct.push_back(missing);
    }
    own.insert(own.end(), direct.begin() + steps.size(), direct.end());
  }
  unique_sorted(own);
  return own;
}

// The program of a layer: the operations in the order of the generated code (depth first from the output); a result
// takes the buffer of an operand read for the last time. A distance is rotated from 0 if its key exists (`direct`),
// else with a step from another distance.
static Program program_of(const Part &part, bool first, const vector<int> &steps, const vector<int> &direct)
{
  const Layer &l = part.form;
  const Sizes &size = part.size;
  const Needs &needs = part.needs;
  const Positions positions[2] = {{0, needs.sets[0]}, {1, needs.sets[1]}};
  Chain chains[2];
  for (int i = 0; i < 2; i++) chains[i] = chain(needs.sets[i], direct, steps, positions[i].at);
  const vector<int> &small = needs.sets[0], &big = needs.sets[1];
  const int input = small.size();  // the position of the input among the small rotations
  vector<int> uses(input + 1, 0), rotated(input + 1, 0);
  const auto position = [&](int a) { return a ? positions[0].at[OFFSET + a] - 1 : input; };
  for (const auto &[g, a] : needs.products) uses[position(a)]++;
  for (int i : chains[0].order) { const int u = chains[0].from[i] < 0 ? input : chains[0].from[i]; uses[u]++; rotated[u]++; }
  vector<vector<int>> children(big.size() + 1);  // the last one: added to the output
  for (auto it = chains[1].order.rbegin(); it != chains[1].order.rend(); ++it)
    children[chains[1].from[*it] < 0 ? big.size() : chains[1].from[*it]].push_back(*it);

  Program p;
  int live = !first, decomposed = -1;  // the input of the network keeps its buffer, that of another layer does not
  p.live = live;
  vector<char> done(input + 1, 0);
  done[input] = 1;
  const auto grow = [&]() { p.live = max(p.live, ++live); };
  const auto read = [&](int i) { return --uses[i] == 0 && (i != input || !first); };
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
  p.hoisted = decomposed >= 0;
  p.time = p.decompositions * size.decompose + p.rotations * size.rotate + p.products * size.product + size.rescale;
  return p;
}

// The keys the network has besides those its distances need: the chosen steps and those of the folds. `exists` is by
// distance in [0, slots).
static void add_steps(const Network &w, const vector<int> &steps, vector<char> &exists)
{
  const int n = w.parts[0].form.n;
  exists.assign(n, 0);
  for (int k : steps) exists[(k % n + n) % n] = 1;
  for (const Part &p : w.parts) for (int i = 0; i < p.form.folds; i++) exists[(p.form.block << i) % n] = 1;
}

// The distances of a layer whose key exists, whichever layer needs it.
static vector<int> direct_of(const Part &part, const vector<char> &exists)
{
  const int n = part.form.n;
  vector<int> out;
  for (const vector<int> &set : part.needs.sets) for (int v : set) if (exists[(v % n + n) % n]) out.push_back(v);
  unique_sorted(out);
  return out;
}

// The program of the network with these steps. The layers share the keys.
static Total total_of(const Network &w, const vector<int> &steps)
{
  Total t;
  const int n = w.parts[0].form.n;
  static thread_local vector<char> exists;
  add_steps(w, steps, exists);
  const auto same = [&](size_t i) {  // the layer before, when it is the same one in the same form
    return i && w.parts[i].needs.sets[0] == w.parts[i - 1].needs.sets[0] && w.parts[i].needs.sets[1] == w.parts[i - 1].needs.sets[1];
  };
  for (size_t i = 0; i < w.parts.size(); i++) {
    t.own.push_back(same(i) ? t.own.back() : own_keys(w.parts[i].needs, steps));
    for (int v : t.own.back()) exists[(v % n + n) % n] = 1;
  }
  t.keys = count(exists.begin(), exists.end(), 1);
  bool hoisted = false;
  double ciphertext = w.outside.ciphertext;
  for (size_t i = 0; i < w.parts.size(); i++) {
    t.parts.push_back(program_of(w.parts[i], i == 0, steps, direct_of(w.parts[i], exists)));
    const Program &p = t.parts.back();
    t.time += p.time; t.rotations += p.rotations; t.decompositions += p.decompositions; t.products += p.products;
    ciphertext = max(ciphertext, w.parts[i].size.ciphertext);
    hoisted |= p.hoisted;
  }
  // Two layers that read the same ciphertext compute their common rotations once: they stay until the second one.
  vector<int> waiting(w.parts.size(), 0);
  for (size_t i = 0; i < w.parts.size(); i++) {
    if (w.parts[i].twin < 0) continue;
    const vector<int> &a = w.parts[w.parts[i].twin].needs.sets[0], &b = w.parts[i].needs.sets[0];
    vector<int> both;
    set_intersection(a.begin(), a.end(), b.begin(), b.end(), back_inserter(both));
    for (size_t j = w.parts[i].twin + 1; j <= i; j++) waiting[j] += both.size();
  }
  double live = 0;
  for (size_t i = 0; i < w.parts.size(); i++)
    live = max(live, waiting[i] + max(t.parts[i].live + w.outside.carried, w.outside.live));
  // The compiled program creates a ciphertext buffer only when none is free, so there are as many as the most in use at
  // once. Each keeps the size of the highest level written into it (ring.Poly.Resize), and any free one is taken by any
  // operation: the largest size for all of them is an upper bound, exact for one layer.
  t.ciphertexts = live * ciphertext;
  const Sizes &size = w.parts[0].size;
  t.ram = size.fixed + w.outside.held + t.keys * size.key +
          max(w.outside.setup, t.products * size.plaintext + t.ciphertexts + hoisted * size.hoisting + w.outside.during);
  return t;
}

// Feasible states rank by speed, above the others, which rank by how far they are over the budget (Deb 2000).
static double score(const Network &w, const Total &t)
{
  if (w.budget > 0 && t.ram > w.budget) return -log(t.ram / w.budget);
  return log(1 + w.first_time / t.time);
}

static void observe_network(Network &w, float *f, float *mask, float *state)
{
  Part &part = w.parts[w.at];
  Layer &l = part.form;
  const Total &total = w.now;
  const Program &now = total.parts[w.at];
  float old[ACTIONS * FEATURES], old_mask[ACTIONS];
  observe(l, old, old_mask);
  memset(f, 0, sizeof(float) * CHOICES * WIDTH);
  memset(mask, 0, sizeof(float) * CHOICES);
  const auto id = [&](int d) { return (d % l.n + l.n) % l.n; };
  static thread_local vector<char> elsewhere;  // the keys the network has without this layer
  add_steps(w, w.steps, elsewhere);
  for (size_t i = 0; i < w.parts.size(); i++) if (int(i) != w.at) for (int v : total.own[i]) elsewhere[id(v)] = 1;
  for (int a = 0; a < SHARES + FOLDS; a++) {
    copy(old + a * FEATURES, old + (a + 1) * FEATURES, f + a * WIDTH);
    mask[a] = old_mask[a];
    if (a < int(l.shares.size())) f[a * WIDTH + 20] = elsewhere[id(l.shares[a])];
  }

  // Keys: a step among the distances of the layer and the gaps between neighbours, those with the most pairs first.
  set<int> found;
  vector<pair<int, int>> ranked;
  for (const vector<int> *v : {&l.small, &l.big})
    for (size_t i = 0; i < v->size(); i++) {
      if ((*v)[i]) found.insert((*v)[i]);
      if (i) found.insert((*v)[i] - (*v)[i - 1]);
    }
  for (int k : w.steps) found.erase(k);
  const PairCounter small(l.small), big(l.big);
  for (int k : found) ranked.push_back({-small(abs(k)) - big(abs(k)), k});
  sort(ranked.begin(), ranked.end());
  if (ranked.size() > size_t(KEYS)) ranked.resize(KEYS);
  w.offered.clear();
  const double distances = l.small.size() + l.big.size();
  for (size_t i = 0; i < ranked.size(); i++) {
    const int k = ranked[i].second, a = SHARES + FOLDS + i;
    vector<int> steps(w.steps);
    steps.insert(lower_bound(steps.begin(), steps.end(), k), k);
    w.offered.push_back(k);
    const Total after = total_of(w, steps);
    float *x = f + a * WIDTH;
    copy(old, old + 5, x);
    x[8] = log2(abs(k) + 1.0) / 15; x[9] = k < 0; x[10] = -ranked[i].first / distances;
    x[16] = 1; x[17] = 10 * log2(after.time / total.time); x[18] = 10 * log2(after.ram / total.ram);
    x[19] = 10 * log2(double(after.keys) / max(1, total.keys)); x[20] = elsewhere[id(k)];
    mask[a] = after.keys < total.keys;  // a step that saves the network no key is not offered
  }

  // The RAM without the layers not visited yet, still in their plain form: what is already decided.
  static thread_local vector<char> decided;
  add_steps(w, w.steps, decided);
  double weights = 0;
  int left = 0, mine = 0;
  for (size_t i = 0; i < w.parts.size(); i++) {
    if (!w.parts[i].visited && int(i) != w.at) { left++; continue; }
    for (int v : total.own[i]) decided[id(v)] = 1;
    weights += total.parts[i].products * part.size.plaintext;
  }
  for (int v : total.own[w.at]) mine += !elsewhere[id(v)];
  const Sizes &size = part.size;
  const double kept = size.fixed + w.outside.held + count(decided.begin(), decided.end(), 1) * size.key + weights, own = total.own[w.at].size();
  const auto over = [&](double ram) { return w.budget > 0 ? max(-4.0, min(8.0, log2(ram / w.budget))) : -4.0; };
  const float out[STATE] = {
    float(over(total.ram)), float(w.budget <= 0), float(log2(w.first_time / total.time) / 5), float(total.keys * size.key / total.ram),
    float(total.ciphertexts / total.ram), float(total.products * size.plaintext / total.ram), float(log2(now.rotations + 1.0) / 10),
    float(log2(own + 1) / 10), float(now.decompositions / max(1.0, double(now.rotations))),
    float(log2(size.key / size.ciphertext) / 5), float(log2(size.decompose / size.rotate)), float(log2(part.diagonals.size() + 1.0) / 10),
    float(over(kept)), float(left / double(w.parts.size())), float(log2(double(w.parts.size())) / 5), float(now.time / total.time),
    float(mine / max(1.0, own)), float(log2(total.keys + 1.0) / 10), float(part.visited),
    float((w.outside.held + w.outside.during) / total.ram)};
  copy(out, out + STATE, state);
}

extern "C" {
void network_sizes(int *out) { out[0] = SHARES; out[1] = FOLDS; out[2] = KEYS; out[3] = WIDTH; out[4] = STATE; }
void create_networks(int count) { networks.assign(count, Network()); }

// For each of the `count` layers: its number of diagonals, its output slots, whether it may fold and its twin (4 numbers), and
// its sizes (9 numbers); the diagonals one layer after another.
void reset_network(int i, int count, const int *about, const int *diagonals, int n, const double *sizes,
                   const double *outside, double budget)
{
  Network &w = networks[i];
  w.parts.assign(count, Part());
  w.at = w.quiet = 0;
  w.acted = false;
  w.budget = budget;
  w.outside = {outside[0], outside[1], outside[2], outside[3], outside[4], outside[5]};
  w.steps.clear();
  for (int j = 0; j < count; j++, about += 4, sizes += 9) {
    Part &p = w.parts[j];
    plain_form(p.form, diagonals, about[0], about[1], n, about[2]);
    p.diagonals.assign(diagonals, diagonals + about[0]);
    diagonals += about[0];
    p.size = {sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6], sizes[7], sizes[8]};
    p.visited = false;
    p.twin = about[3];
    p.needs = needs_of(p.form, p.diagonals);
  }
  w.now = total_of(w, w.steps);
  w.first_time = w.now.time;
}
void again(int i) { networks[i].quiet = 0; }

void observe_networks(int count, float *f, float *mask, float *state)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++)
    observe_network(networks[i], f + size_t(i) * CHOICES * WIDTH, mask + size_t(i) * CHOICES, state + size_t(i) * STATE);
}

// The reward of an action: the change of the score. CHOICES goes to the next layer, after the last one to the first
// again; the network is done once every layer in a row was left as it was. An action below 0 does nothing.
void step_networks(int count, const int *actions, float *reward, int *done)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) {
    const int a = actions[i];
    reward[i] = done[i] = 0;
    if (a < 0) continue;
    Network &w = networks[i];
    Part &part = w.parts[w.at];
    if (a == CHOICES) {
      part.visited = true;
      w.quiet = w.acted ? 0 : w.quiet + 1;
      w.acted = false;
      w.at = (w.at + 1) % w.parts.size();
      done[i] = w.quiet >= int(w.parts.size());
      continue;
    }
    const double before = score(w, w.now);
    if (a < SHARES + FOLDS) {
      apply(part.form, a);
      part.needs = needs_of(part.form, part.diagonals);
    } else {
      const int k = w.offered[a - SHARES - FOLDS];
      w.steps.insert(lower_bound(w.steps.begin(), w.steps.end(), k), k);
    }
    w.now = total_of(w, w.steps);
    w.acted = true;
    reward[i] = score(w, w.now) - before;
  }
}

// keys, rotations, decompositions, products; time, RAM. Of the network.
void network_now(int i, int *counts, double *costs)
{
  const Total &t = networks[i].now;
  counts[0] = t.keys; counts[1] = t.rotations; counts[2] = t.decompositions; counts[3] = t.products;
  costs[0] = t.time; costs[1] = t.ram;
}
// Of one layer: the block, the number of folds and the lowest distance; then one of its lists: the distances of the small
// (0) and of the big (1) rotations, the chosen steps (2), its other distances whose key exists (3).
int layer_now(int i, int j, int what, int *fold, int *out)
{
  const Network &w = networks[i];
  const Layer &l = w.parts[j].form;
  if (fold) { fold[0] = l.block; fold[1] = l.folds; fold[2] = l.low; }
  vector<int> v = what == 0 ? l.small : what == 1 ? l.big : w.steps;
  if (what == 3) {
    vector<char> exists;
    add_steps(w, w.steps, exists);
    for (const auto &own : w.now.own) for (int k : own) exists[(k % l.n + l.n) % l.n] = 1;
    const vector<int> direct = direct_of(w.parts[j], exists);
    v.clear();
    copy_if(direct.begin(), direct.end(), back_inserter(v), [&](int d) { return !count(w.steps.begin(), w.steps.end(), d); });
  }
  if (out) copy(v.begin(), v.end(), out);
  return v.size();
}
}
