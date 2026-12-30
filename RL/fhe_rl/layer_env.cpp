// The networks of the merged agent (merged_agent.py): for the linear layers, the rewrites of rotation_env.cpp and the choice
// of the rotation keys, which they all share; for the activations, how each polynomial is split; and the time and the
// peak RAM of the program the whole network compiles to (network_flow.hpp; matmul.cpp, planned_matmul).
// tests/test_merged_agent.py compares them with the operations and the peak of that program.
#include "network_flow.hpp"
#include "rotation_env.cpp"

#include <functional>
#include <set>

static const int KEYS = 24, SPLITS = 6, CHOICES = SHARES + FOLDS + KEYS + SPLITS, WIDTH = 24, STATE = 27;

struct Sizes {  // words of 8 bytes (merged_agent.Context)
  double fixed, key, ciphertext, plaintext, hoisting;
};
struct Outside {  // what the network needs besides its linear layers (network_steps.bootstrapping), in words
  double held, ciphertext, during, setup;
};
struct Program {
  int rotations = 0, decompositions = 0, products = 0, additions = 0, live = 0, hoisted = 0;
};
struct Needs {  // what the diagonals need of a form: d = small + big on its block, the big rotation the smallest one
  vector<pair<int, int>> products;  // (big, small), sorted
  vector<int> sets[2];              // the distances other than 0 of the small and of the big rotations, sorted
};
struct Part {  // one linear layer of a network
  Layer form;
  vector<int> diagonals;
  Needs needs;
  int twin;  // the layer before that reads the same ciphertext, -1 if none
  bool visited;
};
struct Total {  // the program of a network
  double time = 0, ram = 0, ciphertexts = 0;
  vector<double> times;  // of each layer
  int keys = 0, rotations = 0, decompositions = 0, products = 0, additions = 0;
  vector<Program> parts;
  vector<vector<int>> own;  // of each layer, the distances that no chosen step reaches
};
struct Network {
  vector<Part> parts;
  Outside outside;
  Sizes size;
  Costs costs;
  int top;                             // the highest level
  vector<Step> written;                // the network, step by step
  vector<vector<double>> polynomials;  // of the activations, in order
  vector<int> splits;                  // of each polynomial: the degree below which it is no longer split
  Flow flow;                           // with these splits; it does not depend on the layers' forms
  vector<pair<bool, int>> stops;       // what the agent visits, in order: (a polynomial?, its number or the layer's)
  vector<char> seen;                   // whether each polynomial was visited
  vector<int> steps, offered;  // steps: the keys the agent chose, sorted; offered: those it can choose now
  Total now;
  int at, quiet;            // the stop being rewritten; how many stops in a row were left as they were
  bool acted;
  double budget, first_time;  // budget 0: no limit
};
static vector<Network> networks, best;  // best: the best program each network had since `remember` was first called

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
      if (!first) { live--; p.additions++; }
      first = false;
    }
    for (int c : children[i]) {
      sum(c);
      p.rotations++; p.decompositions++;
      if (!first) { live--; p.additions++; }
      first = false;
    }
  };
  sum(big.size());
  for (int i = 0; i < l.folds; i++) { grow(); live--; p.rotations++; p.decompositions++; p.additions++; }
  p.hoisted = decomposed >= 0;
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
static Total total_of(const Network &w, const vector<int> &steps, const Flow &flow)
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
  for (size_t i = 0; i < w.parts.size(); i++) {
    t.parts.push_back(program_of(w.parts[i], i == 0, steps, direct_of(w.parts[i], exists)));
    const Program &p = t.parts.back();
    const int l = flow.level[i];
    t.times.push_back(p.decompositions * w.costs.decompose[l] + p.rotations * w.costs.rotate[l] + p.products * w.costs.product[l] +
                      p.additions * w.costs.add[l] + w.costs.rescale[l]);
    t.time += t.times.back(); t.rotations += p.rotations; t.decompositions += p.decompositions; t.products += p.products;
    t.additions += p.additions;
    hoisted |= p.hoisted;
  }
  // Two layers that read the same ciphertext compute their common rotations once: they stay until the second one.
  vector<int> waiting(w.parts.size(), 0);
  for (size_t i = 0; i < w.parts.size(); i++) {
    if (w.parts[i].twin < 0) continue;
    const vector<int> &a = w.parts[w.parts[i].twin].needs.sets[0], &b = w.parts[i].needs.sets[0];
    vector<int> both;
    set_intersection(a.begin(), a.end(), b.begin(), b.end(), back_inserter(both));
    const int start = flow.position[w.parts[i].twin], stop = flow.position[i];
    for (size_t j = 0; j < w.parts.size(); j++)
      if (flow.position[j] > min(start, stop) && flow.position[j] <= max(start, stop)) waiting[j] += both.size();
  }
  double live = 0;
  for (size_t i = 0; i < w.parts.size(); i++)
    live = max(live, double(waiting[i] + max(t.parts[i].live + flow.others[i], flow.live)));
  // The compiled program creates a ciphertext buffer only when none is free, so there are as many as the most in use at
  // once. Each keeps the size of the highest level written into it (ring.Poly.Resize), and any free one is taken by any
  // operation: the largest size for all of them is an upper bound.
  const Sizes &size = w.size;
  t.time += flow.time;
  t.ciphertexts = live * max(size.ciphertext, w.outside.ciphertext);
  t.ram = size.fixed + w.outside.held + t.keys * size.key +
          max(w.outside.setup, (t.products + flow.constants) * size.plaintext + t.ciphertexts + hoisted * size.hoisting + w.outside.during);
  return t;
}

// Feasible states rank by speed, above the others, which rank by how far they are over the budget (Deb 2000).
static double score(const Network &w, const Total &t)
{
  if (w.budget > 0 && t.ram > w.budget) return -log(t.ram / w.budget);
  return log(1 + w.first_time / t.time);
}

static void observe_polynomial(Network &w, float *f, float *mask, float *state)
{
  const int j = w.stops[w.at].second, degree = int(w.polynomials[j].size()) - 1;
  const Total &total = w.now;
  w.offered.clear();
  for (int a = SHARES + FOLDS + KEYS, b = 2; a < CHOICES; a++, b *= 2) {
    w.offered.push_back(b);
    if (b > max(2, degree) || b == w.splits[j]) continue;
    vector<int> splits(w.splits);
    splits[j] = b;
    const Flow flow = flow_of(w.written, w.parts.size(), w.polynomials, splits, w.top, w.costs);
    const Total after = total_of(w, w.steps, flow);
    float *x = f + a * WIDTH;
    x[17] = 10 * log2(after.time / total.time); x[18] = 10 * log2(after.ram / total.ram);
    x[19] = 10 * log2(double(flow.multiplications) / w.flow.multiplications);
    x[21] = 1; x[22] = log2(b) / 6; x[23] = (flow.bootstraps - w.flow.bootstraps) / 4.0;
    mask[a] = 1;
  }
  state[18] = w.seen[j];
  state[20] = 1; state[21] = log2(degree + 1.0) / 7; state[22] = w.flow.input_level[j] / double(w.top); state[26] = log2(w.splits[j]) / 6;
}

static void observe_layer(Network &w, float *f, float *mask, float *state)
{
  const int here = w.stops[w.at].second;
  Part &part = w.parts[here];
  Layer &l = part.form;
  const Total &total = w.now;
  const Program &now = total.parts[here];
  float old[ACTIONS * FEATURES], old_mask[ACTIONS];
  observe(l, old, old_mask);
  const auto id = [&](int d) { return (d % l.n + l.n) % l.n; };
  static thread_local vector<char> elsewhere;  // the keys the network has without this layer
  add_steps(w, w.steps, elsewhere);
  for (size_t i = 0; i < w.parts.size(); i++) if (int(i) != here) for (int v : total.own[i]) elsewhere[id(v)] = 1;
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
    const Total after = total_of(w, steps, w.flow);
    float *x = f + a * WIDTH;
    copy(old, old + 5, x);
    x[8] = log2(abs(k) + 1.0) / 15; x[9] = k < 0; x[10] = -ranked[i].first / distances;
    x[16] = 1; x[17] = 10 * log2(after.time / total.time); x[18] = 10 * log2(after.ram / total.ram);
    x[19] = 10 * log2(double(after.keys) / max(1, total.keys)); x[20] = elsewhere[id(k)];
    mask[a] = after.keys < total.keys;  // a step that saves the network no key is not offered
  }

  int mine = 0;
  for (int v : total.own[here]) mine += !elsewhere[id(v)];
  const double own = total.own[here].size();
  state[6] = log2(now.rotations + 1.0) / 10; state[7] = log2(own + 1) / 10;
  state[8] = now.decompositions / max(1.0, double(now.rotations)); state[11] = log2(part.diagonals.size() + 1.0) / 10;
  state[15] = total.times[here] / total.time; state[16] = mine / max(1.0, own); state[18] = part.visited;
  state[22] = w.flow.level[here] / double(w.top);
}

static void observe_network(Network &w, float *f, float *mask, float *state)
{
  memset(f, 0, sizeof(float) * CHOICES * WIDTH);
  memset(mask, 0, sizeof(float) * CHOICES);
  memset(state, 0, sizeof(float) * STATE);
  const Total &total = w.now;
  const Sizes &size = w.size;
  // The RAM without the layers not visited yet, still in their plain form: what is already decided.
  const int n = w.parts[0].form.n;
  static thread_local vector<char> decided;
  add_steps(w, w.steps, decided);
  double weights = w.flow.constants * size.plaintext;
  int left = 0;
  for (size_t i = 0; i < w.parts.size(); i++) {
    if (!w.parts[i].visited && w.stops[w.at] != make_pair(false, int(i))) { left++; continue; }
    for (int v : total.own[i]) decided[(v % n + n) % n] = 1;
    weights += total.parts[i].products * size.plaintext;
  }
  const double kept = size.fixed + w.outside.held + count(decided.begin(), decided.end(), 1) * size.key + weights;
  const auto over = [&](double ram) { return w.budget > 0 ? max(-4.0, min(8.0, log2(ram / w.budget))) : -4.0; };
  state[0] = over(total.ram); state[1] = w.budget <= 0; state[2] = log2(w.first_time / total.time) / 5;
  state[3] = total.keys * size.key / total.ram; state[4] = total.ciphertexts / total.ram; state[5] = total.products * size.plaintext / total.ram;
  state[9] = log2(size.key / size.ciphertext) / 5; state[10] = log2(w.costs.decompose[w.top] / w.costs.rotate[w.top]);
  state[12] = over(kept); state[13] = left / double(w.parts.size()); state[14] = log2(double(w.stops.size())) / 5;
  state[17] = log2(total.keys + 1.0) / 10;
  state[19] = (w.outside.held + w.outside.during + w.flow.constants * size.plaintext) / total.ram;
  const double boots = w.flow.bootstraps * w.costs.bootstrap;
  state[23] = boots / total.time; state[24] = (w.flow.time - boots) / total.time; state[25] = w.flow.bootstraps / double(w.stops.size());
  (w.stops[w.at].first ? observe_polynomial : observe_layer)(w, f, mask, state);
}

extern "C" {
void network_sizes(int *out) { out[0] = SHARES; out[1] = FOLDS; out[2] = KEYS; out[3] = SPLITS; out[4] = WIDTH; out[5] = STATE; }
void create_networks(int count) { networks.assign(count, Network()); best.clear(); }

// about: for each of the `count` layers, its number of diagonals, its output slots and whether it may fold. written: the
// steps of the network (Step, 4 numbers each). polynomials: their coefficients one after another, degrees + 1 of each.
// sizes: Sizes (5), Outside (4), the cost of a bootstrap, then the tables of Costs, one after another, levels 0 to top.
void reset_network(int i, int count, const int *about, const int *diagonals, int n, int steps, const int *written, int polynomials,
                   const int *lengths, const double *coefficients, int top, const double *sizes, double budget)
{
  Network &w = networks[i];
  w = Network();
  w.parts.assign(count, Part());
  w.at = w.quiet = 0;
  w.acted = false;
  w.budget = budget;
  w.top = top;
  w.size = {sizes[0], sizes[1], sizes[2], sizes[3], sizes[4]};
  w.outside = {sizes[5], sizes[6], sizes[7], sizes[8]};
  w.costs.bootstrap = sizes[9];
  sizes += 10;
  for (auto table : {&Costs::decompose, &Costs::rotate, &Costs::product, &Costs::rescale, &Costs::multiply, &Costs::square, &Costs::add}) {
    (w.costs.*table).assign(sizes, sizes + top + 1);
    sizes += top + 1;
  }
  for (int j = 0; j < count; j++, about += 3) {
    Part &p = w.parts[j];
    plain_form(p.form, diagonals, about[0], about[1], n, about[2]);
    p.diagonals.assign(diagonals, diagonals + about[0]);
    diagonals += about[0];
    p.visited = false;
    p.twin = -1;
    p.needs = needs_of(p.form, p.diagonals);
  }
  for (int j = 0; j < polynomials; j++) {
    w.polynomials.emplace_back(coefficients, coefficients + lengths[j]);
    coefficients += lengths[j];
    w.splits.push_back(compiler_split(w.polynomials.back()));
  }
  w.seen.assign(polynomials, 0);
  map<int, int> reader;
  int polynomial = 0;
  for (int j = 0; j < steps; j++, written += 4) {
    const Step s{written[0], written[1], written[2], written[3]};
    w.written.push_back(s);
    if (s.kind == Step::LINEAR) {
      if (reader.count(s.a)) w.parts[s.b].twin = reader[s.a];
      reader[s.a] = s.b;
      w.stops.push_back({false, s.b});
    } else if (s.kind == Step::POLYNOMIAL) w.stops.push_back({true, polynomial++});
  }
  w.flow = flow_of(w.written, count, w.polynomials, w.splits, top, w.costs);
  w.now = total_of(w, w.steps, w.flow);
  w.first_time = w.now.time;
}
int place(int i) { return networks[i].at; }  // the number of the stop the agent is at
void again(int i) { networks[i].quiet = 0; }
// Keeps the program of each network if it is better than the one kept (score), the first one if they are equal; then
// `recall` puts the kept ones back.
void remember()
{
  if (best.empty()) { best = networks; return; }
  for (size_t i = 0; i < networks.size(); i++) if (score(networks[i], networks[i].now) > score(best[i], best[i].now)) best[i] = networks[i];
}
void recall() { networks = best; best.clear(); }

void observe_networks(int count, float *f, float *mask, float *state)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++)
    observe_network(networks[i], f + size_t(i) * CHOICES * WIDTH, mask + size_t(i) * CHOICES, state + size_t(i) * STATE);
}

// The reward of an action: the change of the score. CHOICES goes to the next stop (a layer or a polynomial), after the last
// one to the first again; the network is done once every stop in a row was left as it was. An action below 0 does nothing.
void step_networks(int count, const int *actions, float *reward, int *done)
{
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) {
    const int a = actions[i];
    reward[i] = done[i] = 0;
    if (a < 0) continue;
    Network &w = networks[i];
    const auto [polynomial, here] = w.stops[w.at];
    if (a == CHOICES) {
      if (polynomial) w.seen[here] = 1;
      else w.parts[here].visited = true;
      w.quiet = w.acted ? 0 : w.quiet + 1;
      w.acted = false;
      w.at = (w.at + 1) % w.stops.size();
      done[i] = w.quiet >= int(w.stops.size());
      continue;
    }
    const double before = score(w, w.now);
    if (a >= SHARES + FOLDS + KEYS) {
      w.splits[here] = w.offered[a - SHARES - FOLDS - KEYS];
      w.flow = flow_of(w.written, w.parts.size(), w.polynomials, w.splits, w.top, w.costs);
    } else if (a < SHARES + FOLDS) {
      Part &part = w.parts[here];
      apply(part.form, a);
      part.needs = needs_of(part.form, part.diagonals);
    } else {
      const int k = w.offered[a - SHARES - FOLDS];
      w.steps.insert(lower_bound(w.steps.begin(), w.steps.end(), k), k);
    }
    w.now = total_of(w, w.steps, w.flow);
    w.acted = true;
    reward[i] = score(w, w.now) - before;
  }
}

// keys, rotations, decompositions, products, bootstraps, products of ciphertexts outside the layers, constants, additions in the layers;
// time, RAM, time outside the layers. Of the network. Then the split of each polynomial and the level of each layer.
void network_now(int i, int *counts, double *costs, int *splits, int *levels)
{
  const Total &t = networks[i].now;
  counts[0] = t.keys; counts[1] = t.rotations; counts[2] = t.decompositions; counts[3] = t.products;
  const Flow &flow = networks[i].flow;
  counts[4] = flow.bootstraps; counts[5] = flow.multiplications; counts[6] = flow.constants; counts[7] = t.additions;
  costs[0] = t.time; costs[1] = t.ram; costs[2] = flow.time;
  copy(networks[i].splits.begin(), networks[i].splits.end(), splits);
  copy(flow.level.begin(), flow.level.end(), levels);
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
