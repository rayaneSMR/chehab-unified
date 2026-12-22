#include "fheco/ckks/joint_placement.hpp"
#include "fheco/ckks/level_dag.hpp"
#include "fheco/ir/op_code.hpp"
#include "fheco/ir/term.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

// Each function mirrors the one of RL/fhe_rl/joint_dp.py with the same name.

namespace fheco::ckks
{
namespace
{
constexpr int NONE = -1;
constexpr double FAR = 1e30;  // cost of what cannot be done
constexpr std::size_t ROOT = std::numeric_limits<std::size_t>::max();  // the reader of an output

enum Kind
{
  INPUT,
  ADD,
  ROTATE,
  MUL_PLAIN,
  MUL,
  SQUARE,
  RESCALE,
  KINDS
};
const char *const KIND_NAMES[KINDS] = {"input", "add", "rotate", "mul_plain", "mul", "square", "rescale"};

bool product(int kind)
{
  return kind == MUL_PLAIN || kind == MUL || kind == SQUARE;
}

int operand_degree(int kind, int degree)
{
  return product(kind) ? 1 : degree;
}

struct Cost
{
  std::vector<double> by_level[KINDS];  // ADD ... RESCALE; INPUT unused
  double bootstrap = 0;
  bool hoisted = false;
  std::vector<double> rotate_hoisted, decompose;
};

// Work: modular multiplications of textbook RNS-CKKS (hybrid key switching), by kind and level.
Cost work(int log_n, int alpha, int levels, std::size_t terms)
{
  Cost cost;
  const double ntt = log_n / 2.0;
  for (int level = 0; level <= levels; ++level)
  {
    const double q = level + 1;
    const double digits = std::ceil(q / alpha), raised = q + alpha;
    double sw = 0;
    sw += q * ntt;  // intt
    sw += digits * (raised * ntt + alpha * raised);  // decompose
    sw += 2 * digits * raised;  // inner
    sw += 2 * (alpha * ntt + alpha * q + q * ntt + q);  // mod_down
    cost.by_level[ADD].push_back(0);
    cost.by_level[ROTATE].push_back(sw);
    cost.by_level[MUL_PLAIN].push_back(2 * q);
    cost.by_level[MUL].push_back(4 * q + sw);
    cost.by_level[SQUARE].push_back(3 * q + sw);
    cost.by_level[RESCALE].push_back(2 * (q * ntt + level));
  }
  double top = 0;
  for (int k = ADD; k < KINDS; ++k)
    top = std::max(top, cost.by_level[k].back());
  // More than all the other work of any plan, which makes the objective lexicographic.
  cost.bootstrap = 1 + static_cast<double>(terms) * (top + cost.by_level[RESCALE].back());
  return cost;
}

// Table: measured latencies (benchmarks/memory_costs/oplatency): op, level, ms.
Cost table(const std::string &path, int levels)
{
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("joint placement: cannot read the latency table " + path);
  std::unordered_map<std::string, std::unordered_map<int, double>> rows;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line))
  {
    std::istringstream fields(line);
    std::string op, level, ms;
    if (!std::getline(fields, op, '\t') || !std::getline(fields, level, '\t') || !std::getline(fields, ms, '\t'))
      continue;
    rows[op][std::stoi(level)] = std::stod(ms);
  }
  Cost cost;
  for (int k = ADD; k < KINDS; ++k)
  {
    auto it = rows.find(KIND_NAMES[k]);
    if (it == rows.end())
      throw std::runtime_error(std::string("joint placement: the latency table has no ") + KIND_NAMES[k]);
    double highest = 0;  // dropping is free, so running at a level costs at least what any lower level does
    for (int level = 0; level <= levels; ++level)
    {
      auto at = it->second.find(level);
      highest = std::max(highest, at == it->second.end() ? 0.0 : at->second);
      cost.by_level[k].push_back(highest);
    }
  }
  auto boot = rows.find("bootstrap");
  if (boot == rows.end())
    throw std::runtime_error("joint placement: the latency table has no bootstrap");
  for (auto &[level, ms] : boot->second)
    cost.bootstrap = std::max(cost.bootstrap, ms);
  // Rotations of one source share its decomposition (the generator's hoisting).
  cost.hoisted = true;
  for (const char *name : {"rotate_hoisted", "decompose"})
  {
    auto &out = std::string(name) == "decompose" ? cost.decompose : cost.rotate_hoisted;
    auto it = rows.find(name);
    for (int level = 0; level <= levels; ++level)
    {
      double ms = 0;
      if (it != rows.end())
      {
        auto at = it->second.find(level);
        ms = at == it->second.end() ? 0.0 : at->second;
      }
      out.push_back(ms);
    }
  }
  return cost;
}

// The program without its rescales: what each term computes, not how its scale is managed.
struct Trace
{
  std::vector<std::size_t> order;
  std::unordered_map<std::size_t, int> kind;
  std::unordered_map<std::size_t, std::vector<std::size_t>> operands;
  std::set<std::size_t> outputs;
  int levels = 0;
  int floor = 0;  // lowest level a bootstrap accepts
};

struct Choice
{
  bool boot;
  int rescaled;
  int degree;
  int level;
};

// The ways to serve readers needing degree 1 at level a and degree 2 at level b (NONE: no such reader).
std::vector<Choice> choices(int kind, int a, int b, int levels, int floor)
{
  std::vector<Choice> out;
  if (kind == INPUT)
  {
    if (b == NONE)
      out.push_back({false, NONE, 1, a});
    return out;
  }
  for (bool boot : {false, true})
  {
    if (boot && a == NONE)
      break;
    const int need = boot ? floor : a;
    if (!product(kind) && b == NONE)
      out.push_back({boot, NONE, 1, need});
    if (need == NONE)
      out.push_back({boot, NONE, 2, b});
    else if (std::max(need + 1, b) <= levels)
      out.push_back({boot, need + 1, 2, std::max(need + 1, b)});
  }
  return out;
}

using Costs = std::unordered_map<std::size_t, std::vector<double>>;

// Cost of each term at each level. Each of the k > 1 rotations of a source pays 1/k of its one
// decomposition, which is exact when they run at one level and in a row.
Costs term_costs(const Trace &tr, const Cost &cost)
{
  std::unordered_map<std::size_t, int> rotations;
  for (auto t : tr.order)
    if (tr.kind.at(t) == ROTATE)
      ++rotations[tr.operands.at(t)[0]];
  Costs costs;
  for (auto t : tr.order)
  {
    const int kind = tr.kind.at(t);
    if (kind == INPUT)
      costs[t].assign(tr.levels + 1, 0.0);
    else if (kind == ROTATE && cost.hoisted && rotations[tr.operands.at(t)[0]] > 1)
    {
      const double k = rotations[tr.operands.at(t)[0]];
      std::vector<double> c;
      double highest = -std::numeric_limits<double>::infinity();
      for (int level = 0; level <= tr.levels; ++level)
      {
        highest = std::max(highest, cost.rotate_hoisted[level] + cost.decompose[level] / k);
        c.push_back(highest);
      }
      costs[t] = std::move(c);
    }
    else
      costs[t] = cost.by_level[kind];
  }
  return costs;
}

struct EdgeHash
{
  std::size_t operator()(const std::pair<std::size_t, std::size_t> &e) const
  {
    return std::hash<std::size_t>()(e.first) * 1000003u ^ std::hash<std::size_t>()(e.second);
  }
};
using Shares = std::unordered_map<std::pair<std::size_t, std::size_t>, double, EdgeHash>;

// V[t][a, b]: least cost of computing term t, needed at degree 1 and level a - 1 and at degree 2 and
// level b - 1 (0: not needed), when each edge to an operand carries a share of the operand's own V.
struct CostToGo
{
  int n = 0;
  std::vector<std::size_t> order;
  Shares share;
  std::unordered_map<std::size_t, std::vector<double>> V;  // row-major n x n: V[a * n + b]

  CostToGo(const Trace &tr, const Cost &cost, const Costs &costs)
  {
    n = tr.levels + 2;
    std::unordered_set<std::size_t> live(tr.outputs.begin(), tr.outputs.end());
    for (auto it = tr.order.rbegin(); it != tr.order.rend(); ++it)
      if (live.count(*it))
        live.insert(tr.operands.at(*it).begin(), tr.operands.at(*it).end());
    for (auto t : tr.order)
      if (live.count(t))
        order.push_back(t);
    std::unordered_map<std::size_t, int> readers;
    for (auto t : order)
      for (auto o : tr.operands.at(t))
        ++readers[o];
    for (auto o : tr.outputs)
      ++readers[o];
    for (auto t : order)
      for (auto o : tr.operands.at(t))
        share[{t, o}] = 1.0 / readers[o];
    for (auto o : tr.outputs)
      share[{ROOT, o}] = 1.0 / readers[o];

    std::vector<double> rescale(n, FAR);  // by level
    for (int level = 1; level <= tr.levels; ++level)
      rescale[level] = cost.by_level[RESCALE][level];
    for (auto t : order)
    {
      const int kind = tr.kind.at(t);
      std::vector<double> v(n * n, FAR);
      if (kind == INPUT)
      {
        for (int a = 0; a < n; ++a)
          v[a * n] = 0.0;
        V[t] = std::move(v);
        continue;
      }
      const auto &own = costs.at(t);
      std::vector<double> one(n, FAR), two(n, FAR);  // cost of running at degree 1 and 2, by level
      for (int l = 0; l < n - 1; ++l)
      {
        two[l] = own[l];
        if (!product(kind))
          one[l] = own[l];
      }
      for (auto o : tr.operands.at(t))
      {
        const double w = share.at({t, o});
        const auto &U = V.at(o);
        for (int l = 0; l < n - 1; ++l)
        {
          if (product(kind))
            two[l] += w * U[(l + 1) * n];
          else
          {
            one[l] += w * U[(l + 1) * n];
            two[l] += w * U[l + 1];
          }
        }
      }
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
          // computed at degree 2, rescaled when needed at degree 1 as well
          const int run = std::min(std::max(i, j - 1), n - 1);
          const double both = (i >= 1 && j >= 1) ? rescale[std::min(i, n - 1)] : 0.0;
          v[i * n + j] = both + two[run];
        }
      std::vector<double> alone(n);
      for (int l = 0; l < n; ++l)
        alone[l] = rescale[l] + two[l];
      std::vector<double> shifted(alone);
      for (int l = 0; l < n - 1; ++l)
        shifted[l] = std::min(alone[l + 1], one[l]);  // index: level needed at degree 1
      for (int l = 0; l < n - 1; ++l)
        v[(l + 1) * n] = shifted[l];
      for (int j = 1; j < n; ++j)
        v[j] = two[j - 1];
      v[0] = 0.0;
      std::vector<double> refreshed(v.begin() + (tr.floor + 1) * n, v.begin() + (tr.floor + 2) * n);
      for (int i = 1; i < n; ++i)
        for (int j = 0; j < n; ++j)
          v[i * n + j] = std::min(v[i * n + j], cost.bootstrap + refreshed[j]);
      for (auto &x : v)
        x = std::min(x, FAR);
      V[t] = std::move(v);
    }
  }

  double root(const Trace &tr) const
  {
    double total = 0;
    for (auto o : tr.outputs)
      total += share.at({ROOT, o}) * V.at(o)[1 * n + 0];
    return total;
  }
};

struct Plan
{
  double cost = 0, lower = 0;
  std::vector<std::size_t> bootstraps;
  std::map<std::size_t, int> rescales, level, degree;
  std::size_t max_states = 0;
  bool proved() const { return cost <= lower * (1 + 1e-9); }
};

struct Entry
{
  double g, total;
  std::vector<uint16_t> key;
  int parent;
  Choice choice;
};

// The cheapest plan found costing at most `bound`; false when the beam lost them all. A need
// (degree-1 level a, degree-2 level b) is coded a + 1 + (b + 1) n, 0 when there is none.
bool solve_beam(const Trace &tr, const Cost &cost, double bound, int beam, const CostToGo &go, const Costs &costs,
                Plan &plan)
{
  const int n = go.n, nn = n * n;
  const auto &order = go.order;
  const auto &rescale = cost.by_level[RESCALE];
  std::unordered_map<std::size_t, std::vector<double>> value;
  for (auto t : order)
  {
    std::vector<double> v(nn);
    for (int c = 0; c < nn; ++c)
      v[c] = go.V.at(t)[(c % n) * n + c / n];
    value[t] = std::move(v);
  }
  std::vector<uint16_t> merge(nn * nn);  // merge[y * nn + x]
  for (int y = 0; y < nn; ++y)
    for (int x = 0; x < nn; ++x)
      merge[y * nn + x] = static_cast<uint16_t>(std::max(x % n, y % n) + std::max(x / n, y / n) * n);
  // extra[p][r]: what it costs a state needing p to be no worse than one needing r; < 0 if it is worse.
  std::vector<double> extra(nn * nn, -1.0);
  for (int p = 0; p < nn; ++p)
    for (int r = 0; r < nn; ++r)
    {
      const int x = p % n - 1, y = p / n - 1, u = r % n - 1, v = r / n - 1;
      if (y <= v && x <= u)
        extra[p * nn + r] = 0.0;
      else if (y <= v && x + 1 <= v)
        extra[p * nn + r] = rescale[x + 1];
    }
  const double limit = bound < FAR ? bound * (1 + 1e-9) : FAR;

  std::unordered_map<std::size_t, int> slot;
  std::unordered_map<std::size_t, double> paid;
  std::set<std::size_t> alive(tr.outputs.begin(), tr.outputs.end());
  std::size_t peak = tr.outputs.size();
  for (auto it = order.rbegin(); it != order.rend(); ++it)
  {
    alive.erase(*it);
    alive.insert(tr.operands.at(*it).begin(), tr.operands.at(*it).end());
    peak = std::max(peak, alive.size() + 1);
  }
  std::vector<int> free;
  for (int k = static_cast<int>(peak) - 1; k >= 0; --k)
    free.push_back(k);
  std::vector<uint16_t> root(peak, 0);
  for (auto o : tr.outputs)  // sorted
  {
    slot[o] = free.back();
    free.pop_back();
    paid[o] = go.share.at({ROOT, o});
    root[slot[o]] = 1;
  }
  struct S
  {
    double f, spent;
    std::vector<uint16_t> needs;
  };
  std::vector<S> states{{go.root(tr), 0.0, root}};
  std::vector<std::vector<std::pair<int, Choice>>> steps;
  double lower = std::numeric_limits<double>::infinity();
  std::size_t widest = 1;
  if (states[0].f > limit)
    return false;
  for (auto it = order.rbegin(); it != order.rend(); ++it)
  {
    const std::size_t t = *it;
    const int kind = tr.kind.at(t);
    const auto &own = costs.at(t);
    const int at = slot.at(t);
    slot.erase(t);
    const auto &V = value.at(t);
    const double before = paid.at(t);
    paid.erase(t);
    free.push_back(at);
    struct Op
    {
      int where;
      const std::vector<double> *U;
      double old, now;
    };
    std::vector<Op> operands;
    for (auto o : tr.operands.at(t))
    {
      if (!slot.count(o))
      {
        slot[o] = free.back();
        free.pop_back();
        paid[o] = 0.0;
      }
      const double w = go.share.at({t, o});
      operands.push_back({slot[o], &value.at(o), paid[o], paid[o] + w});
      paid[o] += w;
    }
    std::vector<Entry> best;
    std::unordered_map<std::string, std::size_t> index;  // needs -> position in best (insertion order)
    std::unordered_map<int, std::vector<std::tuple<double, int, Choice>>> options;
    for (int parent = 0; parent < static_cast<int>(states.size()); ++parent)
    {
      const S &state = states[parent];
      const int code = state.needs[at];
      auto opt = options.find(code);
      if (opt == options.end())
      {
        std::vector<std::tuple<double, int, Choice>> list;
        for (const Choice &choice : choices(kind, code % n - 1, code / n - 1, tr.levels, tr.floor))
        {
          if (choice.degree == 2 && choice.level < 1)
            continue;
          const double price = own[choice.level] + (choice.rescaled != NONE ? rescale[choice.rescaled] : 0.0) +
                               (choice.boot ? cost.bootstrap : 0.0);
          const int need =
            operand_degree(kind, choice.degree) == 1 ? choice.level + 1 : (choice.level + 1) * n;
          list.emplace_back(price, need, choice);
        }
        opt = options.emplace(code, std::move(list)).first;
      }
      const double base = state.f - before * V[code];
      for (const auto &[price, need, choice] : opt->second)
      {
        double g = base + price;
        std::vector<uint16_t> child(state.needs);
        child[at] = 0;
        for (const Op &op : operands)
        {
          const int have = child[op.where];
          const int both = merge[need * nn + have];
          g += op.now * (*op.U)[both] - (op.old != 0.0 ? op.old * (*op.U)[have] : 0.0);
          child[op.where] = static_cast<uint16_t>(both);
        }
        if (g > limit)
          continue;
        const double total = state.spent + price;
        std::string key(reinterpret_cast<const char *>(child.data()), child.size() * sizeof(uint16_t));
        auto known = index.find(key);
        if (known == index.end())
        {
          index.emplace(std::move(key), best.size());
          best.push_back({g, total, std::move(child), parent, choice});
        }
        else if (total < best[known->second].total)
          best[known->second] = {g, total, std::move(child), parent, choice};
      }
    }
    std::vector<std::size_t> ranked(best.size());
    for (std::size_t k = 0; k < ranked.size(); ++k)
      ranked[k] = k;
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](std::size_t x, std::size_t y) { return best[x].total < best[y].total; });
    if (ranked.size() > 1)
    {
      std::vector<std::size_t> kept;
      for (std::size_t k : ranked)
      {
        bool dominated = false;
        for (std::size_t q : kept)
        {
          double total = best[q].total;
          bool worse = false;
          for (std::size_t c = 0; c < peak && !worse; ++c)
          {
            const int x = best[q].key[c], y = best[k].key[c];
            if (x == y)
              continue;
            const double e = extra[x * nn + y];
            if (e < 0)
              worse = true;
            else
            {
              total += e;
              if (total > best[k].total)
                worse = true;
            }
          }
          if (!worse)
          {
            dominated = true;  // q is no worse than k
            break;
          }
        }
        if (!dominated)
          kept.push_back(k);
      }
      ranked = std::move(kept);
    }
    if (static_cast<int>(ranked.size()) > beam)
    {
      std::stable_sort(ranked.begin(), ranked.end(), [&](std::size_t x, std::size_t y) { return best[x].g < best[y].g; });
      lower = std::min(lower, best[ranked[beam]].g);
      ranked.resize(beam);
    }
    if (ranked.empty())
      return false;
    widest = std::max(widest, ranked.size());
    std::vector<std::pair<int, Choice>> step;
    std::vector<S> next;
    for (std::size_t k : ranked)
    {
      step.emplace_back(best[k].parent, best[k].choice);
      next.push_back({best[k].g, best[k].total, std::move(best[k].key)});
    }
    steps.push_back(std::move(step));
    states = std::move(next);
  }

  int index = 0;
  for (int k = 1; k < static_cast<int>(states.size()); ++k)
    if (states[k].spent < states[index].spent)
      index = k;
  plan = Plan{};
  plan.cost = states[index].spent;
  plan.lower = std::min(lower, plan.cost);
  plan.max_states = widest;
  for (std::size_t s = 0; s < order.size(); ++s)
  {
    const std::size_t t = order[s];
    const auto &[parent, choice] = steps[order.size() - 1 - s][index];
    plan.level[t] = choice.level;
    plan.degree[t] = choice.degree;
    if (choice.rescaled != NONE)
      plan.rescales[t] = choice.rescaled;
    if (choice.boot)
      plan.bootstraps.push_back(t);
    index = parent;
  }
  return true;
}

// Replay a plan forwards, as a program would run; returns its cost or throws.
double check(const Trace &tr, const Plan &plan, const Cost &cost, const Costs &costs)
{
  std::unordered_map<std::size_t, std::map<int, int>> have;  // term -> degree -> highest level available
  double total = 0;
  std::set<std::size_t> boots(plan.bootstraps.begin(), plan.bootstraps.end());
  auto at = [&](std::size_t o, int degree) {
    auto it = have.at(o).find(degree);
    return it == have.at(o).end() ? NONE : it->second;
  };
  for (auto t : tr.order)
  {
    if (!plan.level.count(t))
      continue;
    const int kind = tr.kind.at(t), level = plan.level.at(t), degree = plan.degree.at(t);
    const std::string where = "joint placement: term $" + std::to_string(t);
    if (kind == INPUT)
    {
      have[t] = {{1, tr.levels}};
      continue;
    }
    for (auto o : tr.operands.at(t))
      if (at(o, operand_degree(kind, degree)) < level)
        throw std::logic_error(where + " reads $" + std::to_string(o) + " above its level");
    if (level < 0 || (degree == 2 && level < 1) || (product(kind) && degree != 2))
      throw std::logic_error(where + " runs at an impossible level or degree");
    total += costs.at(t)[level];
    have[t] = {{degree, level}};
    auto r = plan.rescales.find(t);
    if (r != plan.rescales.end())
    {
      if (degree != 2 || r->second < 1 || r->second > level)
        throw std::logic_error(where + " cannot be rescaled at level " + std::to_string(r->second));
      total += cost.by_level[RESCALE][r->second];
      have[t][1] = r->second - 1;
    }
    if (boots.count(t))
    {
      if (at(t, 1) < tr.floor)
        throw std::logic_error(where + " cannot be bootstrapped");
      total += cost.bootstrap;
      have[t][1] = tr.levels;
    }
  }
  for (auto o : tr.outputs)
    if (at(o, 1) < 0)
      throw std::logic_error("joint placement: output $" + std::to_string(o) + " is not at scale Delta");
  return total;
}

} // namespace

JointPlacement::JointPlacement(int l_eff, const std::shared_ptr<ir::Func> &func, const CKKSParams &params)
  : l_eff_(l_eff), func_(func), params_(params)
{}

JointPlacement::Result JointPlacement::solve(int beam, int widest)
{
  const auto started = std::chrono::steady_clock::now();
  LevelDAG model(l_eff_, func_, params_);
  const auto &flow = func_->data_flow();

  // ---- The program (bootstraps already in it are seen through, as bootstrap_dp.load does) ----
  std::vector<const ir::Term *> program;
  std::unordered_map<std::size_t, std::size_t> boot_source;
  for (auto *term : func_->get_top_sorted_terms())
  {
    if (term->type() != ir::Term::Type::cipher)
      continue;
    if (term->is_operation() && term->op_code().type() == ir::OpCode::Type::bootstrap)
      boot_source[term->id()] = term->operands()[0]->id();
    else
      program.push_back(term);
  }
  auto through = [&](std::size_t id) {
    for (auto it = boot_source.find(id); it != boot_source.end(); it = boot_source.find(id))
      id = it->second;
    return id;
  };
  auto cipher_operands = [&](const ir::Term *term) {
    std::vector<std::size_t> out;
    for (auto *operand : term->operands())
      if (operand->type() == ir::Term::Type::cipher)
        out.push_back(through(operand->id()));
    return out;
  };
  auto is_input = [](const ir::Term *term) {
    return term->is_leaf() || term->op_code().type() == ir::OpCode::Type::encrypt;
  };

  // ---- trace -------------------------------------------------------------------------------------
  Trace tr;
  tr.levels = l_eff_;
  std::unordered_map<std::size_t, std::size_t> source;
  for (const ir::Term *term : program)
  {
    const std::size_t i = term->id();
    const auto ops = cipher_operands(term);
    const auto type = is_input(term) ? ir::OpCode::Type::encrypt : term->op_code().type();
    if (!is_input(term) && (type == ir::OpCode::Type::rescale || type == ir::OpCode::Type::relin ||
                            type == ir::OpCode::Type::mod_switch))
    {
      source[i] = source.at(ops.at(0));
      continue;
    }
    source[i] = i;
    tr.order.push_back(i);
    int kind;
    if (is_input(term))
      kind = INPUT;
    else if (type == ir::OpCode::Type::mul)
      kind = ops.size() < 2 ? MUL_PLAIN : ops[0] == ops[1] ? SQUARE : MUL;
    else if (type == ir::OpCode::Type::square)
      kind = SQUARE;
    else if (type == ir::OpCode::Type::rotate)
      kind = ROTATE;
    else if (type == ir::OpCode::Type::add || type == ir::OpCode::Type::sub || type == ir::OpCode::Type::negate)
      kind = ADD;
    else
      throw std::runtime_error("joint placement: operation of term $" + std::to_string(i) + " has no rule");
    tr.kind[i] = kind;
    std::vector<std::size_t> unique;
    for (auto o : ops)
    {
      const std::size_t s = source.at(o);
      if (std::find(unique.begin(), unique.end(), s) == unique.end())
        unique.push_back(s);
    }
    tr.operands[i] = std::move(unique);
  }
  for (const ir::Term *term : program)
    if (flow.is_output(term))
      tr.outputs.insert(source.at(term->id()));

  // ---- costs -------------------------------------------------------------------------------------
  Result result;
  Cost cost;
  if (params_.joint_plan == "work")
  {
    const int alpha = static_cast<int>(params_.log_p.size());
    cost = work(static_cast<int>(params_.log_n), alpha, l_eff_, program.size());
    result.cost_model = "work";
  }
  else
  {
    cost = table(params_.joint_plan, l_eff_);
    result.cost_model = params_.joint_plan;
  }
  const Costs costs = term_costs(tr, cost);

  // ---- bound: the lazy placement as compiled (as_compiled) ----------------------------------------
  double bound = FAR;
  {
    // The program's own bootstraps when it has some (the placement the compiler made), else lazy's.
    std::unordered_set<std::size_t> chosen;
    for (auto &[boot, operand] : boot_source)
      chosen.insert(through(operand));
    if (boot_source.empty())
      for (auto id : model.get_bootstrap_locations())
        chosen.insert(id);
    std::unordered_map<std::size_t, int> level;
    double total = 0;
    bool fits = true;
    for (const ir::Term *term : program)
    {
      const std::size_t i = term->id();
      if (is_input(term))
        level[i] = l_eff_;
      else
      {
        int at = l_eff_;
        for (auto o : cipher_operands(term))
          at = std::min(at, level.at(o));
        const int d = model.estimate_term_depth(term);
        const auto type = term->op_code().type();
        if (at < 0)
        {
          fits = false;
          break;
        }
        if (type != ir::OpCode::Type::rescale && type != ir::OpCode::Type::relin &&
            type != ir::OpCode::Type::mod_switch)
          total += costs.at(i)[at];
        if (d && type != ir::OpCode::Type::mod_switch)
          total += cost.by_level[RESCALE][at];
        level[i] = at - d;
      }
      if (chosen.count(i))
      {
        total += cost.bootstrap;
        level[i] = l_eff_;
      }
    }
    if (fits)
    {
      bound = total;
      result.lazy_cost = total;
    }
  }

  // ---- place: widen the beam until the plan is proved optimal --------------------------------------
  CostToGo go(tr, cost, costs);
  double lower = go.root(tr);
  Plan best;
  bool found = false;
  for (int b = beam; b <= widest; b *= 4)
  {
    Plan plan;
    if (solve_beam(tr, cost, found ? best.cost : bound, b, go, costs, plan))
    {
      lower = std::max(lower, plan.lower);
      if (!found || plan.cost <= best.cost)
      {
        best = plan;
        result.beam = b;
        found = true;
      }
      best.lower = std::max(best.lower, std::min(lower, best.cost));
      if (best.proved())
        break;
    }
  }
  if (!found)
    throw std::runtime_error("joint placement: no plan within the bound and the beam");
  const double replayed = check(tr, best, cost, costs);
  if (std::abs(replayed - best.cost) > 1e-9 * std::max(1.0, std::abs(best.cost)))
    throw std::logic_error("joint placement: the plan costs " + std::to_string(replayed) + " replayed, " +
                           std::to_string(best.cost) + " by the search");

  result.cost = best.cost;
  result.lower = best.lower;
  result.proved = best.proved();
  result.bootstraps = best.bootstraps;
  result.rescales = best.rescales;
  result.level = best.level;
  result.degree = best.degree;
  result.max_states = best.max_states;
  result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return result;
}

std::string JointPlacement::to_json(const Result &r)
{
  std::ostringstream os;
  os << std::setprecision(17);
  auto list = [&](const std::vector<std::size_t> &v) {
    os << "[";
    for (std::size_t k = 0; k < v.size(); ++k)
      os << (k ? "," : "") << v[k];
    os << "]";
  };
  auto map = [&](const std::map<std::size_t, int> &m) {
    os << "{";
    bool first = true;
    for (auto &[k, v] : m)
    {
      os << (first ? "" : ",") << "\"" << k << "\":" << v;
      first = false;
    }
    os << "}";
  };
  std::string model;
  for (char c : r.cost_model)
  {
    if (c == '"' || c == '\\')
      model += '\\';
    model += c;
  }
  os << "{\"cost_model\": \"" << model << "\", \"cost\": " << r.cost << ", \"lower\": " << r.lower
     << ", \"proved\": " << (r.proved ? "true" : "false") << ", \"lazy_cost\": " << r.lazy_cost
     << ", \"beam\": " << r.beam << ", \"max_states\": " << r.max_states << ", \"seconds\": " << r.seconds
     << ", \"bootstraps\": ";
  list(r.bootstraps);
  os << ", \"rescales\": ";
  map(r.rescales);
  os << ", \"level\": ";
  map(r.level);
  os << ", \"degree\": ";
  map(r.degree);
  os << "}";
  return os.str();
}

std::string JointPlacement::plan_json(const std::shared_ptr<ir::Func> &func, const CKKSParams &params)
{
  try
  {
    JointPlacement joint(static_cast<int>(params.max_level()), func, params);
    auto plan = joint.solve();
    std::clog << "Joint placement: " << plan.bootstraps.size() << " bootstraps, " << plan.rescales.size()
              << " rescales, cost " << plan.cost << " (as compiled " << plan.lazy_cost << "), lower " << plan.lower
              << (plan.proved ? ", proved" : "") << ", beam " << plan.beam << ", " << plan.seconds << " s\n";
    return to_json(plan);
  }
  catch (const std::exception &e)
  {
    std::clog << "Joint placement failed: " << e.what() << "\n";
    std::string message;
    for (char c : std::string(e.what()))
    {
      if (c == '"' || c == '\\')
        message += '\\';
      message += c;
    }
    return "{\"error\": \"" + message + "\"}";
  }
}

} // namespace fheco::ckks
