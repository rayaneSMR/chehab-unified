"""Memory planner: when each input, key and plaintext is in the fast memory, under a budget.

One algorithm for every library. The fast memory is the GPU's (HEonGPU; the slow one is the host) or the
RAM (Lattigo; the slow one is the disk). Sizes come from the library's profile (unified_memory.py), link
and compute speeds from BACKENDS. Design: Claude outputs/Planner_coding_plan.md.

    prepared = prepare(program)                  # once per program, independent of the budget
    plan = make_plan(prepared, budget_mb=512)    # the program fits exactly when prepared.m_min <= budget

Movable data (inputs, keys, plaintexts) have a copy in the slow memory: evicting them is free, using them
again costs a load. Intermediate ciphertexts are freed after their last use and never moved. If the budget
holds the compiler's program as it is, the plan is that program, unchanged.

Techniques ($FHE_RL_PLANNER_TECHNIQUES or the argument ``techniques``, comma-separated; default none):
    cut    keys, plaintexts and inputs hold only the primes of the level they are used at; a result is
           cut to the highest level it is still used at. Sizes follow the estimator's formulas, at a
           lower level: the estimator itself is only called, never changed.
    order  sums are regrouped and operations reordered to lower the minimum memory (memory_order.py).
    store  a result waiting for its next use can be moved to the slow memory: one copy out the first time,
           one load each time it is used again.
    group  for each budget, the uses of the data that costs the most reloads are brought together.
    prefetch  loads run while the GPU computes, just in time and only where the memory has room.

Not modelled: memory the transfers themselves need, fragmentation, and
generating a key in the fast memory before it is first moved out. All results are predictions.
"""
from __future__ import annotations

import heapq
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

from .unified_memory import MB, PROFILES, WORD, Ring, has_bootstrap, peak_memory, term_kind, term_levels

INF = math.inf


@dataclass(frozen=True)
class Backend:
    profile: str              # unified_memory.PROFILES
    link_gb_s: float          # slow memory -> fast memory
    ms_per_modmul: float      # one modular multiplication of exec_cost.program_cost, per coefficient
    relin_ops: tuple          # kinds of operations (unified_memory.term_kind) that use the relinearization key
    boot_objects: tuple       # setup objects only a bootstrap uses: moved together


BACKENDS = {
    # A100: 26 GB/s to the host; a rotation at level 10, N = 2^16, 8 P primes takes 1.14 ms.
    "heongpu": Backend("heongpu", 26.0, 1.14 / (1274 * 65536), ("relin", "square"),
                       ("bootstrap_matrices", "bootstrap_galois_keys", "bootstrap_switch_keys")),
    # Xeon E5-2680 v4: the same rotation takes 203 ms (benchmarks/memory_costs/oplatency, ResNet20's
    # parameters). The disk's speed is an ASSUMPTION (NVMe), to be measured on the target machine.
    "lattigo": Backend("lattigo", 3.0, 203.0 / (1128 * 65536), ("mul_cc", "square"),
                       ("bootstrap_keys", "bootstrap_matrices")),
}


TECHNIQUES = ("cut", "order", "store", "group", "prefetch")
TRIES = 50          # moves tried by the search of an order: bounded, so that a program always has the same plan

GROUP_TRIES = 30    # the same for the technique group, once per budget


def parse_techniques(value=None) -> frozenset:
    if value is None:
        value = os.environ.get("FHE_RL_PLANNER_TECHNIQUES", "")
    found = frozenset(x.strip() for x in value.split(",") if x.strip()) if isinstance(value, str) else frozenset(value)
    if found - set(TECHNIQUES):
        raise ValueError(f"unknown planner techniques {sorted(found - set(TECHNIQUES))}; known: {TECHNIQUES}")
    return found


@dataclass
class Order:
    """One order of the operations, with what does not depend on the budget. Bytes."""
    ops: list                 # term ids
    need: list                # per position: the movable data the operation uses
    base: list                # per position: everything else in memory while it runs
    m_min: float
    critical: dict            # the operation that sets m_min: its kind and its memory by component
    rewired: dict = field(default_factory=dict)   # regrouped additions: id -> their two operands
    made: list | None = None  # per position: (("res", id), bytes) the operation leaves, when results can be stored
    at: list | None = None    # per position: {data it uses: bytes it needs of it}; None: the full sizes
    drops: dict = field(default_factory=dict)   # result -> level it is cut to once computed (technique cut)


@dataclass
class Prepared:
    backend: Backend
    size: dict                # movable data -> bytes; keys: ("in", id), ("key", step | "relin" | "boot"), ("pt", label)
    orders: dict              # name -> Order
    floor: float              # bytes the setup needs, whatever the plan
    unplanned: float          # peak bytes of the compiler's program as it is
    compute_ms: float | None  # None: the library's bootstrap has no cost model
    n_ops: int = 0
    techniques: frozenset = frozenset()
    build: object = field(default=None, repr=False)   # node sequence -> its orders (technique group)
    model: object = field(default=None, repr=False)   # memory_order.Model
    op_ms: dict | None = field(default=None, repr=False)   # operation -> its share of compute_ms
    full_input_bytes: int = 0  # the inputs as the compiler's program holds them

    @property
    def m_min(self) -> float:
        """MB: the smallest budget the program runs in."""
        return min(self.unplanned, max(self.floor, min(o.m_min for o in self.orders.values()))) / MB

    @property
    def m_unplanned(self) -> float:
        return self.unplanned / MB

    @property
    def input_bytes(self) -> int:
        return sum(s for o, s in self.size.items() if o[0] == "in")

    def critical(self) -> dict:
        return min(self.orders.values(), key=lambda o: o.m_min).critical


@dataclass
class Plan:
    fits: bool
    m_min: float                         # MB
    peak: float | None = None            # MB; None if it does not fit, like everything below
    order: str | None = None             # "unplanned": the compiler's program as it is
    moved_mb: float | None = None        # first load of the inputs, and every reload
    reloaded_mb: float | None = None     # and every copy out of a stored result
    setup_mb: float | None = None        # first load of keys and plaintexts, not counted in the time
    load_ms: float | None = None         # loading not hidden by computation (technique prefetch)
    time_ms: float | None = None         # also None without a cost model
    actions: list | None = field(default=None, repr=False)  # (store | evict | load | cut | run | free, data or term id)
    schedule: Order | None = field(default=None, repr=False)   # the order followed; None: the compiler's program
    prefetch: list | None = field(default=None, repr=False)  # (data, loaded from operation, needed by operation)


# ---------------------------------------------------------------------------------- the program

def depth_first(ops: list, deps: dict) -> list:
    """Finish one result before starting the next, the heaviest operand first: few live ciphertexts."""
    used = {d for i in ops for d in deps[i]}
    weight = {}
    for i in ops:  # Sethi-Ullman numbers
        ds = sorted((weight[d] for d in deps[i]), reverse=True)
        weight[i] = max([1] + [w + k for k, w in enumerate(ds)])
    done, out = set(), []
    for root in (i for i in ops if i not in used):
        stack = [(root, False)]
        while stack:
            i, ready = stack.pop()
            if i in done:
                continue
            if ready:
                done.add(i)
                out.append(i)
                continue
            stack.append((i, True))
            stack += [(d, False) for d in sorted(deps[i], key=weight.get)]
    return out


def prepare(program: dict, backend: str | None = None, techniques=None) -> Prepared:
    """What the plans of a program need, for every budget. ``backend`` defaults to the export's."""
    techniques = parse_techniques(techniques)
    b = BACKENDS[backend or program["backend"]]
    profile = PROFILES[b.profile]()
    r = profile.ring(program)
    terms = program["terms"]
    by_id = {t["id"]: t for t in terms}
    levels = term_levels(program, r, profile)
    unplanned = peak_memory(program, profile).total
    setup = profile.setup(program, r)
    ops = [t for t in terms if t["role"] == "op"]

    # Fixed data. A lazy object counts what the whole circuit writes of it, whatever the order.
    movable = {"relin_key", "galois_keys", *b.boot_objects}
    lazy = set(profile.lazy) if profile.residency == "written" else set()
    fixed_words = {k: v for k, v in setup.items() if k not in movable and k not in lazy}
    regions = defaultdict(dict)
    for t in ops:
        for name, parts in profile.written_by(t, by_id, r, levels).items():
            for region, words in parts.items():
                regions[name][region] = max(regions[name].get(region, 0), setup[name] if words is None else words)
    fixed_words |= {name: sum(parts.values()) for name, parts in regions.items()}
    fixed = WORD * sum(fixed_words.values()) + profile.baseline(program, r)

    # The setup's own peaks: encrypting one input (the others are already moved out), building the bootstrap.
    floor = fixed
    has_inputs = any(t["role"] == "input" and t["type"] == "cipher" for t in terms)
    if has_inputs and profile.input_encryption(r) is not None:
        floor = fixed + WORD * profile.input_encryption(r)
    if has_bootstrap(program):
        boot = sum(setup.get(k, 0) for k in b.boot_objects)
        floor = max(floor, fixed + WORD * (boot + profile.setup_transient(program, r)))

    key_words = _key_words(profile, r, setup["relin_key"], "cut" in techniques)
    size, deps, need, at = {}, {}, {}, {}
    for t in ops:
        i = t["id"]
        data, deps[i], at[i] = [], [], {}
        ciphers = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
        level = min((levels[o] for o in ciphers), default=r.max_level)   # the level it computes at
        for o in dict.fromkeys(t["operands"]):
            u = by_id[o]
            if u["type"] == "plain":
                k = ("pt", u.get("label", o) if u["role"] == "input" else o)
                at[i][k] = WORD * r.plaintext(levels[ciphers[0]] if ciphers and "cut" in techniques else None)
            elif u["role"] == "input":
                k = ("in", o)
                at[i][k] = WORD * min(profile.input_words(r), r.ciphertext(level) if "cut" in techniques else math.inf)
            else:
                deps[i].append(o)
                continue
            data.append(k)
        kind = term_kind(t, by_id)
        if t["op"] == "rotate":
            data.append(("key", t["steps"]))
            at[i][data[-1]] = WORD * key_words(level)  # every switching key has the same size
        if kind in b.relin_ops:
            data.append(("key", "relin"))
            at[i][data[-1]] = WORD * key_words(level)
        if t["op"] == "bootstrap":
            data.append(("key", "boot"))
            at[i][data[-1]] = WORD * sum(setup.get(k, 0) for k in b.boot_objects)
        need[i] = list(dict.fromkeys(data))
        for o, s in at[i].items():     # the copy in the slow memory: cut to the highest level it is used at
            size[o] = max(size.get(o, 0), s)

    # Every term has its own buffer: the compiler's sharing is only valid in the compiler's order.
    own = {t["id"]: dict(t, object=t["id"]) for t in terms}
    names = {"compiler": [t["id"] for t in ops]}
    names["depth_first"] = depth_first(names["compiler"], deps)
    if names["depth_first"] == names["compiler"]:
        del names["depth_first"]
    cut = _Cut(own, deps, levels, r, b) if "cut" in techniques else None
    orders = {name: _order(seq, own, deps, need, at, levels, profile, r, fixed, cut) for name, seq in names.items()}

    def build(name, seq, rewired, only=None):
        """The orders of a sequence, by name: with its sums regrouped, results stored, data kept larger.
        ``only``: the name of the one wanted."""
        new = {**own, **{i: dict(own[i], operands=list(ops)) for i, ops in rewired.items()}}
        after = {**deps, **{i: list(dict.fromkeys(ops)) for i, ops in rewired.items()}}
        c = _Cut(new, {i: after[i] for i in seq}, levels, r, b) if cut else None
        if only:
            made = {}
            stored = "+store" in only
            made[name + "+store" * stored] = _order(seq, new, after, need, at, levels, profile, r, fixed, c, store=stored)
        else:
            made = {name: _order(seq, new, after, need, at, levels, profile, r, fixed, c)}
            if "store" in techniques:
                o = _order(seq, new, after, need, at, levels, profile, r, fixed, c, store=True)
                if o.m_min < made[name].m_min:
                    made[name + "+store"] = o
        for o in made.values():
            o.rewired = rewired
        if cut:
            made |= {n + "+wide": w for n, o in made.items() if (w := _wide(o))}
        return made

    model = None
    if techniques & {"order", "group"}:
        model, single = _order_model(names, own, deps, at, levels, profile, r, fixed, cut, "order" in techniques)
        lowest = min(o.m_min for o in orders.values())
        if "order" in techniques and lowest > max(floor, single) * 1.01:   # else, at most 1% to win
            from .memory_order import search
            found = build("search", *search(model, names, TRIES))
            if found["search"].m_min < lowest:
                orders |= found
    if techniques & {"cut", "store"}:
        for name, seq in names.items():
            orders |= build(name, seq, {})

    return Prepared(b, size, orders, floor, unplanned, _compute_ms(program, b), len(ops), techniques,
                    *((build, model) if "group" in techniques else (None, None)),
                    _op_ms(program, by_id, levels, r) if "prefetch" in techniques else None,
                    WORD * profile.input_words(r) * sum(o[0] == "in" for o in size))


def _order_model(names, by_id, deps, at, levels, profile, r, fixed, cut, sums):
    """(memory_order.Model of the program, bytes of its largest single operation: no order goes below)."""
    from .memory_order import Model

    words = {i: profile.input_words(r) for i, t in by_id.items() if t["role"] == "input" and t["type"] == "cipher"}
    cost, single = {}, 0
    for i in names["compiler"]:
        t, first = by_id[i], by_id[i]["operands"][0]
        new = _operation(t, by_id, profile, r, levels, None, words, cut)
        over = _operation(dict(t, object=first), by_id, profile, r, levels, words[first], words, cut) if first in deps else new
        words[i] = new[0]
        data = sum(at[i].values())
        cost[i] = (WORD * new[0], WORD * new[1], WORD * over[1], data)
        single = max(single, fixed + WORD * (sum(words[d] for d in deps[i]) + min(new[1], over[1])) + data)
    return Model(names["compiler"], by_id, deps, levels, cost, fixed, sums), single


def _operation(t, by_id, profile, r, levels, buffer, words, cut):
    """(words of the result, words of work) of an operation, by the estimator's formulas, then cut."""
    result, work = profile.operation(t, by_id, r, levels[t["id"]], levels, buffer, words)
    return _cut_result(cut, t, by_id, profile, r, levels, result, work, buffer) if cut else (result, work)


def _wide(order: Order) -> Order | None:
    """The same order with each data at the highest level it will still be used at, not only the level of
    the use: more memory, but no reload when the level goes up again (after a bootstrap). An input or a
    plaintext above the operation's level is copied to be dropped: at most twice its size. None if equal."""
    at, top = [], {}
    for now in reversed(order.at):
        for o, s in now.items():
            top[o] = max(top.get(o, 0), s)
        at.append({o: top[o] for o in now})
    at.reverse()
    if at == order.at:
        return None
    base = [b + sum(2 * a[o] for o, s in now.items() if o[0] != "key" and a[o] > s)
            for b, a, now in zip(order.base, at, order.at)]
    m_min = max(order.m_min, max(b + sum(a.values()) for b, a in zip(base, at)))
    return Order(order.ops, order.need, base, m_min, order.critical, order.rewired, order.made, at, order.drops)


def _key_words(profile, r, full: int, cut: bool):
    """Level of the operand -> words of the switching key it needs: 2 polynomials per digit in use, on
    the primes still in Q and those of P. HEonGPU needs its kernels changed for it (option B)."""
    if not cut:
        return lambda level: full
    units = lambda q: profile.digits(Ring(r.log_n, q, r.p)) * (q + r.p)
    return lambda level: full * units(level + 1) // units(r.q)


class _Cut:
    """The words a result needs once cut to the highest level it is still used at."""

    def __init__(self, by_id, deps, levels, r, backend):
        self.levels, self.words = dict(levels), {}
        self.shrunk = False                         # whether the last _cut_result cut its result
        top = {}
        for i in deps:
            ciphers = [o for o in by_id[i]["operands"] if by_id[o]["type"] == "cipher"]
            low = min((levels[o] for o in ciphers), default=r.max_level)
            for o in ciphers:
                top[o] = max(top.get(o, -1), low)
        polys = {}
        for i in deps:                              # the compiler's order: operands come first
            t = by_id[i]
            kind = term_kind(t, by_id)
            if kind == "mul_cc":
                polys[i] = 2 if kind in backend.relin_ops else 3
            elif t["op"] in ("relin", "square", "rotate", "bootstrap"):
                polys[i] = 2
            else:
                polys[i] = max([2] + [polys.get(o, 2) for o in t["operands"]])
            if t["type"] != "cipher" or i not in levels:
                continue
            if not t.get("output") and i in top:
                self.levels[i] = min(levels[i], top[i])
            self.words[i] = r.ciphertext(self.levels[i], polys[i])
        for o, level in top.items():                # the inputs are loaded at the level of each use
            if by_id[o]["role"] == "input":
                self.levels[o] = level


def _order(seq, by_id, deps, need, at, levels, profile, r, fixed, cut=None, store=False) -> Order:
    outputs = {i for i in seq if by_id[i].get("output")}
    last = {d: k for k, i in enumerate(seq) for d in deps[i]}
    words = {i: profile.input_words(r) for i, t in by_id.items() if t["role"] == "input" and t["type"] == "cipher"}
    live, held = {}, 0
    base, m_min, critical = [], -1, {}
    drops = {}                             # result -> level it is cut to, once computed
    made, needs, sizes = [], [], []        # with ``store``: the results are data like the others
    for k, i in enumerate(seq):
        t = by_id[i]
        first = t["operands"][0]
        # As the compiler does: the result overwrites its first operand if nothing uses it afterwards.
        reuse = first in live and last[first] == k and first not in outputs
        term, buffer = (dict(t, object=first), live[first]) if reuse else (t, None)
        result, work = _operation(term, by_id, profile, r, levels, buffer, words, cut)
        if cut and cut.shrunk:
            drops[i] = cut.levels[i]
        now, size = need[i], at[i]
        if store:
            movable = [d for d in deps[i] if d not in outputs]
            now = need[i] + [("res", d) for d in movable]
            size = {**at[i], **{("res", d): WORD * live[d] for d in movable}}
            made.append((("res", i), WORD * result) if i in last and i not in outputs else None)
        needs.append(now)
        sizes.append(size)
        base.append(fixed + WORD * (held + work))
        parts = defaultdict(float, intermediates=WORD * held, other=fixed + WORD * work)
        for o in now:
            parts[{"in": "inputs", "key": "keys", "pt": "weights", "res": "intermediates"}[o[0]]] += size[o]
        total = sum(parts.values())
        if total > m_min:
            m_min, critical = total, dict(kind=t["op"], parts=dict(parts))
        words[i] = live[i] = result
        if not store or i in outputs:
            held += result
        for d in deps[i]:
            if last[d] == k and d not in outputs:
                freed = live.pop(d)
                held -= 0 if store else freed
        if i not in last and i not in outputs:  # never used
            held -= 0 if store else live[i]
            del live[i]
    if profile.outputs_copied():
        total = fixed + WORD * (held + sum(words[i] for i in outputs))
        if total > m_min:
            m_min, critical = total, dict(kind="output", parts=dict(intermediates=total - fixed, other=fixed))
    return Order(list(seq), needs, base, m_min, critical, made=made if store else None, at=sizes, drops=drops)


def _cut_result(cut, t, by_id, profile, r, levels, result, work, buffer):
    """(words, work) of an operation whose plaintexts come at its level and whose result is cut. The cut
    is a copy, the old buffer being freed after it: done only within the operation's own memory."""
    ciphers = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
    if ciphers and getattr(profile, "_align", None) and levels[ciphers[0]] < r.max_level:
        plains = sum(by_id[o]["type"] != "cipher" for o in t["operands"])
        work -= min(work, plains * r.plaintext())   # the estimator copies a top-level plaintext to drop it
    words = cut.words.get(t["id"], result)
    cut.shrunk = words < result and result + words - (buffer or 0) <= work
    if cut.shrunk:
        result = words
    return result, work


def _compute_ms(program: dict, b: Backend) -> float | None:
    from .exec_cost import program_cost
    if b.profile == "heongpu" and program["params"].get("bootstrap"):
        return None  # exec_cost has no model of HEonGPU's bootstrap
    return program_cost(program) * (1 << program["params"]["log_n"]) * b.ms_per_modmul


def _op_ms(program, by_id, levels, r) -> dict:
    """The part of each operation in program_cost: the cost of its kind at its level (joint_dp.Work).
    Relative values: the caller scales them to the program's time."""
    from .joint_dp import Work
    w = Work(r.log_n, r.p, r.max_level, 0).by_level
    out = {}
    for t in program["terms"]:
        if t["role"] != "op":
            continue
        ciphers = [o for o in t["operands"] if by_id[o]["type"] == "cipher"]
        level = min((levels[o] for o in ciphers), default=r.max_level)
        kind, get = term_kind(t, by_id), lambda k: w[k][level]
        relin = program["backend"] == "heongpu"            # a separate operation there
        out[t["id"]] = {"rotate": lambda: get("rotate"), "relin": lambda: get("rotate") + get("rescale"),
                        "mul_cc": lambda: get("mul") - (get("rotate") if relin else 0),
                        "square": lambda: get("square") + get("rescale"),
                        "mul_cp": lambda: get("mul_plain") + (get("rescale") if relin else 0),
                        "rescale": lambda: get("rescale")}.get(kind, lambda: 0.0)()
    return out


# ------------------------------------------------------------------------------------- the plan

def _next_uses(need: list) -> list:
    """Per position, the next position using each of its data (INF: none)."""
    after, out = {}, [None] * len(need)
    for k in range(len(need) - 1, -1, -1):
        out[k] = {o: after.get(o, INF) for o in need[k]}
        after.update((o, k) for o in need[k])
    return out


def _simulate(order: Order, size: dict, budget: float, repair: bool, trace: bool, first: list | None = None,
              log: dict | None = None):
    """(reloaded bytes, peak bytes, actions). Evicts the data whose next use is furthest (Belady); with
    ``repair``, puts back the evicted data that still fit once a larger one is out.

    A data whose next use is at another level: larger, it is dropped and loaded again; smaller, it is cut
    in place if the copy fits. If not, a key stays as it is, and the rest is dropped.
    A result (("res", id), technique store) is copied out the first time it is evicted: counted with the
    reloads. ``first``, if a list, receives the bytes of the inputs' first loads; ``log``,
    if a dict, the memory at each operation, the loads (operation, data, bytes, first load of a key or a
    plaintext) and the copies out (operation, bytes)."""
    upcoming = _next_uses(order.need)
    at = order.at or [{o: size[o] for o in now} for now in order.need]
    held, has, seen, heap = {}, {}, set(), []   # held: data -> next use; has: data -> bytes held
    used = reloaded = peak = 0                  # heap: (-next use, tie, data), lazily cleaned
    actions = [] if trace else None
    upcoming_result = {}
    if order.made:
        for k in range(len(order.need) - 1, -1, -1):
            upcoming_result.update((o, k) for o in order.need[k] if o[0] == "res")
    saved = set()                               # results with a copy in the slow memory
    for k, now in enumerate(order.need):
        room = budget - order.base[k]
        if sum(max(has.get(o, 0), at[k][o]) for o in now) > room:   # keys kept too large
            for o in now:
                if o in held and has[o] > at[k][o]:
                    used -= has.pop(o)
                    del held[o]
                    if trace:
                        actions.append(("evict", o))
                    if log is not None:
                        log["gone"].append((k, o))
        missing = [o for o in now if o not in held]
        total = order.base[k] + used + sum(at[k][o] for o in missing)
        evicted, aside = [], []
        while total > budget:
            entry = heapq.heappop(heap)   # never empty: budget >= order.m_min
            o = entry[2]
            if held.get(o) != -entry[0]:
                continue                  # an old entry
            if o in now:
                aside.append(entry)
                continue
            evicted.append((entry, has[o]))
            total -= has[o]
            used -= has.pop(o)
            del held[o]
        if repair:
            for entry, s in reversed(evicted[:-1]):  # the nearest next use first
                o = entry[2]
                if total + s <= budget:
                    total += s
                    used += s
                    held[o], has[o] = -entry[0], s
                    aside.append(entry)
        for entry in aside:
            heapq.heappush(heap, entry)
        out = [(e[2], s) for e, s in evicted if e[2] not in held]
        stored = [(o, s) for o, s in out if o[0] == "res" and o not in saved]
        saved.update(o for o, _ in stored)
        reloaded += sum(s for _, s in stored)
        if log is not None:
            log["mem"].append(total)
            log["loads"] += [(k, o, at[k][o], o not in seen and o[0] in ("key", "pt")) for o in missing]
            log["out"] += [(k, s) for _, s in stored]
            log["gone"] += [(k, o) for o, _ in out]
        for o in missing:
            has[o] = at[k][o]
            used += has[o]
            if o in seen:
                reloaded += has[o]
            elif first is not None and o[0] == "in":
                first.append(has[o])
            seen.add(o)
        peak = max(peak, total)
        if trace:
            actions += [("store", o) for o, _ in stored] + [("evict", o) for o, _ in out]
            actions += [("load", o) for o in missing] + [("run", order.ops[k])]
        for o in now:
            following = upcoming[k][o]
            if following != INF:
                new = at[following][o]
                fits = order.base[k] + used + new <= budget
                if new == has[o] or (new < has[o] and (fits or o[0] == "key")):
                    if new < has[o] and fits:
                        peak = max(peak, order.base[k] + used + new)
                        if log is not None:
                            log["mem"][k] = max(log["mem"][k], order.base[k] + used + new)
                        used += new - has[o]
                        has[o] = new
                        if trace:
                            actions.append(("cut", o))
                    held[o] = following
                    heapq.heappush(heap, (-following, str(o), o))
                    continue
            held.pop(o, None)
            used -= has.pop(o)
            if log is not None:
                log["gone"].append((k + 1, o))
            if trace:
                actions.append(("free" if following == INF else "evict", o))
        if order.made and order.made[k]:
            o, s = order.made[k]
            held[o], has[o] = upcoming_result[o], s
            heapq.heappush(heap, (-held[o], str(o), o))
            used += s
            seen.add(o)
    return reloaded, peak, actions


def make_plan(p: Prepared, budget_mb: float, with_actions: bool = False) -> Plan:
    """The plan that loads the least, among the orders, with and without repair; with prefetching, the
    shortest of the 3 that load the least, before and after grouping. If the program as it is fits, it is the plan, unless a technique
    does better."""
    budget = budget_mb * MB
    inputs = p.input_bytes
    setup = sum(p.size.values()) - inputs
    unplanned = budget >= p.unplanned
    if unplanned and not p.techniques:
        return _plan(p, "unplanned", 0, inputs, setup, p.unplanned, None)
    tried = []                              # (bytes moved, tie, order's name, order, repair, reloaded, first loads)
    if budget >= p.floor:
        for name, order in p.orders.items():
            if order.m_min > budget or (order.made and any(not x[5] for x in tried)):
                continue                      # no need to store a result when nothing is reloaded
            tried += _tries(p, name, order, budget, len(tried))
        ungrouped = sorted(tried)[:3]
        if "group" in p.techniques and tried and min(tried)[5]:
            tried += _group(p, budget, min(tried), len(tried))
    if unplanned and (not tried or min(tried)[0] >= p.full_input_bytes) and p.op_ms is None:
        return _plan(p, "unplanned", 0, p.full_input_bytes, setup, p.unplanned, None)
    if not tried:
        return Plan(unplanned, p.m_min) if not unplanned else _plan(p, "unplanned", 0, p.full_input_bytes, setup, p.unplanned, None)
    best, hidden = min(tried), None
    if p.op_ms is not None and p.compute_ms is not None:
        found = [(_prefetch(p, x[3], budget, x[4]), x) for x in {x[1]: x for x in sorted(tried)[:3] + ungrouped}.values()]
        hidden, best = min(found, key=lambda f: (f[0][0], f[1][0], f[1][1]))
    _, _, name, order, repair, reloaded, first = best
    _, peak, actions = _simulate(order, p.size, budget, repair, with_actions)
    if hidden:
        peak = max(peak, hidden[1])
    plan = _plan(p, name, reloaded, first, setup, max(peak, p.floor), actions)
    plan.schedule = order
    if hidden:
        plan.time_ms, plan.load_ms, plan.prefetch = hidden[0], hidden[0] - p.compute_ms, hidden[2]
    return plan


def _tries(p, name, order, budget, tie):
    out = []
    for repair in (False, True):
        first = []
        reloaded, _, _ = _simulate(order, p.size, budget, repair, False, first)
        out.append((reloaded + sum(first), tie + len(out), name, order, repair, reloaded, sum(first)))
        if not reloaded:
            break
    return out


def _group(p, budget, start, tie):
    """Technique group: moves the uses of the data that costs the most reloads closer, while it helps."""
    from .memory_order import closer, emit
    nodes = set(p.model.nodes)
    seq, best, found = [i for i in start[3].ops if i in nodes], start, []
    tries, seen = GROUP_TRIES, set()
    while tries > 0 and best[5]:
        order, log = best[3], dict(mem=[], loads=[], out=[], gone=[])
        _simulate(order, p.size, budget, best[4], False, None, log)
        reloads, last, cost = [], {}, defaultdict(float)
        loads = {(k, o): s for k, o, s, _ in log["loads"]}
        for k, now in enumerate(order.need):
            for o in now:
                if o in last and (k, o) in loads:
                    reloads.append((o, last[o], k))
                    cost[o] += loads[k, o]
                last[o] = k
        moved = False
        for o, a, b in sorted(reloads, key=lambda x: (-cost[x[0]], str(x[0]), x[2] - x[1], x[1])):
            a, b = order.ops[a], order.ops[b]
            if a not in nodes or b not in nodes:
                continue                                  # an addition of a sum
            for new in closer(p.model, seq, a, b):
                key = hash(tuple(new))
                if key in seen or tries <= 0:
                    continue
                seen.add(key)
                tries -= 1
                better = [x for name, made in p.build("group", *emit(p.model, new), only=start[2]).items() if made.m_min <= budget
                          for x in _tries(p, name, made, budget, tie)]
                if better and min(better)[0] < best[0]:
                    best, seq, moved = min(better), new, True
                    tie += len(better)
                    found.append(best)
                    break
            if moved or tries <= 0:
                break
        if not moved:
            break
    return found


def _prefetch(p, order, budget, repair):
    """(time in ms, peak, [(data, operation from which it is loaded, operation that needs it)]). Two timelines,
    the computation and the link, which carries one transfer at a time. From the last load to the first, each
    starts as late as it can and still be ready, or as early as the memory allows. Nothing is evicted for it.
    A copy out stops the computation: the memory it frees is needed at once."""
    log = dict(mem=[], loads=[], out=[], gone=[])
    _simulate(order, p.size, budget, repair, False, None, log)
    total = sum(p.op_ms.values()) or 1.0
    ms = [p.op_ms[i] * p.compute_ms / total for i in order.ops]
    per_byte = 1 / (p.backend.link_gb_s * 1e6)
    mem, gone = list(log["mem"]), defaultdict(list)
    for k, o in log["gone"]:
        gone[o].append(k)
    out = defaultdict(float)
    for k, s in log["out"]:
        out[k] += s * per_byte
    free = list(ms)                     # computation time at each operation during which the link is idle
    starts = []
    for k, o, s, setup in reversed(log["loads"]):
        if setup:
            continue                    # keys and plaintexts are first loaded before the program
        lowest = max((e for e in gone[o] if e <= k), default=0)     # not while the old copy is there
        j, left = k, s * per_byte
        while j > lowest and left > 1e-12 and mem[j - 1] + s <= budget and not out[j]:
            j -= 1
            taken = min(left, free[j])
            free[j] -= taken
            left -= taken
        for m in range(j, k):
            mem[m] += s
        starts.append((j, k, o, s))
    starts.sort(key=lambda x: (x[0], x[1], str(x[2])))
    now = link = 0.0
    ready, n = defaultdict(float), 0
    for k in range(len(ms)):
        if out[k]:
            now = link = max(now, link) + out[k]
        while n < len(starts) and starts[n][0] == k:
            link = max(link, now) + starts[n][3] * per_byte
            ready[starts[n][1]] = link
            n += 1
        now = max(now, ready[k]) + ms[k]
    return now, max(mem), [(o, order.ops[j], order.ops[k]) for j, k, o, _ in starts if j < k]


def _plan(p, name, reloaded, inputs, setup, peak, actions) -> Plan:
    load = (inputs + reloaded) / (p.backend.link_gb_s * 1e6)
    return Plan(True, p.m_min, peak / MB, name, (inputs + reloaded) / MB, reloaded / MB, setup / MB, load,
                None if p.compute_ms is None else p.compute_ms + load, actions)


FEATURES = ("load_share", "reload_share", "log2_unplanned", "inputs", "keys", "weights", "intermediates", "other",
            "is_mul", "is_relin", "is_rotate", "is_other")


def plan_features(p: Prepared, plan: Plan, budget_mb: float) -> list[float]:
    """The planner's part of the agent's state (FEATURES), each value in [-1, 1]."""
    c = p.critical()
    total = sum(c["parts"].values())
    kind = {"mul": 0, "square": 0, "relin": 1, "rotate": 2}.get(c["kind"], 3)
    return [plan.load_ms / plan.time_ms if plan.time_ms else 0.0,
            plan.reloaded_mb / plan.moved_mb if plan.moved_mb else 0.0,
            max(-4.0, min(4.0, math.log2(p.m_unplanned / budget_mb))) / 4,
            *(c["parts"].get(k, 0.0) / total for k in FEATURES[3:8]),
            *(float(kind == j) for j in range(4))]


# ---------------------------------------------------------------- the exact solver (offline only)

def exact_reload_mb(p: Prepared, name: str, budget_mb: float, time_limit: float = 60.0) -> float | None:
    """The fewest MB reloaded for one order, by integer programming: for each gap between two uses of a
    data, keep it or reload it. With the technique cut it is a lower bound: cutting is free, and a data kept
    counts only for what its next use needs. None if the order does not fit or the solver did not prove its optimum."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    order = p.orders[name]
    if order.made:
        return None                        # stored results are not in this formulation
    if max(order.m_min, p.floor) > budget_mb * MB:
        return None
    at = order.at or [{o: p.size[o] for o in now} for now in order.need]
    gaps, last, largest, always = [], {}, {}, 0.0
    for k, now in enumerate(order.need):
        for o in now:
            if o in last and largest[o] < at[k][o]:
                always += at[k][o] / MB     # never held at this level before: loaded again anyway
            elif last.get(o, k) < k - 1:    # consecutive operations: kept for free
                gaps.append((at[k][o] / MB, last[o] + 1, k))
            last[o] = k
            largest[o] = max(largest.get(o, 0), at[k][o])
    if not gaps:
        return always
    rows = [t for _, a, b in gaps for t in range(a, b)]
    cols = [g for g, (_, a, b) in enumerate(gaps) for _ in range(a, b)]
    cost = np.array([g[0] for g in gaps])
    room = np.array([budget_mb - (base + sum(a[o] for o in now)) / MB
                     for base, now, a in zip(order.base, order.need, at)])
    a = coo_matrix((cost[cols], (rows, cols)), shape=(len(room), len(gaps)))
    found = milp(-cost, integrality=np.ones(len(gaps)), bounds=Bounds(0, 1),
                 constraints=LinearConstraint(a, -np.inf, room), options=dict(time_limit=time_limit))
    return float(always + cost.sum() + found.fun) if found.status == 0 else None
