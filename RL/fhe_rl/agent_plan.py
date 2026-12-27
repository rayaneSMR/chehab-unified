"""The memory plan that the agent edits: when each key, input, plaintext and result is in the fast memory.

There is no planner here. A plan only changes when the agent acts on it:

    OFFLOAD / KEEP   an interval is spent out of / in the fast memory      plan.decide(i, out)
    REORDER          an operation moves to another place                   plan.move(i, place)
    REWRITE, DECOMPOSE_KEY give another program; the plan is carried over  plan.carry(new_program)

An interval is the time between two uses of the same data (for a result, also between its computation and
its first use). In repeated use (the same program run again and again with the same keys), a key or a
plaintext also has an interval from its last use to its first use in the NEXT run: it "wraps".
Out: the memory is free during the interval, and the data is loaded again at its end. A result is also
copied out, once per run, the first time it leaves. An interval that covers no operation does not exist.

One rule gives the plan of any new state (a moved operation or another program): an interval that already
existed keeps its decision, a new one takes the default of the episode. The default is "in" if the first
program fits with everything in, else "out", which is the smallest memory of an order.

Sizes, memory outside the plan and operation times are those of memory_planner.prepare; its planning
functions are not used. Transfers do not overlap the computation. Memory between two runs is not modelled
separately. All results are predictions.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np

from .memory_planner import prepare
from .unified_memory import PROFILES, term_kind, term_levels

KINDS = ("add", "sub", "negate", "mul_cc", "mul_cp", "square", "relin", "rescale", "rotate", "bootstrap", "other")
EPS = 1e-9      # relative tolerance on a memory limit


class UnsupportedProgram(ValueError):
    """The program has no operation, or no time model (HEonGPU's bootstrap)."""


class CompiledProgram:
    """What the plans of one compiled program (chehab-program/1) need, whatever the plan."""

    def __init__(self, program: dict, repeated: bool = True):
        if not any(t["role"] == "op" for t in program["terms"]):
            raise UnsupportedProgram("the program has no operation")
        # store: results can be moved out. group and prefetch: only for prepared.build and op_ms.
        p = prepare(program, techniques=("store", "group", "prefetch"))
        if p.compute_ms is None:
            raise UnsupportedProgram("no time model for this program")
        terms = {t["id"]: t for t in program["terms"]}
        self.repeated = repeated
        self.first_order = tuple(p.orders["compiler"].ops)      # the compiler's
        self.deps = {i: tuple(p.model.deps[i]) for i in self.first_order}
        self.users = defaultdict(list)
        for i in self.first_order:
            for d in self.deps[i]:
                self.users[d].append(i)
        self.floor = p.floor                                    # bytes the setup needs, whatever the plan
        self.compute_ms = p.compute_ms
        self.bytes_per_ms = p.backend.link_gb_s * 1e6
        total = sum(p.op_ms.values())
        self.op_ms = {i: p.op_ms[i] * p.compute_ms / total if total else p.compute_ms / len(self.first_order)
                      for i in self.first_order}
        self.kind = {i: k if (k := self._kind(terms[i], terms)) in KINDS else "other" for i in self.first_order}
        profile = PROFILES[p.backend.profile]()
        ring = profile.ring(program)
        levels = term_levels(program, ring, profile)
        self.level = {i: levels.get(i, 0) / max(1, ring.max_level) for i in self.first_order}
        self.rotation_steps = frozenset(program["rotation_steps"])
        self.names = self._names(program["terms"])
        self._build = p.build
        # The most intervals an order can have: one per use, and one per use but the first for an input.
        uses = Counter(d for at in self.layout(self.first_order).at for d in at)
        self.max_intervals = sum(n - (d[0] == "in" or (d[0] != "res" and not repeated)) for d, n in uses.items())

    @staticmethod
    def _kind(term, terms):
        kind = term_kind(term, terms)
        return term["op"] if term["op"] in ("add", "sub") else kind

    @staticmethod
    def _names(terms) -> dict:
        """Term id -> a name that does not depend on the ids: what the term computes, from its inputs. It
        recognizes the operations that a rewrite did not change. Two limits of the compiler's export: the
        packed inputs are numbered (c0, c1...), and a constant has no name, only the slots where it is not
        zero, so equal ones are told apart by their order. A rewrite can shift both: decisions can then be
        lost, or given to another data. The plan stays valid: only its starting decisions differ."""
        names, seen = {}, Counter()
        for t in terms:
            what = (t["op"], t.get("steps"), [names[o] for o in t["operands"]]) if t["role"] == "op" \
                else (t["role"], t["type"], t.get("label"), t.get("scalar"), t.get("support"))
            name = hashlib.blake2b(repr(what).encode(), digest_size=12).hexdigest()
            names[t["id"]] = f"{name}.{seen[name]}"
            seen[name] += 1
        return names

    def data_name(self, data: tuple) -> tuple:
        """Keys (by step) and labelled plaintexts are already independent of the ids."""
        return data if data[0] == "key" or data[1] not in self.names else (data[0], self.names[data[1]])

    def layout(self, order):
        """memory_planner.Order: per operation, the data it uses (bytes) and the rest of the memory."""
        return self._build("agent", list(order), {}, only="agent+store")["agent+store"]

    def valid(self, order) -> bool:
        at = {i: k for k, i in enumerate(order)}
        return len(at) == len(order) and set(order) == set(self.first_order) \
            and all(at[d] < at[i] for i in order for d in self.deps[i])


class Interval(NamedTuple):
    data: tuple     # ("key", step | "relin" | "boot"), ("in", id), ("pt", label), ("res", id)
    start: int      # position of the use (or of the computation) before
    end: int        # position of the use after
    wraps: bool     # the use after is in the next run
    bytes: int
    name: tuple     # (data, operation at the end), independent of the ids: carries the decision

    def covered(self, n: int) -> tuple:
        """The operations during which the data is not used, as slices."""
        return (slice(self.start + 1, n), slice(0, self.end)) if self.wraps else (slice(self.start + 1, self.end),)


class Plan:
    """An order and a decision per interval. Never modified: each action returns a new plan."""

    def __init__(self, program: CompiledProgram, order, decisions: dict, default_out: bool, layout=None):
        self.program, self.order, self.default_out = program, tuple(order), default_out
        self.position = {i: k for k, i in enumerate(self.order)}
        self.layout = layout if layout is not None else program.layout(self.order)
        self.intervals = self._intervals()
        self.out = tuple(decisions.get(x.name, default_out) for x in self.intervals)
        n = len(self.order)
        # Memory during each operation: everything out, then each interval spent in the fast memory.
        self.need = np.array(self.layout.base, float) + [sum(at.values()) for at in self.layout.at]
        self.memory = self.need.copy()
        for x, out in zip(self.intervals, self.out):
            if not out:
                for part in x.covered(n):
                    self.memory[part] += x.bytes
        # layout.m_min also counts the copy of the outputs, for the libraries that make one.
        self.peak = max(float(self.memory.max()), program.floor, self.layout.m_min)
        written = {x.data: x.bytes for x, out in zip(self.intervals, self.out) if out and x.data[0] == "res"}
        self.moved = self._first_loads + sum(x.bytes for x, out in zip(self.intervals, self.out) if out) \
            + sum(written.values())
        self.time_ms = program.compute_ms + self.moved / program.bytes_per_ms

    def _intervals(self) -> list:
        uses, size, made = defaultdict(list), {}, {}
        for k, at in enumerate(self.layout.at):
            if self.layout.made[k]:
                data, size[data] = self.layout.made[k]
                made[data] = k
            for data, bytes_ in at.items():
                uses[data].append(k)
                size[data] = bytes_
        found, self._first_loads, n = [], 0, len(self.order)
        for data, ks in uses.items():
            points = ([made[data]] if data[0] == "res" else []) + ks
            pairs = [(a, b, False) for a, b in zip(points, points[1:]) if b - a > 1]
            if self.program.repeated and data[0] in ("key", "pt"):
                if (n - 1 - ks[-1]) + ks[0] > 0:
                    pairs.append((ks[-1], ks[0], True))
            elif data[0] != "res":
                self._first_loads += size[data]     # loaded in every run, whatever the plan
            found += [Interval(data, a, b, wraps, size[data],
                               (self.program.data_name(data), self.program.names[self.order[b]]))
                      for a, b, wraps in pairs]
        return sorted(found, key=lambda x: (x.start, x.end, str(x.name)))

    @classmethod
    def start(cls, program: CompiledProgram, limit: float) -> "Plan":
        """The first plan of an episode, ``limit`` in bytes: the compiler's order, everything in if it
        fits, else everything out. It fits if the compiler's order can fit at all."""
        plan = cls(program, program.first_order, {}, False)
        return plan if plan.fits(limit) else cls(program, plan.order, {}, True, plan.layout)

    @property
    def decisions(self) -> dict:
        return {x.name: out for x, out in zip(self.intervals, self.out)}

    def peak_all_in(self) -> float:
        """The peak of this order with every interval in the fast memory."""
        memory = self.memory.copy()
        for x, out in zip(self.intervals, self.out):
            if out:
                for part in x.covered(len(memory)):
                    memory[part] += x.bytes
        return max(self.peak, float(memory.max()))

    def fits(self, limit: float) -> bool:
        return self.peak <= limit * (1 + EPS)

    # ------------------------------------------------------------------------------- the actions

    def decide(self, i: int, out: bool) -> "Plan":
        """OFFLOAD (out) or KEEP (in) the interval ``i``."""
        return Plan(self.program, self.order, {**self.decisions, self.intervals[i].name: out},
                    self.default_out, self.layout)

    def places(self, i: int) -> tuple:
        """(first, last): the places the operation at position ``i`` can have, after what it uses and
        before what uses it. Every place between them is legal, its own included."""
        op = self.order[i]
        return (max((self.position[d] for d in self.program.deps[op]), default=-1) + 1,
                min((self.position[u] for u in self.program.users.get(op, ())), default=len(self.order)) - 1)

    def move(self, i: int, place: int) -> "Plan":
        """REORDER: the operation at position ``i`` goes to position ``place``."""
        order = list(self.order)
        order.insert(place, order.pop(i))
        return Plan(self.program, order, self.decisions, self.default_out)

    def carry(self, program: CompiledProgram) -> "Plan":
        """The plan of another program: the operations that did not change, with all they depend on, keep
        their relative order; a new operation comes right after the last one it uses (after the previous
        one of the compiler's order if it uses none)."""
        ids = {program.names[i]: i for i in program.first_order}
        order = [ids[name] for name in (self.program.names[i] for i in self.order) if name in ids]
        placed = set(order)
        for k, op in enumerate(program.first_order):
            if op not in placed:
                before = program.deps[op] or program.first_order[max(0, k - 1):k]
                order.insert(max((order.index(d) for d in before), default=-1) + 1, op)
        if not program.valid(order):        # possible only if two operations compute the same thing
            order = program.first_order
        return Plan(program, order, self.decisions, self.default_out)
