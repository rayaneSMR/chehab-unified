"""Orders with a lower peak, for the memory planner (technique ``order``; Planner_algorithm.md, part B).

1. Accumulators. A tree of additions whose partial sums are used nowhere else is one sum: its terms can be
   computed in any order, each added as soon as it exists. Ciphertext addition is an addition modulo each
   prime, so the result is exactly the same. Only additions of results at the same level are regrouped.
2. Starting orders: the ones given, and a greedy one (run at once what frees memory; otherwise the
   operation after which, with everything it lets free, the least memory is held).
3. Moves on the operation that sets the peak, for each result waiting there and not used by it, largest
   first: USE SOONER (run its uses before) or COMPUTE LATER (produce it after). A move is kept only if it
   lowers the peak, or the number of operations at the peak.

The search uses a fast model of the memory; memory_planner recomputes the orders found with the estimator's
own formulas, and only keeps those with a lower minimum. The number of tries is bounded, not the time: a
program always gets the same plan.
"""
from __future__ import annotations

from collections import Counter


class Model:
    """values: operation ids. A node is an operation outside the sums; a sum is run by itself, one addition
    as soon as one of its terms exists. ``cost[i]``: (words of the result, work in a new buffer, work in its
    first operand's buffer, bytes of movable data), the first three in bytes too."""

    def __init__(self, ops: list, by_id: dict, deps: dict, levels: dict, cost: dict, fixed: float, sums=True):
        self.by_id, self.deps, self.cost, self.fixed = by_id, deps, cost, fixed
        uses = Counter(o for i in ops for o in by_id[i]["operands"] if o in deps)
        out = {i for i in ops if by_id[i].get("output")}
        self.out = out
        size = lambda i: cost[i][0]
        summing = {i for i in ops if by_id[i]["op"] == "add" and len(by_id[i]["operands"]) == 2
                   and sums and all(o in deps and levels.get(o) == levels.get(i) for o in by_id[i]["operands"])}
        inner = {o for i in summing for o in by_id[i]["operands"]
                 if o in summing and uses[o] == 1 and o not in out}
        self.sums, self.root_of = {}, {}      # root -> (terms with repetition, its additions)
        for root in (i for i in ops if i in summing and i not in inner):
            terms, adds, stack = [], [], [root]
            while stack:
                i = stack.pop()
                if i in inner or i == root:
                    adds.append(i)
                    stack += reversed(by_id[i]["operands"])
                else:
                    terms.append(i)
            if len(terms) > 2:
                self.sums[root] = (terms, adds)
        gone = {i for _, adds in self.sums.values() for i in adds}
        self.nodes = [i for i in ops if i not in gone]
        self.users = {i: [] for i in ops if i in self.sums or i not in gone}   # value -> nodes using it
        self.terms_of = {i: [] for i in self.users}                            # value -> sums it is a term of
        for i in self.nodes:
            for d in deps[i]:
                self.users[d].append(i)
        for root, (terms, _) in self.sums.items():
            for i in terms:
                self.terms_of[i].append(root)
        self.uses = {i: len(self.users[i]) + len(self.terms_of[i]) for i in self.users}
        self.first = {i: next(iter(by_id[i]["operands"][:1]), None) for i in ops}
        # What has to be run before a node: nodes only.
        self.sources = {}
        for v in ops:
            if v in self.sums:
                self.sources[v] = frozenset().union(*(self.sources[x] for x in self.sums[v][0]))
            elif v in self.users:
                self.sources[v] = frozenset((v,))
        self.before = {i: frozenset().union(*(self.sources[d] for d in deps[i])) for i in self.nodes}
        self.after = {i: set() for i in self.nodes}
        for i, ds in self.before.items():
            for d in ds:
                self.after[d].add(i)

    def start(self):
        return dict(held=0.0, left=dict(self.uses), live={}, acc={}, partial=set(), todo={r: len(t) for r, (t, _) in self.sums.items()})

    def _use(self, s, v):
        s["left"][v] -= 1
        if not s["left"][v] and v not in self.out:
            s["held"] -= s["live"].pop(v)

    def run(self, s, i, emit=None) -> float:
        """Runs a node and the additions it allows. Returns the peak bytes; updates the state."""
        size, new, over, need = self.cost[i]
        f = self.first[i]
        reuse = f in s["live"] and s["left"][f] == 1 and f not in self.out
        peak = self.fixed + s["held"] + (over if reuse else new) + need
        if emit is not None:
            emit.append((i, None))
        self._born(s, i, size)
        for d in self.deps[i]:
            self._use(s, d)
        return max(peak, self._add(s, i, emit))

    def _born(self, s, v, size):
        if self.uses[v] or v in self.out:
            s["live"][v] = size
            s["held"] += size

    def _add(self, s, v, emit) -> float:
        peak = 0.0
        for root in self.terms_of[v]:
            s["todo"][root] -= 1
            acc = s["acc"].get(root)
            if acc is None:
                s["acc"][root] = v          # the first term is the accumulator
                continue
            adds = self.sums[root][1]
            last = not s["todo"][root]
            me = root if last else adds[s["todo"][root]]      # adds[0] is the root
            size, new, over, _ = self.cost[root]
            free = lambda x: x in s["partial"] or (s["left"][x] == 1 and x not in self.out)
            x, y = (acc, v) if free(acc) or not free(v) else (v, acc)
            peak = max(peak, self.fixed + s["held"] + (over if free(x) else new))
            if emit is not None:
                emit.append((me, (x, y)))
            for d in (acc, v):
                if d in s["partial"]:
                    s["partial"].discard(d)
                    s["held"] -= s["live"].pop(d)
                else:
                    self._use(s, d)
            if last:
                self._born(s, root, size)
                peak = max(peak, self._add(s, root, emit))
            else:
                s["partial"].add(me)
                s["live"][me] = size
                s["held"] += size
                s["acc"][root] = me
        return peak

    def peaks(self, seq, emit=None) -> list:
        s = self.start()
        return [self.run(s, i, emit) for i in seq]

    def score(self, seq):
        p = self.peaks(seq)
        top = max(p)
        return top, sum(x >= top * (1 - 1e-12) for x in p)

    def greedy(self, rank: dict) -> list:
        """``rank``: the position in the order given, to break ties."""
        s, seq, left = self.start(), [], {i: len(self.before[i]) for i in self.nodes}
        ready = {i for i in self.nodes if not left[i]}

        def done(i):
            ready.discard(i)
            for j in self.after[i]:
                left[j] -= 1
                if not left[j]:
                    ready.add(j)

        def growth(i):
            """What running i now adds to the memory held, additions included."""
            size = self.cost[i][0]
            g = size if self.uses[i] or i in self.out else 0
            g -= sum(s["live"][d] for d in self.deps[i] if s["left"][d] == 1 and d not in self.out)
            for root in self.terms_of[i]:
                if s["acc"].get(root) is not None and s["left"][i] == 1:
                    g -= size
                    break
            return g
        while ready:
            best = min(ready, key=lambda i: (max(0, growth(i)), -len(self.after[i]) if growth(i) > 0 else 0, rank[i]))
            self.run(s, best)
            seq.append(best)
            done(best)
        return seq

    def improve(self, seq: list, tries: int) -> list:
        score, seen = self.score(seq), set()
        while tries > 0:
            moved = False
            for new in self._moves(seq):
                key = hash(tuple(new))
                if key in seen:
                    continue
                seen.add(key)
                tries -= 1
                got = self.score(new)
                if got < score:
                    seq, score, moved = new, got, True
                    break
                if tries <= 0:
                    break
            if not moved:
                break
        return seq

    def _moves(self, seq):
        peaks = self.peaks(seq)
        k = max(range(len(seq)), key=peaks.__getitem__)
        c, at = seq[k], {i: j for j, i in enumerate(seq)}
        s = self.start()
        for i in seq[:k]:
            self.run(s, i)
        waiting = sorted((v for v in s["live"] if v not in self.deps[c]), key=lambda v: (-s["live"][v], str(v)))
        owner = {a: root for root, a in s["acc"].items()}
        for v in waiting:
            users = [u for u in self.users.get(v, ()) if at[u] > k]
            roots = [owner[v]] if v in owner else []
            targets = set(users)
            for root in roots:             # an accumulator waits for the other terms of its sum
                targets |= {x for t in self.sums[root][0] for x in self.sources[t] if at[x] > k}
            if targets and not (v in self.out and not users):       # USE SOONER
                move, stack = set(), list(targets)
                while stack:
                    i = stack.pop()
                    if i not in move:
                        move.add(i)
                        stack += [d for d in self.before[i] if at[d] >= k]
                if c not in move:
                    group = [i for i in seq[k:] if i in move]
                    yield seq[:k] + group + [i for i in seq[k:] if i not in move]
            if v in at and at[v] < k and not any(at[u] <= k for u in self.after[v]):    # COMPUTE LATER
                move, changed = {v}, True
                while changed:             # with the operations that only serve it
                    changed = False
                    for i in list(move):
                        for d in self.before[i]:
                            if d not in move and self.after[d] <= move and d not in self.out:
                                move.add(d)
                                changed = True
                rest = [i for i in seq if i not in move]
                group = [i for i in seq if i in move]
                first = min((rest.index(u) for m in move for u in self.after[m] if u not in move), default=len(rest))
                late = rest.index(c) + 1
                for j in dict.fromkeys((first, late)):
                    if late <= j <= first:
                        yield rest[:j] + group + rest[j:]


def emit(model: Model, seq: list) -> tuple:
    out = []
    model.peaks(seq, out)
    return [i for i, _ in out], {i: ops for i, ops in out if ops}


def closer(model: Model, seq: list, a, b):
    """Two uses of the same data, a before b, brought together (technique ``group``): PULL b, with what it
    still needs, right after a; PUSH a, with what depends on it, right before b."""
    at = {i: j for j, i in enumerate(seq)}
    ka, kb = at[a], at[b]
    move, stack = set(), [b]
    while stack:
        i = stack.pop()
        if i not in move:
            move.add(i)
            stack += [d for d in model.before[i] if at[d] > ka]
    if a not in move and kb - ka > len(move):
        yield seq[:ka + 1] + [i for i in seq[ka + 1:] if i in move] + [i for i in seq[ka + 1:] if i not in move]
    move, stack = set(), [a]
    while stack:
        i = stack.pop()
        if i not in move:
            move.add(i)
            stack += [d for d in model.after[i] if at[d] < kb]
    if b not in {u for i in move for u in model.after[i]} and kb - ka > len(move):
        yield [i for i in seq[:kb] if i not in move] + [i for i in seq[:kb] if i in move] + seq[kb:]


def search(model: Model, given: dict, tries: int) -> tuple:
    """(sequence of operation ids, sums included; {regrouped addition: its two operands})."""
    keep = set(model.nodes)
    starts = [[i for i in seq if i in keep] for seq in given.values()]
    base = min(starts, key=model.score)
    starts.append(model.greedy({i: k for k, i in enumerate(base)}))
    found = min((model.improve(seq, tries) for seq in sorted(starts, key=model.score)[:2]), key=model.score)
    return emit(model, found)
