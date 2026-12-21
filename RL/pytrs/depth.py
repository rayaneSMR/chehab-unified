"""The "reduce-depth" rule type: lower the multiplicative depth of scalar subexpressions.

A program's memory grows with its multiplicative depth: each level adds a prime to every ciphertext
and key, and past some depth the program needs bootstrapping. The other rules regroup products only
for vectors and up to 4 factors, and have neither associativity of * nor distribution for scalars, so
a long product or a polynomial in Horner's form keeps its depth. This rule rewrites, in one action and
over the whole expression (as the de-rotate rules do), every maximal scalar subexpression that is

1. a polynomial of one variable with constant coefficients, into Estrin's form (Estrin 1960):
   q_i = c_2i + c_2i+1 x, then pairs combined with x^2, x^4, ...: depth about log2(d) against d;
2. otherwise a product of n factors, into the grouping of least depth: repeatedly multiply the two
   shallowest factors (tree-height reduction, Baer & Bovet 1968; optimal by the exchange argument of
   Huffman's algorithm with max in place of +, the product being commutative and associative),

wherever this strictly lowers the depth. Both keep the value of the expression.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Optional

from expr import Const, Expr, Op, Var

SCALAR = {"+", "-", "*"}


def depth(e: Expr, memo: Optional[dict] = None) -> int:
    """Multiplicative depth of a scalar or vector expression (memo: id(node) -> depth, for one tree)."""
    if not isinstance(e, Op):
        return 0
    if memo is not None and id(e) in memo:
        return memo[id(e)]
    d = (e.op in ("*", "VecMul")) + max((depth(a, memo) for a in e.args), default=0)
    if memo is not None:
        memo[id(e)] = d
    return d


def polynomial(e: Expr, memo: Optional[dict] = None):
    """(variable or None, {degree: coefficient}) if e is a polynomial of at most one variable with
    constant coefficients; None otherwise (memo: id(node) -> result, for one tree)."""
    if memo is not None and id(e) in memo:
        return memo[id(e)]
    out = _polynomial(e, memo)
    if memo is not None:
        memo[id(e)] = out
    return out


def _polynomial(e: Expr, memo):
    if isinstance(e, Const):
        return None, {0: e.value}
    if isinstance(e, Var):
        return e.name, {1: 1}
    if not isinstance(e, Op) or e.op not in SCALAR:
        return None
    parts = [polynomial(a, memo) for a in e.args]
    if any(p is None for p in parts):
        return None
    names = {v for v, _ in parts if v is not None}
    if len(names) > 1:
        return None
    var = names.pop() if names else None
    if e.op == "-" and len(parts) == 1:
        return var, {k: -c for k, c in parts[0][1].items()}
    a, b = parts[0][1], parts[1][1]
    out: dict = {}
    if e.op in ("+", "-"):
        sign = 1 if e.op == "+" else -1
        for k, c in a.items():
            out[k] = out.get(k, 0) + c
        for k, c in b.items():
            out[k] = out.get(k, 0) + sign * c
    else:
        for i, c in a.items():
            for j, d in b.items():
                out[i + j] = out.get(i + j, 0) + c * d
    return var, {k: c for k, c in out.items() if c != 0}


def _const(c) -> Const:
    return Const(int(c) if float(c).is_integer() else c)


def _mul(a: Expr, b: Expr) -> Expr:
    if isinstance(a, Const) and a.value == 1:
        return b
    if isinstance(b, Const) and b.value == 1:
        return a
    return Op("*", [a, b])


def _add(a: Optional[Expr], b: Optional[Expr]) -> Optional[Expr]:
    if a is None:
        return b
    if b is None:
        return a
    return Op("+", [a, b])


def estrin(var: str, coeffs: dict) -> Expr:
    """sum coeffs[i] var^i in Estrin's form."""
    d = max(coeffs)
    x = Var(var)
    c = [coeffs.get(i, 0) for i in range(d + 1)]
    level = []
    for i in range(0, d + 1, 2):
        lo = _const(c[i]) if c[i] else None
        hi = _mul(_const(c[i + 1]), x) if i + 1 <= d and c[i + 1] else None
        level.append(_add(lo, hi))
    power = Op("*", [x, x])
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            hi = level[i + 1] if i + 1 < len(level) else None
            nxt.append(_add(level[i], _mul(power, hi) if hi is not None else None))
        level = nxt
        power = Op("*", [power, power])
    return level[0] if level[0] is not None else Const(0)


def _factors(e: Expr, out: list) -> list:
    if isinstance(e, Op) and e.op == "*":
        for a in e.args:
            _factors(a, out)
    else:
        out.append(e)
    return out


def _chain_length(e: Expr) -> int:
    """Number of factors of the product chain rooted at e."""
    return len(_factors(e, []))


def balance_product(e: Expr) -> Expr:
    """The product e regrouped so that its depth is least."""
    heap = [(depth(f), i, f) for i, f in enumerate(_factors(e, []))]
    heapq.heapify(heap)
    k = len(heap)
    while len(heap) > 1:
        da, _, a = heapq.heappop(heap)
        db, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (max(da, db) + 1, k, Op("*", [a, b])))
        k += 1
    return heap[0][2]


def targets(expr: Expr) -> list:
    """(path, replacement) of the maximal scalar subexpressions whose depth the rule lowers. The step
    of a rotation (<< x k) is never entered, as for the other rules."""
    out, queue = [], deque([([], expr, None)])
    pmemo, dmemo = {}, {}
    while queue:
        path, node, parent_op = queue.popleft()
        if not isinstance(node, Op):
            continue
        if node.op in SCALAR:
            poly = polynomial(node, pmemo)
            if poly and poly[0] is not None and poly[1] and max(poly[1]) >= 2:
                new = estrin(*poly)
                if depth(new) < depth(node, dmemo):
                    out.append((path, new))
                    continue
        # A product chain is regrouped from its root: that covers its sub-chains.
        if node.op == "*" and parent_op != "*" and _chain_length(node) > 2:
            new = balance_product(node)
            if depth(new) < depth(node, dmemo):
                out.append((path, new))
                continue
        if node.op == "<<":
            queue.append((path + [0], node.args[0], node.op))
            continue
        for i, a in enumerate(node.args):
            queue.append((path + [i], a, node.op))
    return out


def _replace(node: Expr, path: list, new: Expr) -> Expr:
    if not path:
        return new
    i = path[0]
    return Op(node.op, [(_replace(a, path[1:], new) if k == i else a) for k, a in enumerate(node.args)])


def reduce_depth(expr: Expr) -> Optional[Expr]:
    """expr with every target rewritten; None if there is none. The targets are disjoint subtrees, so
    replacing one leaves the paths of the others valid."""
    found = targets(expr)
    if not found:
        return None
    for path, new in found:
        expr = _replace(expr, path, new)
    return expr
