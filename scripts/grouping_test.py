"""Is the least-depth grouping of reduce-depth also the one of least memory and least C_exec?

reduce-depth (RL/pytrs/depth.py) rewrites every long scalar product into the grouping of least depth
(tree-height reduction) and every one-variable polynomial into Estrin's form. Least depth is a proxy:
memory and time are what the budgets care about. For each program the rule applies to, this script
compiles several groupings of the same subexpressions, all of the same value, and reports the peak
memory (the environment's estimator) and the compiled C_exec (fhe_rl.exec_cost) of each:

    orig          the program as it is
    rd            reduce-depth: least-depth products, Estrin polynomials
    pos           products paired by position, ignoring the depth of the factors; Estrin polynomials
    chunk2/3      products as chains of 2 or 3 consecutive factors, chains joined at least depth
    ps            least-depth products; polynomials by Paterson and Stockmeyer (1973): baby powers
                  x..x^(k-1), k = ceil(sqrt(d+1)), outer Horner in x^k (fewer ciphertext products)
    bsgs          least-depth products; baby powers as in ps, outer Estrin in x^k

Every rewritten subtree is checked against the original on random inputs.

    python3 scripts/grouping_test.py RL/fhe_rl/datasets/benchmarks.txt \
        RL/fhe_rl/datasets/dnn_benchmarks_scaled.txt --only horner --out grouping_test.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts")]

from depth import (_add, _const, _factors, _mul, _replace, balance_product, depth,  # noqa: E402
                   estrin, polynomial, targets)
from expr import Const, Op, Var  # noqa: E402
from parser import parse_sexpr  # noqa: E402
from serializer import expr_to_str  # noqa: E402


# ── groupings of a product ──────────────────────────────────────────────────

def _join_least_depth(parts):
    """Least-depth product of the given subtrees (the two shallowest first)."""
    return balance_product(_chain(parts)) if len(parts) > 1 else parts[0]


def _chain(parts):
    e = parts[0]
    for p in parts[1:]:
        e = Op("*", [e, p])
    return e


def by_position(node):
    level = _factors(node, [])
    while len(level) > 1:
        level = [Op("*", [level[i], level[i + 1]]) if i + 1 < len(level) else level[i]
                 for i in range(0, len(level), 2)]
    return level[0]


def chunked(k):
    def f(node):
        fs = _factors(node, [])
        return _join_least_depth([_chain(fs[i:i + k]) for i in range(0, len(fs), k)])
    return f


# ── evaluations of a polynomial ─────────────────────────────────────────────

def _power(x, i, memo):
    """x^i of least depth (x^(2^j) by squaring, times the rest)."""
    if i in memo:
        return memo[i]
    if i == 1:
        out = x
    else:
        h = 1 << (i.bit_length() - 1)
        out = Op("*", [_power(x, h // 2, memo), _power(x, h // 2, memo)]) if h == i else \
            Op("*", [_power(x, h, memo), _power(x, i - h, memo)])
    memo[i] = out
    return out


def _baby(var, coeffs, k):
    """The blocks q_j(x) = sum_{i<k} c_{jk+i} x^i, from the baby powers."""
    x, memo = Var(var), {}
    d = max(coeffs)
    blocks = []
    for j in range(d // k + 1):
        q = None
        for i in range(k):
            c = coeffs.get(j * k + i, 0)
            if c:
                q = _add(q, _const(c) if i == 0 else _mul(_const(c), _power(x, i, memo)))
        blocks.append(q if q is not None else Const(0))
    return x, memo, blocks


def paterson_stockmeyer(var, coeffs):
    d = max(coeffs)
    k = max(2, math.ceil(math.sqrt(d + 1)))
    x, memo, blocks = _baby(var, coeffs, k)
    y = _power(x, k, memo)
    out = blocks[-1]
    for q in reversed(blocks[:-1]):  # outer Horner in y = x^k
        out = _add(q, _mul(y, out))
    return out


def bsgs_estrin(var, coeffs):
    d = max(coeffs)
    k = max(2, math.ceil(math.sqrt(d + 1)))
    x, memo, level = _baby(var, coeffs, k)
    power = _power(x, k, memo)
    while len(level) > 1:  # outer Estrin in y = x^k
        level = [_add(level[i], _mul(power, level[i + 1])) if i + 1 < len(level) else level[i]
                 for i in range(0, len(level), 2)]
        power = Op("*", [power, power])
    return level[0]


VARIANTS = {
    "rd": (balance_product, estrin),
    "pos": (by_position, estrin),
    "chunk2": (chunked(2), estrin),
    "chunk3": (chunked(3), estrin),
    "ps": (balance_product, paterson_stockmeyer),
    "bsgs": (balance_product, bsgs_estrin),
}


def variant(expr, product_fn, poly_fn):
    """expr with every reduce-depth target rewritten by the given functions."""
    for path, _ in targets(expr):
        node = expr
        for i in path:
            node = node.args[i]
        poly = polynomial(node)
        if poly and poly[0] is not None and poly[1] and max(poly[1]) >= 2:
            new = poly_fn(*poly)
        else:
            new = product_fn(node)
        check(node, new)
        expr = _replace(expr, path, new)
    return expr


# ── value check ─────────────────────────────────────────────────────────────

def _eval(e, env):
    if isinstance(e, Const):
        return float(e.value)
    if isinstance(e, Var):
        return env.setdefault(e.name, random.uniform(-1.2, 1.2))
    a = [_eval(x, env) for x in e.args]
    if e.op == "+":
        return a[0] + a[1]
    if e.op == "*":
        return a[0] * a[1]
    if e.op == "-":
        return -a[0] if len(a) == 1 else a[0] - a[1]
    raise ValueError(f"not a scalar operator: {e.op}")


def check(old, new, trials=5):
    for _ in range(trials):
        env = {}
        u, v = _eval(old, env), _eval(new, env)
        if abs(u - v) > 1e-6 * max(1.0, abs(u)):
            raise AssertionError(f"value changed: {u} vs {v}")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--only", default="", help="for datasets after the first: keep names containing it")
    ap.add_argument("--out", default="grouping_test.csv")
    args = ap.parse_args()

    from fhe_rl.compiled_memory import CompileError, make_memory_estimator
    from measure_expression_memory import read_dataset

    rows = []
    for n, ds in enumerate(args.datasets):
        for i, name, e in read_dataset(Path(ds), None, 0):
            if n == 0:
                name = f"expr_{len(rows)}" if not name or name.startswith(Path(ds).stem) else name
                rows.append((name, e))
            elif args.only in name:
                rows.append((name, e))
    # the benchmarks are named expr_<i> by their order, as in the budget grid
    est = make_memory_estimator()
    est.with_exec = True
    fields = ["program", "variant", "depth", "mem_mb", "c_exec", "bootstrap", "Q"]
    out = []
    for name, text in rows:
        expr = parse_sexpr(text)
        if not targets(expr):
            continue
        cands = {"orig": expr}
        for v, (pf, qf) in VARIANTS.items():
            cands[v] = variant(expr, pf, qf)
        seen = {}
        for v, e in cands.items():
            s = expr_to_str(e)
            try:
                d = seen.get(s) or est.details(s)
            except CompileError as err:
                print(f"{name} {v}: does not compile ({err})", flush=True)
                continue
            seen[s] = d
            out.append({"program": name, "variant": v, "depth": depth(e), "mem_mb": round(d["total"], 2),
                        "c_exec": round(d["exec"], 1), "bootstrap": d["bootstrap"], "Q": d["Q"]})
            print(name, v, out[-1]["depth"], out[-1]["mem_mb"], out[-1]["c_exec"], flush=True)
    est.close()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print("wrote", args.out, len(out), "rows")


if __name__ == "__main__":
    main()
