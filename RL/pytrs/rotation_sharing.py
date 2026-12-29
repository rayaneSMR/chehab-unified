"""Rewrites that share the rotations of a matrix-vector product.

The plain form of a layer is a sum with one term per non-zero diagonal d of its matrix,

    rot(x, d1) * w1 + rot(x, d2) * w2 + ...          ((VecAdd (VecMul (<< x d1) w1) ...))

that is one rotation per distance d. The elementary rules, each true for all values:

    take_out(b)    rot(x, a + b) * w         ->  rot(rot(x, a) * rot(w, -b), b)
    merge          rot(A, b) + rot(B, b)     ->  rot(A + B, b)
    compose        rot(rot(A, a), b)         ->  rot(A, a + b)
    merge_weights  (x * w1) * w2             ->  x * (w1 * w2)

w is a weight (a plaintext): rot(w, -b) and w1 * w2 are computed when compiling and cost nothing at run
time. merge_weights saves one level.

One take_out alone removes no rotation: it pays only once enough terms have followed. `share(b)` is the
composite action: it takes b out of every term whose remaining rotation another term already uses, and
merges. Its candidates are the distances present in the sum, so that it has no constant of its own.
"""
from __future__ import annotations

from collections import defaultdict

from expr import Const, Expr, Op


def rot(e: Expr, k: int) -> Expr:
    return e if k == 0 else Op("<<", [e, Const(k)])


def split_rotation(e: Expr) -> tuple[Expr, int]:
    """(argument, distance) of nested rotations (compose)."""
    k = 0
    while isinstance(e, Op) and e.op == "<<":
        k += e.args[1].value
        e = e.args[0]
    return e, k


def add_all(terms: list[Expr]) -> Expr:
    """Their sum, as a balanced tree."""
    while len(terms) > 1:
        terms = [Op("VecAdd", terms[i:i + 2]) if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


def summands(e: Expr) -> list[Expr]:
    out, todo = [], [e]
    while todo:
        e = todo.pop()
        if isinstance(e, Op) and e.op == "VecAdd":
            todo.extend(reversed(e.args))
        else:
            out.append(e)
    return out


def take_out(term: Expr, b: int) -> Expr:
    """rot(x, d) * w  ->  rot(rot(x, d - b) * rot(w, -b), b)."""
    x, d = split_rotation(term.args[0])
    w, k = split_rotation(term.args[1])
    return rot(Op("VecMul", [rot(x, d - b), rot(w, k - b)]), b)


def merge(e: Expr) -> Expr:
    """The terms of a sum that end with the same rotation, added before it."""
    groups = defaultdict(list)
    for term in summands(e):
        inner, b = split_rotation(term)
        groups[b].extend(summands(inner))
    return add_all([rot(add_all(terms), b) for b, terms in groups.items()])


def moved(distances: set[int], b: int) -> set[int]:
    """The distances d that share(b) takes b out of: those with d - b among the distances left."""
    out: set[int] = set()
    left = set(distances) | {0}
    for d in sorted(distances):
        if d - b in left and d != d - b:
            out.add(d)
            left.discard(d)
    return out


def inner_distances(e: Expr) -> set[int]:
    """The rotations of the input of a layer: d of every rot(x, d) * w of the sum."""
    return {split_rotation(t.args[0])[1] for group in summands(e) for t in summands(split_rotation(group)[0])}


def share(e: Expr, b: int) -> Expr:
    """The action share(b) on a whole layer."""
    move = moved(inner_distances(e) - {0}, b)
    out = []
    for group in summands(e):
        inner, g = split_rotation(group)
        for t in summands(inner):
            out.append(rot(take_out(t, b) if split_rotation(t.args[0])[1] in move else t, g))
    return merge(add_all(out))


def merge_weights(e: Expr, is_weight) -> Expr:
    """A layer followed by products by weights, sums and rotations, as one plain form of depth 1: distribute
    the products and the rotations over the sums, compose the rotations, and merge the weights."""
    def terms(e):
        if isinstance(e, Op) and e.op == "VecAdd":
            return [t for a in e.args for t in terms(a)]
        if isinstance(e, Op) and e.op == "<<":
            return [(x, d + e.args[1].value, rot(w, e.args[1].value) if w is not None else None) for x, d, w in terms(e.args[0])]
        if isinstance(e, Op) and e.op == "VecMul" and is_weight(e.args[1]):
            return [(x, d, e.args[1] if w is None else Op("VecMul", [w, e.args[1]])) for x, d, w in terms(e.args[0])]
        return [(e, 0, None)]
    same = defaultdict(list)
    for x, d, w in terms(e):
        if w is None:
            raise ValueError("a term is multiplied by no weight")
        same[x, d].append(w)
    return add_all([Op("VecMul", [rot(x, d), add_all(ws)]) for (x, d), ws in same.items()])


def fold(e: Expr, block: int, low: int) -> Expr:
    """Folding (the hybrid method of Juvekar et al. 2018, Gazelle): for a layer whose outputs are read only on
    the slots [0, block), a diagonal d = d' + j block, low <= d' < low + block, is computed on the free slots
    [j block, (j + 1) block) by the rotation d', and the 2^k blocks are then added up by k rotations:

        S_0 + rot(S_1, block) + rot(S_2, 2 block) + ...   ->   T + rot(T, block), T = S_0 + S_1 + ..., repeated

    S_j being zero outside block j. The other slots of the result hold partial sums that no layer reads."""
    blocks: dict[int, list[Expr]] = defaultdict(list)
    for t in summands(e):
        d = split_rotation(t.args[0])[1]
        j = (d - low) // block
        blocks[j].append(split_rotation(take_out(t, j * block))[0])
    if min(blocks) < 0:
        raise ValueError("a diagonal is below low")
    same = defaultdict(list)
    for t in (t for ts in blocks.values() for t in ts):
        same[split_rotation(t.args[0])].append(t.args[1])
    total = add_all([Op("VecMul", [rot(x, d), add_all(ws)]) for (x, d), ws in same.items()])
    step = block
    for _ in range(max(blocks).bit_length()):
        total = Op("VecAdd", [total, rot(total, step)])
        step *= 2
    return total


def chain(distances: set[int], steps: set[int], own=frozenset()) -> dict[int, int] | None:
    """{d: the distance it is rotated from}: every rotation by d becomes one by a step of `steps` from another
    distance of the set or from 0 (rot(x, a + b) -> rot(rot(x, a), b), and for the sums rot(A, a + b) + rot(B, b)
    -> rot(rot(A, a) + B, b)). As many rotations as before, but one key per step. A step of `own` is taken from 0
    only. None if a distance is out of reach."""
    parent: dict[int, int] = {}
    reached, front = {0}, [0]
    while front:
        following = []
        for u in front:
            for s in sorted(steps if u else steps | own):
                if u + s in distances and u + s not in reached:
                    parent[u + s] = u
                    reached.add(u + s)
                    following.append(u + s)
        front = following
    return parent if distances <= reached else None
