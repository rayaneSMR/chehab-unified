"""The programs that all the agents train on: final_llm_dataset.txt and small generated networks (10% of the total by default).

Why networks: no program of final_llm_dataset.txt contains a rotation, so an agent trained on it alone hardly ever meets a rotation key.
What is generated is small (at most 16 values and 4,000 characters) and never one of the networks of the tests: the same operations
with other weights are refused too. Weights are random integers, as in make_agent_networks.py: only the structure matters here.

Removed from final_llm_dataset.txt: duplicates, the 69 programs of benchmarks.txt (5 of them are in it) and those of the tests.
The list depends only on its arguments, not on the seed of a training: every agent gets the same one, in its own order.

    python scripts/training_programs.py          prints a summary and one network of each kind"""
import contextlib
import hashlib
import io
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "RL/fhe_rl/datasets"
LONGEST = 4_000                     # characters: what both agents can read (their limit is 10,000)


# ------------------------------------------------------------------------------------------------ small networks

def vector(name: str, n: int) -> str:
    return "(Vec " + " ".join(f"{name}{i}" for i in range(n)) + ")"


def weights(rng, n: int) -> str:
    return "(Vec " + " ".join(str(rng.randint(2, 9)) for _ in range(n)) + ")"


def rotate(x: str, step: int) -> str:
    return x if step == 0 else f"(<< {x} {step})"


def times(a: str, b: str) -> str:
    return f"(VecMul {a} {b})"


def total(terms) -> str:
    """A balanced sum."""
    terms = list(terms)
    while len(terms) > 1:
        terms = [f"(VecAdd {a} {b})" for a, b in zip(terms[::2], terms[1::2])] + (terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def activation(x: str, squares: int) -> str:
    for _ in range(squares):
        x = times(x, x)
    return x


def diagonals(x: str, n: int, steps, rng) -> str:
    """A matrix with these non-empty diagonals, times x (Halevi and Shoup)."""
    return total(times(weights(rng, n), rotate(x, s)) for s in steps)


def dense(rng) -> str:
    """One or two fully connected layers."""
    n, layers = rng.choice([(4, 1), (4, 2), (8, 1), (8, 1), (8, 2)])
    x = vector("x", n)
    for layer in range(layers):
        x = activation(diagonals(x, n, range(n), rng), rng.randint(0, 1) if layer < layers - 1 else rng.randint(0, 2))
    return x


def sparse(rng) -> str:
    """A matrix with some diagonals only, on one or two encrypted vectors."""
    n = rng.choice([8, 16])
    steps = sorted(rng.sample(range(n), rng.randint(3, 7)))
    return activation(total(diagonals(vector(f"x{k}_", n), n, steps, rng) for k in range(rng.choice([1, 1, 2]))), rng.randint(0, 2))


def convolution(rng) -> str:
    """A filter of 2 x 2, 2 x 3 or 3 x 3 on an image of width 4 or 5, one or two channels."""
    n, width, high, wide = 16, rng.choice([4, 5]), rng.choice([2, 3]), rng.choice([2, 3])
    steps = [a * width + b for a in range(high) for b in range(wide)]
    return activation(total(diagonals(vector(f"c{k}_", n), n, steps, rng) for k in range(rng.choice([1, 1, 2]))), rng.randint(0, 1))


def inner_product(rng) -> str:
    """x.y or weights.x, then the sum of the slots by rotations: 4, 2, 1."""
    n = rng.choice([4, 8])
    outputs = []
    for k in range(rng.randint(1, 3)):
        x = times(vector(f"x{k}_", n), vector(f"y{k}_", n) if rng.random() < 0.5 else weights(rng, n))
        step = n // 2
        while step:
            x, step = f"(VecAdd {x} {rotate(x, step)})", step // 2
        outputs.append(x)
    return activation(total(outputs), rng.randint(0, 1))


def two_branches(rng) -> str:
    """Two branches that share rotations at different depths: the same key is expensive in one and cheap in the other."""
    n = 8
    steps = rng.sample(range(1, n), rng.randint(4, 6))
    first = diagonals(vector("x", n), n, steps, rng)
    second = diagonals(activation(vector("y", n), rng.randint(1, 2)), n, rng.sample(steps, 3), rng)
    return f"(VecAdd {activation(first, rng.randint(0, 1))} {second})"


KINDS = (dense, sparse, convolution, inner_product, two_branches)


def structure(expr: str) -> str:
    """The program without the values of its weights."""
    return re.sub(r"\(Vec( \d+)+\)", "(Vec w)", expr)


def networks(count: int, tests: list, seed: int = 0) -> list:
    rng, found, refused = random.Random(seed), {}, {structure(e) for e in tests}
    while len(found) < count:
        expr = KINDS[len(found) % len(KINDS)](rng)
        if len(expr) <= LONGEST and structure(expr) not in refused:
            found.setdefault(expr, None)
    return list(found)


# ------------------------------------------------------------------------------------------------ the whole list

def from_dataset(tests: list, sample: int = 0) -> list:
    """The programs of final_llm_dataset.txt, read by the agent of before's own function (utils.load_expressions)."""
    from fhe_rl.utils import load_expressions
    lines = [x for x in (DATA / "final_llm_dataset.txt").read_text(encoding="utf8").splitlines() if x.strip()]
    if sample:
        lines = [lines[i] for i in sorted(random.Random(0).sample(range(len(lines)), sample))]
    benchmarks = [x.strip() for x in (DATA / "benchmarks.txt").read_text(encoding="utf8").splitlines() if x.strip()]
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):       # it prints every line it refuses
        file = Path(folder) / "programs.txt"
        file.write_text("\n".join(lines) + "\n", encoding="utf8")
        return load_expressions(str(file), [*benchmarks, *tests])


def training_programs(tests: list, share: float = 0.1, sample: int = 0) -> list:
    """``tests``: programs that must not be in it. ``share``: of the generated networks in the total. ``sample``: only this number of
    lines of the dataset, for a quick check."""
    if not 0 <= share < 1:
        raise ValueError(f"the share of the networks must be in [0, 1), not {share}")
    dataset = from_dataset(tests, sample)
    made = networks(round(len(dataset) * share / (1 - share)), tests)
    found = dataset + made
    print(f"training programs: {len(dataset):,} of final_llm_dataset.txt + {len(made):,} small networks = {len(found):,} "
          f"(list {hashlib.sha256(chr(10).join(found).encode()).hexdigest()[:12]})", flush=True)
    return found


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
    import train_agent_small
    train_agent_small.use_unified()
    every = training_programs([e for _, e in train_agent_small.programs("all")])
    for i, kind in enumerate(KINDS):
        print(f"\n{kind.__name__}: {[e for e in every if '<<' in e][i][:300]}")
