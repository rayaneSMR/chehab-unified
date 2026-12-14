"""Check the levels of a generated HEonGPU CKKS program without running it.

Replays the statements of the generated circuit (src/fheco/code_gen/gen_func_heongpu.cpp) and tracks
each ciphertext's depth (primes dropped) by HEonGPU's rules:

  - inputs, plaintext constants and bootstrap results start at the circuit's top, depth BOOT_LEVELS
    (to_circuit_level, regular_bootstrapping);
  - x op= y at the same level (*_inplace_aligned): x takes the larger depth of the two;
  - rescale_inplace and mod_switch_inplace drop one prime; HEonGPU refuses them on a ciphertext holding
    only Q0 ("Ciphertext modulus can not be rescaled!");
  - copies, rotations, relinearizations and negations keep the depth.

It reports the first statement that would make HEonGPU throw, with the history of that ciphertext, and
every rescale of a ciphertext that has not been multiplied since its last rescale (a product rescaled
twice consumes a level the program does not plan for).

    python3 scripts/check_heongpu_levels.py <net>/project/generated_fhe.cu
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict, deque

CT = r"(c\d+)"
RULES = [
    ("input", re.compile(r"heongpu::Ciphertext<SCHEME>& " + CT + r" = encryptedInputs\.at")),
    ("plain", re.compile(r"heongpu::Plaintext<SCHEME>& (p\d+) = constants\.emplace_back")),
    ("declare", re.compile(r"heongpu::Ciphertext<SCHEME> " + CT + r"\(context\);")),
    ("temp", re.compile(r"heongpu::Ciphertext<SCHEME> (temp_rot) = " + CT + ";")),
    ("bootstrap", re.compile(CT + r" = bootstrap\(ops, " + CT + r", relin_key\);")),
    ("copy", re.compile(CT + r" = " + CT + ";")),
    ("aligned", re.compile(r"(?P<op>\w+)_inplace_aligned\(ops, (?P<x>c\d+), (?P<y>\w+)\);")),
    # the same, as generated before 02f5241c (one lambda per statement)
    ("aligned", re.compile(r"at_same_level\(ops, (?P<x>c\d+), (?P<y>\w+), \[&\]\(auto& a, auto& b\) "
                           r"\{ ops\.(?P<op>\w+)_inplace\(a, b\); \}\);")),
    ("multiply", re.compile(r"ops\.multiply_inplace\(" + CT + r", (\w+)\);")),
    ("add", re.compile(r"ops\.(?:add|sub)_inplace\(" + CT + r", (\w+)\);")),
    ("drop", re.compile(r"ops\.(rescale|mod_switch)_inplace\(" + CT + r"\);")),
    ("keep", re.compile(r"ops\.(?:rotate_rows|relinearize|negate)_inplace\(" + CT)),
]


def main(path: str, history: int = 60) -> int:
    src = open(path).read()
    main_at = src.index("int main(")
    q_bits = [int(x) for x in re.search(r"q_bits = \{([^}]*)\}", src[main_at:])[1].split(",")]
    m = re.search(r"constexpr int BOOT_LEVELS = (\d+);", src)
    top = int(m[1]) if m else 0
    last = len(q_bits) - 1                  # depth at which only Q0 is left
    print(f"{len(q_bits)} primes, circuit top at depth {top}, so {last - top} levels per bootstrap")

    depth: dict[str, int] = {}
    multiplied = defaultdict(bool)          # multiplied since its last rescale
    hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=history))
    double_rescales, first_error, bootstraps, statements = [], None, 0, 0
    lowest = top
    boot_inputs = Counter()                 # depth of each bootstrap's input
    idle_boots = []                         # the first bootstraps of a ciphertext still at the top

    def note(name, lineno, text):
        hist[name].append((lineno, depth.get(name), text))

    for lineno, raw in enumerate(src[:main_at].splitlines(), 1):
        line = raw.strip()
        for kind, rx in RULES:
            mt = rx.match(line)
            if mt:
                break
        else:
            continue
        statements += 1
        if kind in ("input", "plain"):
            depth[mt[1]] = top
        elif kind == "declare":
            depth[mt[1]] = None
        elif kind == "temp":
            depth["temp_rot"] = depth.get(mt[2])
        elif kind == "bootstrap":
            bootstraps += 1
            boot_inputs[depth.get(mt[2])] += 1
            if depth.get(mt[2]) == top and len(idle_boots) < 3:   # bootstraps a ciphertext with every level left
                idle_boots.append((lineno, line, list(hist[mt[2]])[-12:]))
            depth[mt[1]] = top
            multiplied[mt[1]] = False
            hist[mt[1]].clear()
        elif kind == "copy":
            depth[mt[1]] = depth.get(mt[2])
            multiplied[mt[1]] = multiplied[mt[2]]
            hist[mt[1]] = deque(hist[mt[2]], maxlen=history)
        elif kind in ("aligned", "multiply", "add"):
            x, y = (mt["x"], mt["y"]) if kind == "aligned" else (mt[1], mt[2])
            op = mt["op"] if kind == "aligned" else kind
            dx, dy = depth.get(x), depth.get(y)
            line = f"{line}    [{x} at {dx}, {y} at {dy}]"
            if dx is None or dy is None:
                print(f"line {lineno}: operand without a level: {line}")
            else:
                depth[x] = max(dx, dy)
                if dy > dx and y.startswith("c"):   # the deeper operand's history is the one that matters
                    hist[x] = deque(hist[y], maxlen=history)
            if "multiply" in op:
                multiplied[x] = True
            elif multiplied.get(y):
                multiplied[x] = True
        elif kind == "drop":
            x = mt[2]
            d = depth.get(x)
            error_here = d is not None and d >= last and first_error is None
            if mt[1] == "rescale" and not multiplied[x]:
                double_rescales.append((lineno, line))
            if d is not None:
                depth[x] = d + 1
                lowest = max(lowest, d + 1)
            multiplied[x] = False
        name = mt["x"] if kind == "aligned" else mt[2] if kind == "drop" else mt[1]
        if name.startswith("c"):
            note(name, lineno, line)
        if kind == "drop" and error_here:
            first_error = (lineno, line, x, list(hist[x]))   # its history up to the error, frozen

    print(f"{statements} statements, {bootstraps} bootstraps, deepest depth reached {lowest} (Q0 only at {last})")
    if boot_inputs:
        print("depth of the bootstrap inputs (levels left unused):",
              ", ".join(f"{d} ({last - d}): {n}" if d is not None else f"unknown: {n}"
                        for d, n in sorted(boot_inputs.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))))
    for lineno, line, story in idle_boots:
        print(f"bootstrap of a ciphertext with every level left, line {lineno}: {line}")
        for ln, d, text in story:
            print(f"   line {ln:>7}  depth after {d}  {text}")
    print(f"rescales of a ciphertext not multiplied since its last rescale: {len(double_rescales)}")
    for lineno, line in double_rescales[:10]:
        print(f"   line {lineno}: {line}")
    if first_error is None:
        print("no rescale or mod_switch below Q0: the levels are consistent")
        return 0
    lineno, line, x, story = first_error
    print(f"\nFIRST ERROR, line {lineno}: {line}\n   {x} holds Q0 only; HEonGPU throws here. Its last statements:")
    for ln, d, text in story:
        print(f"   line {ln:>7}  depth after {d}  {text}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
