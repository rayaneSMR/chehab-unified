"""How fast does a processor compute with Lattigo, compared with the cost model of the memory plans on a CPU? The model takes one time from
an older processor (Xeon E5-2680 v4: ms_per_modmul in BACKENDS, RL/fhe_rl/memory_planner.py).

    python scripts/lattigo_speed.py make FILE                writes the parameters and the operations of the 14 test programs
    python3 scripts/lattigo_speed.py exports FILE DIR        one export per set of parameters, for benchmarks/memory_costs/oplatency
    python3 scripts/lattigo_speed.py report FILE DIR         after oplatency: measured against the model

The job scripts/measure_lattigo_speed.sbatch does the last two; they only need Python 3.8."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ("add", "mul_plain", "rescale", "rotate", "mul", "square")


def make(file: Path):
    sys.path[:0] = [str(ROOT / "RL"), str(ROOT / "RL" / "pytrs"), str(ROOT / "scripts")]
    import train_agent_small as T
    T.use_unified()
    from fhe_rl.compiled_memory import CompiledMemoryEstimator
    from fhe_rl.exec_cost import program_cost
    from fhe_rl.joint_dp import Work
    from fhe_rl.memory_planner import BACKENDS
    from fhe_rl.unified_memory import PROFILES, term_kind, term_levels
    speed, profile, sets = BACKENDS["lattigo"].ms_per_modmul, PROFILES["lattigo"](), {}
    estimator = CompiledMemoryEstimator("lattigo")
    parts = {"rotate": ("rotate",), "mul_cc": ("mul", "rescale"), "square": ("square", "rescale"), "mul_cp": ("mul_plain",), "rescale": ("rescale",)}
    for name, expr in T.programs("all"):
        program = estimator.program(expr)
        p = program["params"]
        key = f"n{p['log_n']}_q{len(p['log_q'])}_p{len(p['log_p'])}"
        work, n = Work(p["log_n"], len(p["log_p"]), len(p["log_q"]) - 1, 0).by_level, 1 << p["log_n"]
        one = sets.setdefault(key, dict(params=p, model_ms={op: [c * n * speed for c in work[op]] for op in OPS}, programs={}))
        ring = profile.ring(program)
        by_id, levels, found = {t["id"]: t for t in program["terms"]}, term_levels(program, ring, profile), Counter()
        for t in program["terms"]:
            if t["role"] == "op":
                level = min((levels[o] for o in t["operands"] if by_id[o]["type"] == "cipher"), default=ring.max_level)
                for op in parts.get(term_kind(t, by_id), ("add",)):
                    found[f"{op} {level}"] += 1
        total = sum(k * one["model_ms"][o.split()[0]][int(o.split()[1])] for o, k in found.items())
        model = program_cost(program) * n * speed
        if abs(total / model - 1) > 0.02:
            print(f"note: {name}: {total:.3f} ms from its operations, {model:.3f} ms from the cost model")
        one["programs"][name] = dict(operations=dict(found), model_ms=model)
    estimator.close()
    file.write_text(json.dumps(sets, indent=1) + "\n", encoding="utf-8")
    print({k: list(v["programs"]) for k, v in sets.items()})


def read_table(path: Path) -> dict:
    """{operation: {level: median ms}}."""
    found = {}
    for line in path.read_text().splitlines()[1:]:
        op, level, ms = line.split("\t")[:3]
        found.setdefault(op, {})[int(level)] = float(ms)
    return found


def report(sets: dict, folder: Path):
    factors = []
    for key, one in sets.items():
        path = folder / f"{key}.tsv"
        if not path.exists() or path.stat().st_size == 0:
            print(f"\n{key}: no result")
            continue
        table, top = read_table(path), len(one["params"]["log_q"]) - 1
        print(f"\n{key} | ring of 2^{one['params']['log_n']}, {top + 1} primes | ms at the top level (measured / model)")
        for op in OPS:
            level = max(l for l in table[op])
            model = one["model_ms"][op][level]
            print(f"  {op:10s} {table[op][level]:9.4f} / {model:9.4f}" + (f"   the model is {model / table[op][level]:5.2f} times slower" if model else ""))
        for name, program in one["programs"].items():
            ms = sum(k * table[o.split()[0]][int(o.split()[1])] for o, k in program["operations"].items())
            factors.append((name, ms, program["model_ms"]))
    if not factors:
        return
    print(f"\n{'computation of each program':28s} {'measured operations':>20s} {'cost model':>12s} {'model / measured':>17s}")
    for name, ms, model in factors:
        print(f"{name:28s} {ms:17.2f} ms {model:9.2f} ms {model / ms:17.2f}")
    ratios = [model / ms for _, ms, model in factors]
    print(f"\nRESULT  this processor is {statistics.median(ratios):.2f} times faster than the cost model (median of {len(ratios)} programs, from {min(ratios):.2f} to {max(ratios):.2f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["make"] and len(a) == 2:
        make(Path(a[1]))
    elif a[:1] in (["exports"], ["report"]) and len(a) == 3:
        content, where = json.loads(Path(a[1]).read_text(encoding="utf-8")), Path(a[2])
        if a[0] == "report":
            report(content, where)
        else:
            where.mkdir(parents=True, exist_ok=True)
            for name, one in content.items():
                (where / f"{name}.json").write_text(json.dumps(dict(params=one["params"])))
                print(name)
    else:
        sys.exit(__doc__)
