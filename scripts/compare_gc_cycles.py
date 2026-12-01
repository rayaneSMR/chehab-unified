"""Compare the GC cycles simulated by RL/fhe_rl/program_memory.py with the real ones.

For each network directory of the memory validation (scripts/measure_lattigo_memory.sbatch),
reads the export, the cost table (default: the one the estimator uses; --costs to override)
and the GODEBUG=gctrace=1 output of a run, and prints both lists of cycles, then the
bound on the peak heap over every GC phase (peak_bound) for the profiled speed and for machines
20% slower and 25% faster.

    python3 scripts/compare_gc_cycles.py RL/fhe_rl/datasets/memory_validation/resnet50_relu [--costs costs.jsonl]
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "RL" / "fhe_rl"))
from program_memory import MB, CostTable, allocation_trace, default_costs, load, peak_bound, ring_of, simulate_gc  # noqa: E402

GCTRACE = re.compile(r"^gc \d+ @([\d.]+)s .*?(\d+)->(\d+)->(\d+) MB, (\d+) MB goal.*?(\(forced\))?$")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+", help="network directories with <name>.json and gctrace.txt")
    parser.add_argument("--costs", help="cost table (default: the estimator's table for the parameters)")
    args = parser.parse_args()
    for d in map(Path, args.dirs):
        program = load(d / f"{d.name}.json")
        costs = CostTable.from_profile(args.costs, ring_of(program)) if args.costs else default_costs(program)
        log: list = []
        trace = allocation_trace(program, costs)
        peak, _ = simulate_gc(trace, costs.start_live, log=log)
        print(f"### {d.name}: {len(log)} simulated cycles, peak heap {peak / MB:.0f} MB"
              f" ({'with' if costs.seconds else 'without'} step timings)")
        for name, heap, marked, t, forced in log:
            print(f"  sim  @{t:8.1f}s {heap / MB:9.0f} -> {marked / MB:9.0f} MB {'forced' if forced else ''}")
        for speed in (0.8, 1.0, 1.25):
            bound, at = peak_bound(trace, costs.start_live, speed=speed)
            print(f"  bound over every GC phase, speed x{speed}: {bound / MB:.0f} MB (tooth from {at:.1f}s)")
        trace_file = d / "gctrace.txt"
        if trace_file.exists():
            real = [m.groups() for m in map(GCTRACE.match, open(trace_file)) if m]
            print(f"  {len(real)} real cycles, max heap {max(int(r[2]) for r in real)} MB")
            for t, start, end, live, goal, forced in real:
                print(f"  real @{float(t):8.1f}s {int(start):9d} -> {int(live):9d} MB (goal {goal}) {forced or ''}")


if __name__ == "__main__":
    main()
