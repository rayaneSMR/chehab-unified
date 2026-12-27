"""Collects real execution times from run logs that already exist.   python3 h0_collect_times.py ROOT OUT.csv
Reads every run_*.log under ROOT (written by scripts/measure_expression_gpu_memory.py) and the program.json beside it."""
import csv, json, re, sys, collections
from pathlib import Path
root, out = Path(sys.argv[1]), sys.argv[2]; n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["folder", "run", "repetitions", "circuit_ms", "keys_ms", "log_n", "q", "p", "operations", "kinds", "rotation_keys"])
    for log in sorted(root.glob("**/run_*.log")):
        t = log.read_text(errors="replace"); a = re.search(r"circuit_execution_time_\(ms\):\s*([0-9.eE+-]+)", t); k = re.search(r"galois_keys_generation_time_\(ms\):\s*([0-9.eE+-]+)", t); r = re.search(r'"repetitions":(\d+)', t)
        if not a: continue
        j = next((x for x in (log.parent / "program.json", *log.parent.glob("*.json")) if x.exists()), None); p = json.loads(j.read_text()) if j else None
        c = collections.Counter(x["op"] for x in p["terms"] if x["role"] == "op") if p and "terms" in p else {}
        w.writerow([log.parent.relative_to(root), log.stem.split("_")[-1], r[1] if r else 1, a[1], k[1] if k else "", *([p["params"]["log_n"], len(p["params"]["log_q"]), len(p["params"]["log_p"])] if c else ["", "", ""]), sum(c.values()), json.dumps(dict(c)), len(p["rotation_steps"]) if c else ""]); n += 1
print(n, "timed runs written to", out)
