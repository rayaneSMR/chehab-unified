#!/bin/bash
#SBATCH -p compute
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J budget-finals
#SBATCH -o logs/budget_finals.%j.log
#SBATCH -e logs/budget_finals.%j.err

# Do the programs the budget policies say fit their budget really fit it?
#
# "Within budget" in the budget grid is decided by the peak-memory estimator. This job
#   1. evaluates A and D on the 69 benchmarks over the budget grid (RL/fhe_rl/eval_budget_grid.py),
#      recording each final program;
#   2. builds and runs, $RUNS times each, every distinct final program that the estimator puts within
#      a budget below the start (r < 1), with scripts/measure_expression_memory.py (Lattigo, GOGC=1);
#   3. compares the largest measured peak RAM with the budget.
#
#   sbatch --export=ALL,A=19975856,D=19975921 scripts/validate_budget_finals.sbatch
#
# Results: RL/eval/budget_finals_<A>_<D>/ (grid.csv, finals.txt, predictions.csv, measurements.csv,
# check.csv), the summary at the end of the log.
# Run `cd benchmarks/memory_costs && go mod download` once on a login node first.

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
command -v go >/dev/null || { echo "go not found" >&2; exit 1; }
export PYTHONUNBUFFERED=1

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"
export GOFLAGS=-mod=mod
export GOCACHE="$PROJ_ROOT/.gocache"
export FHE_RL_EXTRA_RULES=rules_depth.txt FHE_RL_EXEC_COST=compiled

A=${A:?job id of run A}; D=${D:?job id of run D}; RUNS=${RUNS:-3}
OUT="$PROJ_ROOT/RL/eval/budget_finals_${A}_${D}"
mkdir -p "$OUT"
echo "budget finals: A=$A D=$D | runs $RUNS | node ${SLURMD_NODENAME:-$HOSTNAME} | commit $(git -C "$PROJ_ROOT" rev-parse --short HEAD) | $(date)"

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build "$PROJ_ROOT/build" --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

# 1. the grid, with the final programs
if [ ! -s "$OUT/grid.csv" ]; then
  ( cd "$PROJ_ROOT/RL" && python -u -m fhe_rl.eval_budget_grid \
      --models "A=model_${A}_none_film_a_gnn.zip" "D=model_${D}_feasibility_first_film_a_gnn.zip" \
      --dataset ./fhe_rl/datasets/benchmarks.txt \
      --payoff ./fhe_rl/datasets/payoff/bench.csv \
      --out "$OUT/grid.csv" )
fi

# 2. the distinct final programs within a budget below the start, named f<k>
python - "$OUT" <<'EOF'
import csv, sys
out = sys.argv[1]
names, rows = {}, []
for r in csv.DictReader(open(f"{out}/grid.csv")):
    if r["ratio"] == "none" or float(r["ratio"]) >= 1 or r["within"] != "True" or not r["final"]:
        continue
    k = names.setdefault(r["final"], f"f{len(names)}")
    rows.append({"model": r["model"], "program": r["program"], "ratio": r["ratio"], "budget": r["budget"],
                 "estimate": r["m"], "final": k})
with open(f"{out}/finals.txt", "w") as f:
    for e, k in names.items():
        f.write(f"{e}:{k}\n")
with open(f"{out}/cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} cases within a budget below the start, {len(names)} distinct final programs")
EOF

cd "$PROJ_ROOT"
python -u scripts/measure_expression_memory.py "$OUT/finals.txt" --out "$OUT" --runs "$RUNS"

# 3. measured peak against the budget
python - "$OUT" <<'EOF'
import csv, sys, collections
out = sys.argv[1]
peak = collections.defaultdict(float)
for r in csv.DictReader(open(f"{out}/measurements.csv")):
    if r["peak_ram_MB"] not in ("", "NA"):
        peak[r["name"]] = max(peak[r["name"]], float(r["peak_ram_MB"]))
rows = []
for r in csv.DictReader(open(f"{out}/cases.csv")):
    m = peak.get(r["final"])
    r["measured"] = m if m is not None else ""
    r["fits"] = "" if m is None else m <= float(r["budget"])
    r["measured_over_estimate"] = "" if m is None else round(m / float(r["estimate"]), 3)
    rows.append(r)
with open(f"{out}/check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"\n{'model':5} {'r':>5} {'cases':>6} {'measured':>9} {'fit':>5} {'worst measured/budget':>22} {'median measured/estimate':>25}")
g = collections.defaultdict(list)
for r in rows:
    g[(r["model"], r["ratio"])].append(r)
for (m, ra), v in sorted(g.items()):
    ok = [x for x in v if x["measured"] != ""]
    fit = sum(1 for x in ok if x["fits"])
    worst = max((float(x["measured"]) / float(x["budget"]) for x in ok), default=float("nan"))
    me = sorted(float(x["measured_over_estimate"]) for x in ok)
    med = me[len(me) // 2] if me else float("nan")
    print(f"{m:5} {ra:>5} {len(v):6d} {len(ok):9d} {fit:5d} {worst:22.3f} {med:25.3f}")
EOF
echo "done $(date)"
