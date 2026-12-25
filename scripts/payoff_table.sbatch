#!/bin/bash
#SBATCH -p compute
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH -J payoff-table
#SBATCH -o payoff_table.%j.log
#SBATCH -e payoff_table.%j.err

# Payoff table (M_min, M_fast) of the training programs and of the CHEHAB benchmarks, for the memory
# budgets of the ε-constraint method (scripts/payoff_table.py). One worker per CPU, each with its
# own compiler server.
#
#   sbatch scripts/payoff_table.sbatch
#   SOURCES=500 WIDTH=4 sbatch scripts/payoff_table.sbatch
#   sbatch --export=ALL,FHE_RL_EXTRA_RULES=rules_depth.txt,FHE_RL_EXEC_COST=compiled,OUT=RL/fhe_rl/datasets/payoff_depth scripts/payoff_table.sbatch
#
# The actions and C_exec follow $FHE_RL_EXTRA_RULES and $FHE_RL_EXEC_COST, as in training.
# Results: $OUT/{train,bench}.csv (default RL/fhe_rl/datasets/payoff), then the training range of r
# by the rule of RL/MEMORY_BUDGETS.md section 4: r_min = 10th percentile of M_min / M0, r_max = 90th
# percentile of M_fast / M0.

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
# Go sizes Lattigo's bootstrapper for the programs that bootstrap (unified_memory.bootstrap_counts).
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
export GOFLAGS=-mod=mod

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export GOCACHE="$PROJ_ROOT/.gocache"

SOURCES=${SOURCES:-2000}
WIDTH=${WIDTH:-8}
OUT=${OUT:-RL/fhe_rl/datasets/payoff}
case "$OUT" in /*) ;; *) OUT="$PROJ_ROOT/$OUT" ;; esac
mkdir -p "$OUT"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"
echo "extra rules: ${FHE_RL_EXTRA_RULES:-none} | C_exec: ${FHE_RL_EXEC_COST:-tree} | out: $OUT"

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

python3 scripts/payoff_table.py RL/fhe_rl/datasets/benchmarks.txt --out "$OUT/bench.csv" --width "$WIDTH"
python3 scripts/payoff_table.py RL/fhe_rl/datasets/final_llm_dataset.txt --sources "$SOURCES" \
  --out "$OUT/train.csv" --width "$WIDTH"
python3 - "$OUT" <<'PY'
import csv, sys
import numpy as np
rows = [r for f in ("bench.csv", "train.csv") for r in csv.DictReader(open(f"{sys.argv[1]}/{f}"))
        if not r["error"] and r["mem_0"] and r["mem_small"] and r["mem_fast"]]
m0 = np.array([float(r["mem_0"]) for r in rows])
lo = np.array([float(r["mem_small"]) for r in rows]) / m0
hi = np.array([float(r["mem_fast"]) for r in rows]) / m0
r_min, r_max = np.percentile(lo, 10), np.percentile(hi, 90)
print(f"programs {len(rows)} | M_min/M0 p10 {r_min:.3f} median {np.median(lo):.3f} | "
      f"M_fast/M0 median {np.median(hi):.3f} p90 {r_max:.3f}")
print(f"training range of r: --budget_ratios {r_min:.3f},{r_max:.3f}")
rng = np.random.default_rng(0)
r = np.exp(rng.uniform(np.log(r_min), np.log(r_max), (200, len(rows))))
print(f"episodes in this range: infeasible {np.mean(r < lo):.1%} | binding "
      f"{np.mean((r >= lo) & (r < hi)):.1%} | not binding {np.mean(r >= hi):.1%}")
PY
echo "done $(date)"
