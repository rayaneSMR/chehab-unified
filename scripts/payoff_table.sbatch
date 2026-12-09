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
#
# Results: RL/fhe_rl/datasets/payoff/{train,bench}.csv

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
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/payoff"
mkdir -p "$OUT"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

python3 scripts/payoff_table.py RL/fhe_rl/datasets/benchmarks.txt --out "$OUT/bench.csv" --width "$WIDTH"
python3 scripts/payoff_table.py RL/fhe_rl/datasets/final_llm_dataset.txt --sources "$SOURCES" \
  --out "$OUT/train.csv" --width "$WIDTH"
echo "done $(date)"
