#!/bin/bash
#SBATCH -p condo
#SBATCH -q c2
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -J budget-grid
#SBATCH -o logs/budget_grid.%j.log
#SBATCH -e logs/budget_grid.%j.err

# Comparison of the methods of scripts/train_budget_multiplier.sbatch over their seeds, on the 69 programs
# of benchmarks.txt (43 CHEHAB benchmarks and 26 random programs), for 8 budgets r = 0.357 ... 1.116 (evenly spaced in log r) and unconstrained
# (RL/fhe_rl/compare_budget_methods.py: what is measured, and the rule that names the better method).
#
#   sbatch --export=ALL,A=<job>:<job>:<job>,D=<job>:<job>:<job> scripts/compare_budget_multipliers.sbatch
#
# A, B, C, D: the jobs of each method, one per seed, separated by ":" (a comma would end the variable in
# --export). At least one method; the others are left out.
#   STEP=auto     the final models, or while a training runs the checkpoints of the last step all reached
#   STEP=<n>      the checkpoints at training step n
#   RANGE="lo hi" POINTS=<n>   other budgets
# The rules, C_exec and the visited-state rule must be those of the training: FHE_RL_EXTRA_RULES,
# FHE_RL_EXEC_COST and FHE_RL_NO_REVISIT, by default rules_depth.txt, compiled and 0.
# Results: RL/eval/budget_grid_<job of this comparison>/, the summary at the end of the log. OUT=<directory>
# of an interrupted comparison continues it.

set +u
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
# Go sizes Lattigo's bootstrapper for the programs that bootstrap (unified_memory.bootstrap_counts).
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
set -eu
export PYTHONUNBUFFERED=1 GOFLAGS=-mod=mod

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT/RL"
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"
export GOCACHE="$PROJ_ROOT/.gocache"
export FHE_RL_EXTRA_RULES=${FHE_RL_EXTRA_RULES:-rules_depth.txt}
export FHE_RL_EXEC_COST=${FHE_RL_EXEC_COST:-compiled}
export FHE_RL_NO_REVISIT=${FHE_RL_NO_REVISIT:-0}
# One model per process: one thread each, so that they do not compete for the CPUs.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

METHODS=()
for m in A B C D; do
    if [ -n "${!m:-}" ]; then METHODS+=(--method "$m=${!m}"); fi
done
[ ${#METHODS[@]} -gt 0 ] || { echo "set A, B, C or D to the jobs of that method" >&2; exit 1; }
RANGE=${RANGE:-"0.357 1.116"}
OUT=${OUT:-eval/budget_grid_${SLURM_JOB_ID:-local}}

echo "budget grid: ${METHODS[*]} | commit $(git rev-parse --short HEAD) | $(date)"
python -u -m fhe_rl.compare_budget_methods "${METHODS[@]}" \
    --step "${STEP:-auto}" --range "${RANGE/ /,}" --points "${POINTS:-8}" \
    --dataset "${DATASET:-./fhe_rl/datasets/benchmarks.txt}" \
    --payoff "${PAYOFF:-./fhe_rl/datasets/payoff_depth/bench.csv}" \
    --workers "${SLURM_CPUS_PER_TASK:-6}" --out "$OUT"
echo "done $(date)"
