#!/bin/bash
#SBATCH -p compute
#SBATCH --mem 64GB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 7-00:00:00
#SBATCH -o logs/output.budget_multiplier.%j.txt
#SBATCH -e logs/error.budget_multiplier.%j.txt
#SBATCH -J budget-mult
#SBATCH --signal=B:TERM@300

# One run of the comparison of the memory budget's multiplier (RL/MEMORY_BUDGETS.md section 10):
#   ALGO=lagrangian_pid          A: one PID lambda for every budget (the current method)
#   ALGO=lagrangian_conditioned  B: lambda(r) in the reward
#   ALGO=ppo_lagrangian          C: lambda(r) and a cost critic
#   ALGO=ppo METHOD=feasibility_first  D: no multiplier, Deb's feasibility rules as a shaped reward
#                                      (RL/MEMORY_BUDGETS.md section 8.7)
# Everything else is the same for the three: memory budgets r log-uniform in the default range
# (env_unified.DEFAULT_MEM_BUDGET_RATIOS), a quarter unconstrained, --method none (no penalty in the
# environment: the multiplier is the only constraint mechanism), the same policy, data and length.
#
#   for a in lagrangian_pid lagrangian_conditioned ppo_lagrangian; do
#     sbatch --export=ALL,ALGO=$a scripts/train_budget_multiplier.sbatch; done
#
# Arguments after the script's name go to the training. For the range of budgets measured with
# reduce-depth (RL/MEMORY_BUDGETS.md section 4) and the programs in random order (section 8.9):
#   sbatch --export=... scripts/train_budget_multiplier.sbatch --budget_ratios 0.357,1.000 --program_order random
#
# The final model is RL/model_<job>_none_film_a_gnn.zip; then scripts/e2e_budget_methods.sbatch
# (encrypted runs) or scripts/compare_budget_multipliers.sbatch (estimates only).

set +u
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
set -u
export PYTHONUNBUFFERED=1

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$PROJ_ROOT/logs"
cd "$PROJ_ROOT/RL"
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"

ALGO=${ALGO:?set ALGO to lagrangian_pid, lagrangian_conditioned, ppo_lagrangian or ppo}
METHOD=${METHOD:-none}
TIMESTEPS=${TIMESTEPS:-1500000}
NUM_ENVS=${NUM_ENVS:-8}
EVAL_FREQ=${EVAL_FREQ:-300000}
SEED=${SEED:-42}

echo "budget multiplier: $ALGO | seed $SEED | $TIMESTEPS steps | $NUM_ENVS envs | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"

# Memory sampler: every 30 s, the job's largest processes (RSS in KB, age, command), to find what
# grows if the job is killed for memory.
MEMLOG="$PROJ_ROOT/logs/mem_budget_multiplier_${ALGO}_${SLURM_JOB_ID:-local}.txt"
( while true; do
    echo "== $(date +%T) total_kb=$(ps -u "$USER" -o rss= | awk '{s+=$1} END {print s}')"
    ps -u "$USER" -o rss=,etime=,args= --sort=-rss | head -6 | cut -c1-200
    sleep 30
  done ) > "$MEMLOG" 2>&1 &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

stdbuf -oL -eL python -u -m fhe_rl \
    --framework unified train \
    --dataset ./fhe_rl/datasets/final_llm_dataset.txt \
    --constraint mem \
    --unconstrained_share 0.25 \
    --timesteps "$TIMESTEPS" \
    --eval_freq "$EVAL_FREQ" \
    --num_envs "$NUM_ENVS" \
    --method "$METHOD" \
    --algo "$ALGO" \
    --budget_encoding film \
    --policy_variant film_a \
    --embedder gnn \
    --fresh_start \
    --seed "$SEED" \
    "$@" \
    > "$PROJ_ROOT/logs/train_budget_multiplier_${ALGO}_${SLURM_JOB_ID:-local}.log" 2>&1
echo "done $(date): RL/model_${SLURM_JOB_ID:-jobid}_${METHOD}_film_a_gnn.zip"
