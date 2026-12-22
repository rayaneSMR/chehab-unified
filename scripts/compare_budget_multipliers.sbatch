#!/bin/bash
#SBATCH -p condo
#SBATCH -q c2
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -J budget-grid
#SBATCH -o logs/budget_grid.%j.log
#SBATCH -e logs/budget_grid.%j.err

# Evaluation of the three runs of scripts/train_budget_multiplier.sbatch on the 69 CHEHAB benchmarks,
# over the grid of budgets r = 0.75 ... 1.15 and unconstrained (RL/fhe_rl/eval_budget_grid.py).
#
#   sbatch --export=ALL,A=<job A>,B=<job B>,C=<job C> scripts/compare_budget_multipliers.sbatch
#
# D=<job D> adds the feasibility-first run (--method feasibility_first, RL/MEMORY_BUDGETS.md 8.7).
# Results: RL/eval/budget_grid_<A>_<B>_<C>[_<D>].csv, the summary at the end of the log.

set +u
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
set -u
export PYTHONUNBUFFERED=1

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT/RL"
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"
mkdir -p eval

A=${A:?job id of run A}; B=${B:?job id of run B}; C=${C:?job id of run C}; D=${D:-}
MODELS=("A=model_${A}_none_film_a_gnn.zip" "B=model_${B}_none_film_a_gnn.zip" "C=model_${C}_none_film_a_gnn.zip")
OUT="eval/budget_grid_${A}_${B}_${C}"
if [ -n "$D" ]; then MODELS+=("D=model_${D}_feasibility_first_film_a_gnn.zip"); OUT="${OUT}_${D}"; fi
echo "budget grid: ${MODELS[*]} | commit $(git rev-parse --short HEAD) | $(date)"
python -u -m fhe_rl.eval_budget_grid \
    --models "${MODELS[@]}" \
    --dataset ./fhe_rl/datasets/benchmarks.txt \
    --payoff ./fhe_rl/datasets/payoff/bench.csv \
    --out "${OUT}.csv"
