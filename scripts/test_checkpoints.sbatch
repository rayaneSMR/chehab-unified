#!/bin/bash
#SBATCH -p compute
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -J test-saved
#SBATCH -o test_checkpoints.%j.log
#SBATCH -e test_checkpoints.%j.log

# Tests the saved models of trainings that are still running (scripts/test_checkpoints.py). No training, and they are only read.
#
#   JOBS="20123075 20123076" sbatch scripts/test_checkpoints.sbatch
#   STEP=last ...       the last checkpoint of each (default: the last one that all have reached)
#   STEP=1000000 ...    the last one before this number of actions
#   PROGRAMS=unseen_a   other programs (the simple methods have no result there)
#   GPU=1 ...           also writes the final programs with their plans; then, to measure them on a real GPU:
#                       PROGRAMS=logs/test_checkpoints.JOB/gpu sbatch -t 06:00:00 scripts/run_gpu_plans.sbatch

set -eo pipefail
PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
[ -n "$JOBS" ] || { echo "give the trainings: JOBS=\"20123075 20123076\""; exit 1; }
source scripts/agent_env.sh
FOLDERS=(); for j in $JOBS; do FOLDERS+=("logs/small_agent.$j"); done
python3 -u scripts/test_checkpoints.py "${FOLDERS[@]}" --step "${STEP:-auto}" --programs "${PROGRAMS:-all}" \
    ${GPU:+--gpu} --processes "${SLURM_CPUS_PER_TASK:-8}" --out "$PROJ_ROOT/logs/test_checkpoints.${SLURM_JOB_ID:-local}"
echo "done $(date)"
