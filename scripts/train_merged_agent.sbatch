#!/bin/bash
#SBATCH -p compute
#SBATCH --mem 64GB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 28
#SBATCH -t 5-00:00:00
#SBATCH -o logs/output.merged_agent.%j.txt
#SBATCH -e logs/error.merged_agent.%j.txt
#SBATCH -J merged-agent

# One agent for the arithmetic programs and the linear layers of networks, within a peak-RAM budget
# (fhe_rl.merged_agent), then its test on the real networks, whose layers are not in its training.
#
#   sbatch scripts/train_merged_agent.sbatch
#   STEPS=300000 sbatch scripts/train_merged_agent.sbatch
#
# STEPS counts the actions on arithmetic programs; each comes with NETWORKS / PROGRAMS actions on networks.
# Model: RL/merged_agent_<job>.zip, saved during the training. Log: logs/merged_agent_<job>.log

set +u
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
set -u

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$PROJ_ROOT/logs"
cd "$PROJ_ROOT/RL"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-16} OMP_WAIT_POLICY=PASSIVE TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"

SEED=${SEED:-1}
STEPS=${STEPS:-1500000}
PROGRAMS=${PROGRAMS:-8}
NETWORKS=${NETWORKS:-56}
NAME="merged_agent_${SLURM_JOB_ID:-local}"
{
  echo "merged agent | seed $SEED | $STEPS steps, $PROGRAMS programs, $NETWORKS networks | commit $(git rev-parse --short HEAD) | $(date)"
  python ../tests/test_merged_agent.py &&
  python -m fhe_rl.merged_agent train "$NAME" --steps "$STEPS" --programs "$PROGRAMS" --networks "$NETWORKS" --seed "$SEED" &&
  python -m fhe_rl.merged_agent test "$NAME.zip" &&
  echo "done $(date): RL/$NAME.zip"
} > "$PROJ_ROOT/logs/$NAME.log" 2>&1
