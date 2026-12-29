#!/bin/bash
#SBATCH -p compute
#SBATCH --mem 32GB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 1-12:00:00
#SBATCH --array=1-3
#SBATCH -o logs/output.rotation_agent.%A_%a.txt
#SBATCH -e logs/error.rotation_agent.%A_%a.txt
#SBATCH -J rotation-agent

# The agent that picks the rotations of a linear layer one action after another (fhe_rl.rotation_agent), one
# seed per array task, then its test on the layers of the real networks, which are not in its training layers.
#
#   sbatch scripts/train_rotation_agent.sbatch
#
# Model: RL/rotation_agent_<job>_<seed>.pt, saved during the training. Log: logs/rotation_agent_<job>_<seed>.log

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
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OMP_WAIT_POLICY=PASSIVE

SEED=${SLURM_ARRAY_TASK_ID:-1}
NAME="rotation_agent_${SLURM_ARRAY_JOB_ID:-local}_$SEED"
STEPS=${STEPS:-10000000}
{
  echo "rotation agent | seed $SEED | $STEPS steps | commit $(git rev-parse --short HEAD) | $(date)"
  python ../tests/test_rotation_agent.py &&
  python -m fhe_rl.rotation_agent train "$NAME.pt" --steps "$STEPS" --seed "$SEED" &&
  python -m fhe_rl.rotation_agent test "$NAME.pt" &&
  echo "done $(date): RL/$NAME.pt"
} > "$PROJ_ROOT/logs/$NAME.log" 2>&1
