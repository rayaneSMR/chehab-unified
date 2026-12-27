#!/bin/bash
#SBATCH -p compute
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000M
#SBATCH -J small-agent
#SBATCH -o small_agent.%j.log
#SBATCH -e small_agent.%j.log

# The tests of the single agent's network, then a small training to see whether it learns
# (scripts/train_agent_small.py). CPU only.
#
#   sbatch scripts/train_agent_small.sbatch
#   REWARD=best_so_far SEED=1 STEPS=200000 sbatch scripts/train_agent_small.sbatch
#   ENVS=6 sbatch --mem=12G --cpus-per-task=8 scripts/train_agent_small.sbatch
#
# Small by default: the account "default" is shared by many users, and its memory limit is often reached.

set -eo pipefail
PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
source scripts/agent_env.sh

echo "=================== tests of the network"
python3 -m pytest -p no:cacheprovider -q -rs tests/test_policy_agent.py || { echo "THE NETWORK'S TESTS FAILED: no training"; exit 1; }
echo "NETWORK TESTS PASSED"

echo "=================== small training"
python3 -u scripts/train_agent_small.py --reward "${REWARD:-lagrangian}" --seed "${SEED:-0}" --steps "${STEPS:-100000}" --envs "${ENVS:-3}" \
    --out "$PROJ_ROOT/logs/small_agent.${SLURM_JOB_ID:-local}"
echo "done $(date)"
