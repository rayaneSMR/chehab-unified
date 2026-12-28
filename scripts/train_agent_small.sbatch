#!/bin/bash
#SBATCH -p compute
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH -J small-agent
#SBATCH -o small_agent.%j.log
#SBATCH -e small_agent.%j.log

# The tests of the single agent, then a small training to see whether it learns
# (scripts/train_agent_small.py). CPU only.
#
#   sbatch scripts/train_agent_small.sbatch
#   REWARD=best_so_far SEED=1 STEPS=300000 PROGRAMS=networks sbatch scripts/train_agent_small.sbatch
#   GAMMA=0.99 PENALTY=original sbatch scripts/train_agent_small.sbatch  reward A exactly as in the current agent
#   PHASES=two_phase sbatch scripts/train_agent_small.sbatch          the same agent, but rewriting only before planning
#   ENVS=6 sbatch --mem=12G --cpus-per-task=8 scripts/train_agent_small.sbatch
#
# 6000M was not enough on 27 December (job 20092085): the memory used is now in the log (memory_gb).
# Small by default: the account "default" is shared by many users, and its memory limit is often reached.

set -eo pipefail
PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
source scripts/agent_env.sh

echo "=================== tests of the environment and of the network"
python3 -m pytest -p no:cacheprovider -q -rs tests/test_env_agent.py tests/test_policy_agent.py tests/test_train_agent_small.py || { echo "THE TESTS FAILED: no training"; exit 1; }
echo "TESTS PASSED"

echo "=================== small training"
python3 -u scripts/train_agent_small.py --reward "${REWARD:-lagrangian}" --gamma "${GAMMA:-1}" --penalty "${PENALTY:-violation}" --judge "${JUDGE:-delivered}" --seed "${SEED:-0}" --steps "${STEPS:-200000}" --envs "${ENVS:-3}" \
    --phases "${PHASES:-interleaved}" --max-steps "${MAX_STEPS:-150}" --programs "${PROGRAMS:-all}" \
    --out "$PROJ_ROOT/logs/small_agent.${SLURM_JOB_ID:-local}"
echo "done $(date)"
