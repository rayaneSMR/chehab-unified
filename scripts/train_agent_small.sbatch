#!/bin/bash
#SBATCH -p compute
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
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
#   RETURN_SCALE=1 ...                                                 PPO sees the real rewards (default: divided by 25, else the choices hardly learn)
#   TRAIN_ON=tests STEPS=200000 ENVS=3 ROLLOUT=512 EPOCHS=8 LR=3e-4 ... the small trainings of December (default: final_llm_dataset.txt and 10% of small networks,
#            NETWORK_SHARE=0.1, the same list for the agent of before: scripts/training_programs.py)
#   PROGRAMS=unseen_a WEIGHTS=logs/small_agent.JOB/NAME_trained.pt ... no training: test a saved agent on programs it never saw
#   OPTIONS=attempts ...                                               one option of env_agent.py: offload_where_over, attempts, program_signal, rule_plans
#   ACTIONS=rewrites ...                                               the agent of before (unified-ram-film): its own environment,
#            network, reward, with our list of programs (scripts/old_agent.py). OLD_METHOD=feasibility_first: its other method for the limit
#   ACTIONS=rewrites WEIGHTS=RL/model_JOB_none_film_a_gnn.zip ...      no training: test a model of the agent of before
#
#   RESUME=logs/small_agent.JOB, with the same variables as JOB: continues a training stopped by the time limit (a checkpoint every
#            100,000 actions), up to the same total of 5,000,000 actions. Add --dependency=afterany:JOB to submit it in advance
#
# Time, CPUs and memory: those of the agent of before (train_budget_multiplier.sbatch), with 8 environments.

set -eo pipefail
PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
source scripts/agent_env.sh

echo "=================== tests of the environment and of the network"
TESTS="tests/test_env_agent.py tests/test_policy_agent.py tests/test_train_agent_small.py tests/test_compare_agents.py tests/test_old_agent.py"
# In several processes: a few minutes otherwise.
python3 -m pytest -p no:cacheprovider --collect-only -q $TESTS | grep "::" | tr -d '\r' \
  | timeout "${TESTS_SECONDS:-900}" xargs -d '\n' -P "${TEST_PROCESSES:-8}" -n "${TESTS_EACH:-9}" python3 -m pytest -p no:cacheprovider -q -rs || { echo "THE TESTS FAILED: no training"; exit 1; }
echo "TESTS PASSED"

echo "=================== small training"
python3 -u scripts/train_agent_small.py --reward "${REWARD:-lagrangian}" --gamma "${GAMMA:-1}" --penalty "${PENALTY:-violation}" --judge "${JUDGE:-delivered}" --seed "${SEED:-0}" ${STEPS:+--steps "$STEPS"} ${ENVS:+--envs "$ENVS"} \
    --actions "${ACTIONS:-rewrites_plan}" --old-method "${OLD_METHOD:-lagrangian_pid}" --options "${OPTIONS:-}" --return-scale "${RETURN_SCALE:-25}" --train-on "${TRAIN_ON:-llm}" --network-share "${NETWORK_SHARE:-0.1}" --lr "${LR:-1e-4}" --rollout "${ROLLOUT:-2048}" --epochs "${EPOCHS:-15}" --clip-vf "${CLIP_VF:-0}" --vf-coef "${VF_COEF:-0.5}" ${WEIGHTS:+--weights "$WEIGHTS"} ${RESUME:+--resume "$RESUME"} --phases "${PHASES:-interleaved}" --limits "${LIMITS:-balanced}" --old-args="${OLD_ARGS:-}" --max-steps "${MAX_STEPS:-150}" --programs "${PROGRAMS:-all}" \
    --out "$PROJ_ROOT/logs/small_agent.${SLURM_JOB_ID:-local}"
echo "done $(date)"
