#!/bin/bash
#SBATCH -p compute
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -J check-agents
#SBATCH -o check_agents.%j.log
#SBATCH -e check_agents.%j.log

# To run once before the long trainings: does each of the five agents train, save, stop, continue and pass its final test? A tiny
# training of each, at the same time. The results mean nothing. The end of the log says OK or FAILED for each.
#
#   sbatch scripts/check_agents.sbatch

set -eo pipefail
PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
source scripts/agent_env.sh

export SLURM_CPUS_PER_TASK=3                    # five trainings share the job
OUT="$PROJ_ROOT/logs/check_agents.${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
SMALL="--sample 200 --only 1,9 --shares 0.4 --episodes 1 --rewrites 4 --envs 2"

# name, then its arguments: 512 actions with a checkpoint at 256, then the same training continued up to 768
new() {
    local name=$1; shift
    local run="python3 -u scripts/train_agent_small.py $SMALL --rollout 128 --epochs 2 --save-every 256 $*"
    { $run --steps 512 --out "$OUT/$name" && $run --steps 768 --resume "$OUT/$name" --out "$OUT/$name.continued"; } > "$OUT/$name.log" 2>&1
}
before() {
    local run="python3 -u scripts/train_agent_small.py $SMALL --actions rewrites"
    local few="--n_steps 128 --eval_benchmarks 0 --budget_ratios 0.357,1.000"
    {   $run --steps 512 --old-args="$few" --out "$OUT/before"
        # train.py saves every 40,000 actions: here, its final model stands for a checkpoint
        cp "$OUT"/before/model_*_film_a_gnn.zip "$OUT/before/checkpoints/rl_model_512_steps.zip"
        echo '{"lambda_penalty": 0.2, "_integral": 0.0, "_prev_error": 0.0}' > "$OUT/before/checkpoints/rl_model_512_steps_pid.json"
        $run --steps 1024 --old-args="$few" --resume "$OUT/before" --out "$OUT/before.continued"
    } > "$OUT/before.log" 2>&1
}

began=$SECONDS
new A_two_phase --reward lagrangian --phases two_phase &
new A_interleaved --reward lagrangian --phases interleaved &
new improvement_two_phase --reward best_so_far --phases two_phase &
new improvement_interleaved --reward best_so_far --phases interleaved &
( set -e; before ) &
wait

echo "=================== after $((SECONDS - began)) s"
for name in A_two_phase A_interleaved improvement_two_phase improvement_interleaved before; do
    if [ "$(grep -c '^RESULT' "$OUT/$name.log")" = 2 ] && grep -q '^continues' "$OUT/$name.log"; then
        echo "$name: OK"
    else
        echo "$name: FAILED"; tail -n 25 "$OUT/$name.log"
    fi
done
grep -h "^training programs" "$OUT"/*.log | sort | uniq -c        # one line: the same list for all
echo "done $(date)"
