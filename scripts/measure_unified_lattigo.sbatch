#!/bin/bash
#SBATCH -p compute
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J unified-lattigo
#SBATCH -o unified_lattigo.%j.log
#SBATCH -e unified_lattigo.%j.err

# Validation of the unified peak-memory model (RL/fhe_rl/unified_memory.py) on Lattigo: predicted
# peak RSS of each generated program, written before it runs, against the peak RSS it reports.
# The generated programs run with GOGC=1, so their RSS follows the live set.
#
# SETS selects what is measured (default: all of them):
#   bench  rewritten states of the 69 CHEHAB benchmarks: a random walk of 40 rewrites from each,
#          keeping steps 0, 10, 20, 40 (scripts/random_walk_states.py), 276 programs
#   train  the same on 50 expressions of the training set (final_llm_dataset.txt), 200 programs
#   nets   the networks of $NETWORKS, one after the other (scripts/measure_lattigo_memory.sbatch)
# bench and train also print the RSS after each setup step and before each operation (PROBE lines
# in the run logs), from which the setup constants of the model are fitted.
#
#   sbatch scripts/measure_unified_lattigo.sbatch
#   SETS=train sbatch scripts/measure_unified_lattigo.sbatch
#   for n in lenet mlp cryptonets; do SETS=nets NETWORKS=$n sbatch scripts/measure_unified_lattigo.sbatch; done
#
# Results: RL/fhe_rl/datasets/memory_validation/unified/lattigo/<set>/{predictions,measurements}.csv;
# networks in RL/fhe_rl/datasets/memory_validation/<network>/ (unified_prediction.txt, summary.tsv).
# Run `cd benchmarks/memory_costs && go mod download` once on a login node first.

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
command -v go >/dev/null || { echo "go not found" >&2; exit 1; }

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

SETS=${SETS:-"bench train nets"}
NETWORKS=${NETWORKS:-"conv2d cryptonets full_dnn mlp lola lenet resnet20_relu resnet20_silu resnet34_relu resnet34_silu resnet50_relu resnet50_silu alexnet"}
RUNS=${RUNS:-3}
export GOFLAGS=-mod=mod
export GOCACHE="$PROJ_ROOT/.gocache"
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/memory_validation"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | sets: $SETS | $(date)"

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock; make_states <set>: the states file of bench or train

# The compiler, with GOGC=1 in its Lattigo generator. Jobs that start together share build/: one
# builds at a time, the others then find it up to date.
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

for set in $SETS; do
  case "$set" in
    bench|train)
      states=$(make_states "$set")
      echo "== $set: $(wc -l < "$states") states ($(date +%T))"
      python3 scripts/measure_expression_memory.py "$states" --out "$OUT/unified/lattigo/$set" --runs "$RUNS" --probe
      ;;
    nets)
      for net in $NETWORKS; do
        NETWORKS="$net" RUNS="$RUNS" bash scripts/measure_lattigo_memory.sbatch || echo "== $net failed (exit $?)" >&2
      done
      ;;
    *) echo "unknown set $set" >&2 ;;
  esac
done
echo "done $(date)"
