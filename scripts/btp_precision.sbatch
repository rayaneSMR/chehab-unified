#!/bin/bash
#SBATCH -p compute
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -J btp-precision
#SBATCH -o logs/btp_precision.%j.log
#SBATCH -e logs/btp_precision.%j.err

# Time and precision of Lattigo's bootstrap under several settings of its modular reduction and
# refinement (benchmarks/memory_costs/btpprecision), at the parameters of ResNet20's export: whether a
# cheaper, less precise bootstrap saves enough time to be chosen per placement.
#
#   sbatch scripts/btp_precision.sbatch
#   SAMPLES=9 VARIANTS="default angle2 meta2" sbatch scripts/btp_precision.sbatch
#
# EXPORT: the program whose parameters are used (default: ResNet20 ReLU, lazy, generated if missing).
# Results: RL/fhe_rl/datasets/bootstrap_placement/btp_precision_<job>.tsv

set -eo pipefail

module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export GOFLAGS=-mod=mod
export GOCACHE="$PROJ_ROOT/.gocache"
JOB=${SLURM_JOB_ID:-local}
SAMPLES=${SAMPLES:-5}
VARIANTS=${VARIANTS:-}
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job $JOB | commit $(git rev-parse --short HEAD) | $(date)"

EXPORT=${EXPORT:-"$PROJ_ROOT/build/placement_work/resnet20_relu/lazy/resnet20_relu.json"}
if [ ! -f "$EXPORT" ]; then
  dir=$(dirname "$EXPORT")
  mkdir -p "$dir"
  source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
  with_lock "$PROJ_ROOT/build/.measure_lock.d" cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"
  ( cd "$dir" && "$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin" --benchmark resnet20_relu \
      --optimizer none --backend lattigo --bootstrap-placement lazy --export-program "$EXPORT" > generate.log 2>&1 )
fi
echo "export: $EXPORT"

BIN="$PROJ_ROOT/build/btpprecision"
( cd benchmarks/memory_costs && go build -o "$BIN" ./btpprecision )
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/bootstrap_placement"
mkdir -p "$OUT"
# shellcheck disable=SC2086
/usr/bin/time -f "wall %e s, peak %M KB" "$BIN" "$EXPORT" "$SAMPLES" $VARIANTS | tee "$OUT/btp_precision_$JOB.tsv"
echo "done $(date): $OUT/btp_precision_$JOB.tsv"
