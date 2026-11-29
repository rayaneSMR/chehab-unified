#!/bin/bash
#SBATCH -p compute
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J nn-export
#SBATCH -o export_nn.%j.log
#SBATCH -e export_nn.%j.err

# Export the generated program of every DNN benchmark (no optimizer) for the peak-memory analysis.
# One JSON per network and backend in RL/fhe_rl/datasets/nn_programs/, written by
# `dnn_tensor_benchmarks_runner_bin --export-program` (see src/fheco/code_gen/program_export.hpp).
# The ResNets and AlexNet need a full node: the compiler holds every weight diagonal in memory.
#
#   sbatch scripts/export_nn_programs.sbatch                       # every network
#   NETWORKS="resnet20_relu alexnet" sbatch scripts/export_nn_programs.sbatch

set -eo pipefail

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

NETWORKS=${NETWORKS:-"conv2d cryptonets full_dnn mlp lola lenet resnet20_relu resnet20_silu resnet34_relu resnet34_silu resnet50_relu resnet50_silu alexnet"}
BACKENDS=${BACKENDS:-"lattigo heongpu"}
TIMEOUT_S=${TIMEOUT_S:-7200}

echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"

cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"

OUT="$PROJ_ROOT/RL/fhe_rl/datasets/nn_programs"
WORK="$PROJ_ROOT/build/nn_export_work"
mkdir -p "$OUT" "$WORK"
SUMMARY="$OUT/export_summary.tsv"
[ -f "$SUMMARY" ] || printf "network\tbackend\tstatus\tmax_rss_MB\twall_s\tbytes\tjob\n" > "$SUMMARY"

for net in $NETWORKS; do
  for backend in $BACKENDS; do
    json="$OUT/${net}_${backend}.json"
    dir="$WORK/${net}_${backend}"
    mkdir -p "$dir"
    echo "== $net / $backend  ($(date +%T))"
    set +e
    ( cd "$dir" && /usr/bin/time -f "%M %e" -o time.txt timeout "$TIMEOUT_S" \
        "$RUNNER" --benchmark "$net" --optimizer none --backend "$backend" --export-program "$json" > run.log 2>&1 )
    code=$?
    set -e
    read -r rss_kb wall < "$dir/time.txt" || { rss_kb=0; wall=0; }
    status=ok
    [ $code -eq 0 ] && [ -s "$json" ] || status="failed($code)"
    bytes=$(stat -c %s "$json" 2>/dev/null || echo 0)
    printf "%s\t%s\t%s\t%d\t%s\t%s\t%s\n" "$net" "$backend" "$status" $((rss_kb / 1024)) "$wall" "$bytes" \
      "${SLURM_JOB_ID:-local}" | tee -a "$SUMMARY"
    [ "$status" = ok ] || tail -5 "$dir/run.log"
  done
done
echo "done $(date)"
