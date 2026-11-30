#!/bin/bash
#SBATCH -p compute
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J lattigo-mem
#SBATCH -o lattigo_mem.%j.log
#SBATCH -e lattigo_mem.%j.err

# Measurements that validate the peak-RSS prediction of RL/fhe_rl/program_memory.py, per network:
#   1. export and generate the Lattigo program (no optimizer),
#   2. build it and run it RUNS times, recording the peak RAM it reports and /usr/bin/time's max RSS,
#   3. run the cost profiler (benchmarks/memory_costs) on its CKKS parameters.
# Everything goes to RL/fhe_rl/datasets/memory_validation/<network>/.
#
#   sbatch scripts/measure_lattigo_memory.sbatch                       # lenet
#   NETWORKS="resnet20_relu" RUNS=3 sbatch scripts/measure_lattigo_memory.sbatch
#
# Run `cd benchmarks/memory_costs && go mod download` once on a login node first: compute nodes
# may not reach the Go module proxy.

set -eo pipefail

# Go is not on the compute nodes' default PATH (same setup as run_ckks_dnn_benchmarks.sbatch).
module load gcc 2>/dev/null || true
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
command -v go >/dev/null || { echo "go not found" >&2; exit 1; }

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

NETWORKS=${NETWORKS:-"lenet"}
RUNS=${RUNS:-5}
export GOFLAGS=-mod=mod

echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(go version) | $(date)"

cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"
COSTS="$PROJ_ROOT/benchmarks/memory_costs"
( cd "$COSTS" && go build -o costprof . )

OUT="$PROJ_ROOT/RL/fhe_rl/datasets/memory_validation"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "network\trun\tpeak_ram_MB\tmax_rss_MB\twall_s\tbuild_s\tjob\n" > "$SUMMARY"

for net in $NETWORKS; do
  dir="$OUT/$net"
  mkdir -p "$dir"
  cd "$dir"
  echo "== $net: export ($(date +%T))"
  "$RUNNER" --benchmark "$net" --optimizer none --backend lattigo --export-program "$dir/$net.json" > export.log 2>&1

  # The hamming weight only matters to the cost profiler; mlp and lola use 8192, the others 192.
  h=192
  case "$net" in mlp|lola) h=8192 ;; esac
  echo "== $net: cost profile ($(date +%T))"
  "$COSTS/costprof" "$dir/$net.json" "$h" > costs.jsonl

  # The estimator's prediction, written before any run so it cannot be tuned on the measurement.
  python3 "$PROJ_ROOT/RL/fhe_rl/program_memory.py" "$dir/$net.json" > prediction.txt 2>&1 || true

  echo "== $net: go build ($(date +%T))"
  cp "$COSTS/go.mod" "$COSTS/go.sum" he/
  start=$(date +%s)
  ( cd he && go build -o prog . ) > build.log 2>&1
  build_s=$(( $(date +%s) - start ))
  echo "   built in ${build_s}s"

  for run in $(seq 1 "$RUNS"); do
    ( cd he && /usr/bin/time -f "%M %e" -o "../time_$run.txt" ./prog > "../run_$run.log" 2>&1 )
    read -r rss_kb wall < "time_$run.txt"
    peak=$(grep -o 'peak_ram_memory_(MB): [0-9.]*' "run_$run.log" | awk '{print $2}')
    printf "%s\t%d\t%s\t%d\t%s\t%d\t%s\n" "$net" "$run" "${peak:-NA}" $((rss_kb / 1024)) "$wall" "$build_s" \
      "${SLURM_JOB_ID:-local}" | tee -a "$SUMMARY"
  done
  rm -f he/prog  # the binary is large and can be rebuilt
  cd "$PROJ_ROOT"
done
echo "done $(date)"
