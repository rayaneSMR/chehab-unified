#!/bin/bash
#SBATCH -p compute
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J lattigo-mem
#SBATCH -o lattigo_mem.%j.log
#SBATCH -e lattigo_mem.%j.err

# Measurements that validate the peak-RSS predictions of RL/fhe_rl/unified_memory.py and of the
# previous model RL/fhe_rl/program_memory.py, per network (the programs run with GOGC=1):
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
# No `module load gcc`: build/ is configured with conda's compiler, which then cannot find cc1plus.
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
command -v go >/dev/null || { echo "go not found" >&2; exit 1; }

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

NETWORKS=${NETWORKS:-"lenet"}
RUNS=${RUNS:-5}
JOB=${SLURM_JOB_ID:-local}
export GOFLAGS=-mod=mod
# The build cache of a large program takes GBs: keep it on scratch, not under the home quota.
export GOCACHE="$PROJ_ROOT/.gocache"

echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(go version) | $(date)"

# Jobs that start together share the build directory: one build at a time.
LOCK=""
command -v flock >/dev/null && LOCK="flock $PROJ_ROOT/build/.measure_lock"
$LOCK cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"
COSTS="$PROJ_ROOT/benchmarks/memory_costs"
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/memory_validation"
mkdir -p "$OUT/bin"
COSTPROF="$OUT/bin/costprof.$JOB"  # one binary per job: another job may be rebuilding its own
( cd "$COSTS" && go build -o "$COSTPROF" . )

TIME=/usr/bin/time
[ -x "$TIME" ] || { echo "no /usr/bin/time on this node: max RSS not recorded" >&2; TIME=""; }

SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "network\trun\tpeak_ram_MB\tmax_rss_MB\twall_s\tbuild_s\texit\tjob\n" > "$SUMMARY"

for net in $NETWORKS; do
  dir="$OUT/$net"
  mkdir -p "$dir"
  cd "$dir"
  echo "== $net: export ($(date +%T))"
  "$RUNNER" --benchmark "$net" --optimizer none --backend lattigo --export-program "$dir/$net.json" > export.log 2>&1 \
    || { tail -n 20 export.log >&2; exit 1; }

  # The hamming weight only matters to the cost profiler; mlp and lola use 8192, the others 192.
  h=192
  case "$net" in mlp|lola) h=8192 ;; esac
  echo "== $net: cost profile ($(date +%T))"
  "$COSTPROF" "$dir/$net.json" "$h" > costs.jsonl || echo "cost profiler failed (exit $?)" >&2

  # The predictions, written before any run so they cannot be tuned on the measurement: the
  # unified model (unified_memory.py), and the previous model (program_memory.py, GC simulation).
  python3 "$PROJ_ROOT/RL/fhe_rl/unified_memory.py" "$dir/$net.json" > unified_prediction.txt 2>&1 || true
  python3 "$PROJ_ROOT/RL/fhe_rl/program_memory.py" "$dir/$net.json" > prediction.txt 2>&1 || true

  echo "== $net: go build ($(date +%T))"
  cp "$COSTS/go.mod" "$COSTS/go.sum" he/
  start=$(date +%s)
  ( cd he && go build -o prog . ) > build.log 2>&1 || { tail -n 20 build.log >&2; exit 1; }
  build_s=$(( $(date +%s) - start ))
  echo "   built in ${build_s}s"

  # A run that fails (e.g. killed for lack of memory) is recorded with its exit code; the
  # next runs would fail the same way, so they are skipped.
  for run in $(seq 1 "$RUNS"); do
    status=0
    start=$(date +%s)
    if [ -n "$TIME" ]; then
      ( cd he && "$TIME" -f "%M %e" -o "../time_$run.txt" ./prog > "../run_$run.log" 2>&1 ) || status=$?
    else
      ( cd he && ./prog > "../run_$run.log" 2>&1 ) || status=$?
    fi
    rss_mb=NA
    wall=$(( $(date +%s) - start ))
    if [ -n "$TIME" ] && [ -s "time_$run.txt" ]; then
      # GNU time writes "Command exited with non-zero status N" or "...terminated by signal N"
      # before its format line when the program fails.
      read -r rss_kb t < <(tail -n 1 "time_$run.txt") || true
      if [[ "$rss_kb" =~ ^[0-9]+$ ]]; then
        rss_mb=$((rss_kb / 1024))
        wall=$t
      fi
    fi
    peak=$(grep -o 'peak_ram_memory_(MB): [0-9.]*' "run_$run.log" | awk '{print $2}' || true)
    printf "%s\t%d\t%s\t%s\t%s\t%d\t%d\t%s\n" "$net" "$run" "${peak:-NA}" "$rss_mb" "$wall" "$build_s" \
      "$status" "$JOB" | tee -a "$SUMMARY"
    if [ "$status" -ne 0 ]; then
      echo "run $run of $net failed (exit $status); see $dir/run_$run.log" >&2
      tail -n 5 "run_$run.log" >&2 || true
      break
    fi
  done
  rm -f he/prog  # the binary is large and can be rebuilt
  cd "$PROJ_ROOT"
done
rm -f "$COSTPROF"
echo "done $(date)"
