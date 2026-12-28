#!/bin/bash
#SBATCH -p compute
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -J boot-placement
#SBATCH -o boot_placement.%j.log
#SBATCH -e boot_placement.%j.err

# Lazy against Orion bootstrap placement on the networks (no optimizer): each network is generated
# for Lattigo once per placement (dnn_tensor_benchmarks_runner_bin --bootstrap-placement), and the
# bootstraps of the generated program are counted. With RUN=1 each program is also built and run
# once, recording its wall time and exit code.
#
#   sbatch scripts/compare_bootstrap_placement.sbatch
#   NETWORKS="lenet resnet20_relu" RUN=1 sbatch scripts/compare_bootstrap_placement.sbatch
#   NETWORKS=resnet20_relu PLACEMENTS="lazy joint" RUN=1 sbatch scripts/compare_bootstrap_placement.sbatch
#
# Placements: lazy, lazy0 (lazy where a Lattigo product may reach level 0), orion, optimal, joint.
#
# "joint" is the lazy program rewritten by RL/fhe_rl/joint_program.py to follow the joint placement of
# bootstraps and rescales, with the latency table $LATENCY; the compiler computes the plan
# (--joint-plan, src/fheco/ckks/joint_placement.cpp) and the script applies it (--plan export).
#
# Results: RL/fhe_rl/datasets/bootstrap_placement/summary.tsv, one row per network and placement;
# the generated programs and logs in build/placement_work/<network>/<placement>/.

set -eo pipefail

module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

NETWORKS=${NETWORKS:-"lenet alexnet resnet20_relu resnet20_silu resnet34_relu resnet34_silu resnet50_relu resnet50_silu"}
PLACEMENTS=${PLACEMENTS:-"lazy orion optimal"}
RUN=${RUN:-0}
JOB=${SLURM_JOB_ID:-local}
export GOFLAGS=-mod=mod
export GOCACHE="$PROJ_ROOT/.gocache"

echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job $JOB | commit $(git rev-parse --short HEAD) | $(date)"

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"
COSTS="$PROJ_ROOT/benchmarks/memory_costs"
LATENCY=${LATENCY:-"$COSTS/oplatency/latency_resnet20_relu.tsv"}

OUT="$PROJ_ROOT/RL/fhe_rl/datasets/bootstrap_placement"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "network\tplacement\tstatus\tbootstraps\tlayers\torion_latency\tgen_s\trun_s\trun_exit\tjob\n" > "$SUMMARY"

declare -A JOINT_ARGS=([joint]="--joint-plan $LATENCY")
for net in $NETWORKS; do
  for placement in $PLACEMENTS; do
    dir="$PROJ_ROOT/build/placement_work/$net/$placement"
    rm -rf "$dir" && mkdir -p "$dir"
    echo "== $net / $placement ($(date +%T))"
    start=$(date +%s)
    base=$placement; [ "$placement" = joint ] && base=lazy
    set +e
    ( cd "$dir" && "$RUNNER" --benchmark "$net" --optimizer none --backend lattigo \
        --bootstrap-placement "$base" --export-program "$dir/$net.json" \
        ${JOINT_ARGS[$placement]:-} > generate.log 2>&1 )
    code=$?
    if [ $code -eq 0 ] && [ "$placement" = joint ]; then
      go_file=$(ls "$dir"/he/*.go)
      ( cd "$PROJ_ROOT/RL" && python3 -m fhe_rl.joint_program "$dir/$net.json" "$go_file" "$LATENCY" "$dir/joint.go" --plan export ) \
        >> "$dir/generate.log" 2>&1 && mv "$dir/joint.go" "$go_file"
      code=$?
    fi
    set -e
    gen_s=$(( $(date +%s) - start ))
    status=ok; boots=""; layers=""; latency=""; run_s=""; run_exit=""
    if [ $code -ne 0 ]; then
      status="failed($code)"
      tail -n 5 "$dir/generate.log" >&2
    else
      boots=$(cat "$dir"/he/*.go | grep -c " = bootstrap(" || true)
      line=$(grep -m1 "^Orion placement:" "$dir/generate.log" || true)
      layers=$(echo "$line" | sed -n 's/.*: \([0-9]*\) layers.*/\1/p')
      latency=$(echo "$line" | sed -n 's/.*modelled latency \(.*\)$/\1/p')
      if [ "$RUN" = 1 ]; then
        cp "$COSTS/go.mod" "$COSTS/go.sum" "$dir/he/"
        ( cd "$dir/he" && go build -o prog . ) > "$dir/build.log" 2>&1 || { status="build_failed"; tail -n 5 "$dir/build.log" >&2; }
        if [ "$status" = ok ]; then
          start=$(date +%s)
          set +e
          ( cd "$dir/he" && ./prog ) > "$dir/run.log" 2>&1
          run_exit=$?
          set -e
          run_s=$(( $(date +%s) - start ))
          grep BENCHMARK_METRICS "$dir/run.log" || tail -n 3 "$dir/run.log"
        fi
      fi
    fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$net" "$placement" "$status" "$boots" "$layers" \
      "$latency" "$gen_s" "$run_s" "$run_exit" "$JOB" | tee -a "$SUMMARY"
  done
done
echo "done $(date)"
