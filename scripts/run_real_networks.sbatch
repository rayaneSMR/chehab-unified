#!/bin/bash
#SBATCH -p compute
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH -J real-nets
#SBATCH -o logs/real_nets.%j.log

# Orion's trained networks, from their weights to a checked encrypted inference on Lattigo. For each:
#   1. orion_export.py: weights -> network file (skipped if $WORK/<network>.txt is there);
#   2. compile it, and check the compiled program in plain arithmetic (fhe_rl.program_eval);
#   3. build it and run it on the stored test image; the program checks its decrypted outputs.
#
#   sbatch scripts/run_real_networks.sbatch
#   NETWORKS="resnet20_silu" PLACEMENTS="orion joint" sbatch scripts/run_real_networks.sbatch
#   NETWORKS="resnet20_relu" RUN=0 sbatch scripts/run_real_networks.sbatch      (steps 1 and 2 only)
#
# MODELS: the folder of FHE-DNN-Bench's data/models/*.npz and orion_sign_coeffs.json, for step 1.
# PLACEMENTS, for the networks that bootstrap: lazy, orion, optimal or joint (the compiler's joint plan
# applied by fhe_rl.joint_program, as in compare_bootstrap_placement.sbatch).
#
# Results: one row per run in $WORK/summary.tsv; programs and logs in $WORK/<network>/<placement>/.

set -eo pipefail
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"

PROJ_ROOT=${PROJ_ROOT:-"/scratch/$(whoami)/chehab-unified"}
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
if [ -z "$PY" ]; then
  source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
  conda activate "/scratch/$(whoami)/conda/envs/chehabEnv" 2>/dev/null || conda activate chehabEnv
  PY=$(command -v python3)
fi

NETWORKS=${NETWORKS:-"mlp lola lenet resnet20_silu resnet20_relu"}
PLACEMENTS=${PLACEMENTS:-"orion joint"}
RUN=${RUN:-1}
WORK=${WORK:-"$PROJ_ROOT/build/real_nets"}
MODELS=${MODELS:-"$WORK/models"}
COSTS="$PROJ_ROOT/benchmarks/memory_costs"
LATENCY=${LATENCY:-"$COSTS/oplatency/latency_resnet20_relu.tsv"}
EXPORTER="$PROJ_ROOT/benchmarks/dnn_tensor/real_nets/orion_export.py"
export GOFLAGS=-mod=mod
export GOCACHE=${GOCACHE:-"$PROJ_ROOT/.gocache"}

mkdir -p "$WORK"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"
LOCK=""
command -v flock >/dev/null && LOCK="flock $PROJ_ROOT/build/.measure_lock"
$LOCK cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}" | tail -n 1
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"

SUMMARY="$WORK/summary.tsv"
[ -f "$SUMMARY" ] || printf "network\tplacement\tstatus\tplain_error\tbootstraps\trotations\terror\tprecision_bits\tclass\texpected_class\trun_s\tpeak_ram_MB\tjob\n" > "$SUMMARY"
field() { grep -m1 "$1" "$3" 2>/dev/null | sed -n "s/.*$2\([-+0-9.eInfNa]*\).*/\1/p"; }

run_one() {  # network, placement
  local net=$1 placement=$2 dir="$WORK/$1/$2" file="$WORK/$1.txt" bench base args=()
  case $net in resnet20_*) bench=resnet20_orion;; *) bench=${net}_orion;; esac
  base=$placement
  [ "$placement" = none ] && base=lazy
  [ "$placement" = joint ] && base=lazy && args=(--joint-plan "$LATENCY")
  rm -rf "$dir" && mkdir -p "$dir" && cd "$dir" || return
  status=compile_failed
  "$RUNNER" --benchmark "$bench" --network "$file" --optimizer none --backend lattigo --bootstrap-placement "$base" \
    --export-program "$dir/program.json" --export-values "${args[@]}" > compile.log 2>&1 || return
  local go_file; go_file=$(ls he/*.go)
  status=plain_check_failed
  ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.program_eval "$dir/program.json" --network "$file" ) > plain.log 2>&1 || return
  rm -f program.json.values
  if [ "$placement" = joint ]; then
    status=joint_failed
    ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.joint_program "$dir/program.json" "$dir/$go_file" "$LATENCY" "$dir/joint.go" --plan export ) \
      > joint.log 2>&1 && mv joint.go "$go_file" || return
  fi
  status=compiled
  [ "$RUN" = 1 ] || return 0
  status=build_failed
  cp "$COSTS/go.mod" "$COSTS/go.sum" he/ && ( cd he && go build -o prog . ) > build.log 2>&1 || return
  status=run_failed
  ( cd he && ./prog ) > run.log 2>&1 || return
  rm -f he/prog
  status=ok
}

for net in $NETWORKS; do
  if [ ! -s "$WORK/$net.txt" ]; then
    case $net in
      mlp) id=t2_mlp_mnist;; lola) id=t2_lola_mnist;; lenet) id=t2_lenet5_mnist;;
      resnet20_relu) id=t2_resnet20_cifar10_relu;; resnet20_silu) id=t2_resnet20_cifar10_silu;;
      *) echo "unknown network $net" >&2; exit 1;;
    esac
    extra=(); [ "$net" = resnet20_silu ] && extra=(--silu)
    [ "$net" = resnet20_relu ] && extra=(--sign "$MODELS/orion_sign_coeffs.json")
    "$PY" "$EXPORTER" "$MODELS"/$id-*.npz "$WORK/$net.txt" "${extra[@]}" || { rm -f "$WORK/$net.txt"; exit 1; }
  fi
  case $net in resnet20_*) places=$PLACEMENTS;; *) places=none;; esac
  for placement in $places; do
    dir="$WORK/$net/$placement"
    echo "== $net / $placement ($(date +%T))"
    status=; run_one "$net" "$placement" || true; cd "$PROJ_ROOT"
    case $status in ok|compiled) ;; *) tail -n 5 "$(ls -t "$dir"/*.log | head -n 1)" ;; esac
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$net" "$placement" "$status" \
      "$(field "output term" "expected| = " "$dir/plain.log")" \
      "$(cat "$dir"/he/*.go 2>/dev/null | grep -c " = bootstrap(" || true)" \
      "$(grep -o '"op": "rotate"' "$dir/program.json" 2>/dev/null | wc -l)" \
      "$(field NETWORK_CHECK 'max_abs_error":' "$dir/run.log")" "$(field NETWORK_CHECK 'precision_bits":' "$dir/run.log")" \
      "$(field NETWORK_CHECK '"class":' "$dir/run.log")" "$(field NETWORK_CHECK 'expected_class":' "$dir/run.log")" \
      "$(field circuit_execution_time 'ms): ' "$dir/run.log" | awk 'NF {printf "%.2f", $1 / 1000}')" \
      "$(field peak_ram_memory 'MB): ' "$dir/run.log")" "${SLURM_JOB_ID:-local}" | tee -a "$SUMMARY"
  done
done
echo "done $(date)"
