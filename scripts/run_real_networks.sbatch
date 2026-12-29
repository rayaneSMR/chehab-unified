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
#   3. rewrite it to encode its weights within each RAM budget (fhe_rl.weight_plan);
#   4. build it and run it on the stored test image; the program checks its decrypted outputs.
#
#   sbatch scripts/run_real_networks.sbatch
#   NETWORKS="resnet20_silu" PLACEMENTS="orion joint" sbatch scripts/run_real_networks.sbatch
#   NETWORKS="resnet20_relu" RUN=0 sbatch scripts/run_real_networks.sbatch      (steps 1 to 3 only)
#   NETWORKS="resnet20_silu" PLACEMENTS=joint BUDGETS="all level 48GB 32GB" sbatch scripts/run_real_networks.sbatch
#
# NETWORKS: mlp lola lenet resnet20_silu resnet20_relu alexnet_silu alexnet_relu mobilenet_silu (stored test image),
# vgg16_relu vgg16_silu resnet18_silu (weights only: the image of a network of the same data set).
# BUDGETS: "all" keeps every weight encoded at the top level (the compiler's program), "level" every weight at
# the level it is used at, a size such as 32GB is a budget on the peak RAM of the process.
# MODELS: the folder of FHE-DNN-Bench's data/models/*.npz, data/weights/*.pt and orion_sign_coeffs.json, for step 1.
# PLACEMENTS, for the networks that bootstrap: lazy, orion, optimal or joint (the compiler's joint plan
# applied by fhe_rl.joint_program, as in compare_bootstrap_placement.sbatch).
# together: joint, with the kept weights and the bootstraps chosen together for each budget in GB or MB.
# ROTATIONS: "fixed" is the compiler's own baby-step/giant-step products; "chained" and "direct" take each layer's
# rotations from a search over the whole network (fhe_rl.rotation_plan, its --small option), for networks whose
# tensors fit in one ciphertext; "agent" takes the choices of a trained agent (fhe_rl.rotation_agent), whose model
# is AGENT; "merged" those of the merged agent (fhe_rl.merged_agent, model MERGED), its linear layers within
# LAYERS_BUDGET MB if set. The placement column then reads joint+chained, for example.
#
# Results: one row per run in $WORK/summary.tsv; programs and logs in $WORK/<network>/<placement>/, the runs in
# <budget>/ below it.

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
BUDGETS=${BUDGETS:-all}
ROTATIONS=${ROTATIONS:-fixed}
case " $ROTATIONS " in *" agent "*) AGENT=$(realpath "${AGENT:?set AGENT to the model of fhe_rl.rotation_agent}");; esac
case " $ROTATIONS " in *" merged "*) MERGED=$(realpath "${MERGED:?set MERGED to the model of fhe_rl.merged_agent}");; esac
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
source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" cmake --build build --target dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}" | tail -n 1
RUNNER="$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin"

SUMMARY="$WORK/summary.tsv"
COLUMNS_ADDED="\tbudget\tpredicted_MB\tweights_kept\tencoding_s"
[ -f "$SUMMARY" ] && ! head -n 1 "$SUMMARY" | grep -q budget && sed -i "1s/\$/$COLUMNS_ADDED/" "$SUMMARY"
[ -f "$SUMMARY" ] || printf "network\tplacement\tstatus\tplain_error\tbootstraps\trotations\terror\tprecision_bits\tclass\texpected_class\trun_s\tpeak_ram_MB\tjob$COLUMNS_ADDED\n" > "$SUMMARY"
field() { grep -m1 "$1" "$3" 2>/dev/null | sed -n "s/.*$2\([-+0-9.eInfNa]*\).*/\1/p"; }

compile_one() {  # network, placement[+rotations]
  local net=$1 placement=${2%+*} dir="$WORK/$1/$2" file="$WORK/$1.txt" bench base args=() slots=32768 fold=last
  bench=${net%_*}_orion
  base=$placement
  [ "$placement" = none ] && base=lazy
  [ "$placement" = joint ] || [ "$placement" = together ] && base=lazy && args+=(--joint-plan "$LATENCY")
  rm -rf "$dir" && mkdir -p "$dir" && cd "$dir" || return
  if [ "$2" != "$placement" ]; then
    status=rotations_failed
    case $net in mlp|lola|lenet) slots=8192 fold=all;; esac  # no bootstrap: the unused slots need not stay zero
    "$RUNNER" --benchmark "$bench" --network "$file" --optimizer none --plain-layers layers.txt > rotations.log 2>&1 || return
    local planner=(rotation_plan --small "${2#*+}" --jobs "${SLURM_CPUS_PER_TASK:-4}")
    [ "${2#*+}" = agent ] && planner=(rotation_agent plan "$AGENT")
    if [ "${2#*+}" = merged ]; then
      local primes=11 special=3  # get_orion_ckks_params, dnn_tensor_benchmarks.cpp
      case $net in mlp|lola) primes=6 special=2;; lenet) primes=8 special=2;; esac
      planner=(merged_agent plan "$MERGED" --primes $primes --special $special ${LAYERS_BUDGET:+--budget "$LAYERS_BUDGET"})
    fi
    ( cd "$PROJ_ROOT/RL" && "$PY" -m "fhe_rl.${planner[0]}" "${planner[@]:1}" "$dir/layers.txt" "$dir/plan.txt" \
        --slots $slots --fold $fold ) >> rotations.log 2>&1 || return
    tail -n 1 rotations.log
    args+=(--rotation-plan plan.txt)
  fi
  status=compile_failed
  "$RUNNER" --benchmark "$bench" --network "$file" --optimizer none --backend lattigo --bootstrap-placement "$base" \
    --export-program "$dir/program.json" --export-values "${args[@]}" > compile.log 2>&1 || return
  local go_file; go_file=$(ls he/*.go)
  status=plain_check_failed
  ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.program_eval "$dir/program.json" --network "$file" ) > plain.log 2>&1 || return
  rm -f program.json.values
  if [ "$placement" = joint ]; then
    status=joint_failed
    ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.joint_program "$dir/program.json" "$dir/$go_file" "$LATENCY" "$dir/joint.go" --plan export \
        --export "$dir/placed.json" ) > joint.log 2>&1 && mv joint.go "$go_file" || return
  fi
  status=compiled
}

run_one() {  # network, placement, budget: the compiled program, its weights encoded within the budget
  local net=$1 dir="$WORK/$1/$2" budget=$3 out="$WORK/$1/$2/$3" program go_file args=()
  rm -rf "$out" && mkdir -p "$out/he" && cd "$out" || return
  go_file=$(ls "$dir"/he/*.go) program="$dir/program.json"
  [ -f "$dir/placed.json" ] && program="$dir/placed.json"
  if [ "${2%+*}" = together ]; then
    status=joint_failed
    case $budget in all|level) echo "together needs a budget" > joint.log; return;; esac
    encode_times "$net" "$dir/program.json" || return
    ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.joint_program "$program" "$go_file" "$LATENCY" "$out/placed.go" --plan export \
        --budget "$budget" --encode "$WORK/$net.encode.tsv" --export "$out/placed.json" ) > joint.log 2>&1 || return
    program="$out/placed.json" go_file="$out/placed.go"
  fi
  status=weights_failed
  if [ "$budget" = all ]; then
    cp "$go_file" he/
  else
    [ "$budget" = level ] || args=(--budget "$budget")
    encode_times "$net" "$dir/program.json" || return
    ( cd "$PROJ_ROOT/RL" && "$PY" -m fhe_rl.weight_plan "$program" "$go_file" "$WORK/$net.encode.tsv" "$out/he/main.go" "${args[@]}" ) \
      > weights.log 2>&1 || return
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

encode_times() {  # network, export: the time to encode a weight at each level, measured once per network
  [ -s "$WORK/$1.encode.tsv" ] && return
  ( cd "$COSTS" && go build -o "$WORK/$1.oplatency" ./oplatency ) && "$WORK/$1.oplatency" "$2" 31 0 > "$WORK/$1.encode.tmp" \
    && mv "$WORK/$1.encode.tmp" "$WORK/$1.encode.tsv"
}

for net in $NETWORKS; do
  if [ ! -s "$WORK/$net.txt" ]; then
    case $net in
      mlp) id=t2_mlp_mnist;; lola) id=t2_lola_mnist;; lenet) id=t2_lenet5_mnist;;
      resnet20_relu) id=t2_resnet20_cifar10_relu;; resnet20_silu) id=t2_resnet20_cifar10_silu;;
      alexnet_*) id=t2_alexnet_cifar10_${net#*_};; mobilenet_silu) id=t2_mobilenet_tiny_silu;;
      vgg16_*) id=t2_vgg16_cifar10_${net#*_};; resnet18_silu) id=t2_resnet18_tiny_silu;;
      *) echo "unknown network $net" >&2; exit 1;;
    esac
    extra=()
    case $net in *_silu) extra=(--silu);; *_relu) extra=(--sign "$MODELS/orion_sign_coeffs.json");; esac
    model=$(ls "$MODELS"/$id-*.npz 2>/dev/null || true)
    case $net in  # a data set's image, for the networks stored without one
      vgg16_*) model="$MODELS/$id.pt" extra+=(--image "$(ls "$MODELS"/t2_resnet20_cifar10_silu-*.npz)");;
      resnet18_*) model="$MODELS/$id.pt" extra+=(--image "$(ls "$MODELS"/t2_mobilenet_tiny_silu-*.npz)");;
    esac
    [ -s "$model" ] || { echo "$net: no model file $id* in $MODELS" >&2; exit 1; }
    "$PY" "$EXPORTER" "$model" "$WORK/$net.txt" "${extra[@]}" || { rm -f "$WORK/$net.txt"; exit 1; }
  fi
  case $net in mlp|lola|lenet) places=none;; *) places=$PLACEMENTS;; esac
  for placement in $(for p in $places; do for r in $ROTATIONS; do [ "$r" = fixed ] && echo "$p" || echo "$p+$r"; done; done); do
    dir="$WORK/$net/$placement"
    echo "== $net / $placement ($(date +%T))"
    status=; compile_one "$net" "$placement" || true; cd "$PROJ_ROOT"
    if [ "$status" != compiled ]; then
      tail -n 5 "$(ls -t "$dir"/*.log | head -n 1)"
      printf "%s\t%s\t%s\n" "$net" "$placement" "$status" | tee -a "$SUMMARY"
      continue
    fi
    for budget in $BUDGETS; do
      out="$dir/$budget"
      status=; run_one "$net" "$placement" "$budget" || true; cd "$PROJ_ROOT"
      case $status in ok|compiled) ;; *) tail -n 5 "$(ls -t "$out"/*.log | head -n 1)" ;; esac
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$net" "$placement" "$status" \
        "$(field "output term" "expected| = " "$dir/plain.log")" \
        "$(cat "$out"/he/*.go 2>/dev/null | grep -c " = bootstrap(" || true)" \
        "$(grep -o '"op": "rotate"' "$dir/program.json" 2>/dev/null | wc -l)" \
        "$(field NETWORK_CHECK 'max_abs_error":' "$out/run.log")" "$(field NETWORK_CHECK 'precision_bits":' "$out/run.log")" \
        "$(field NETWORK_CHECK '"class":' "$out/run.log")" "$(field NETWORK_CHECK 'expected_class":' "$out/run.log")" \
        "$(field circuit_execution_time 'ms): ' "$out/run.log" | awk 'NF {printf "%.2f", $1 / 1000}')" \
        "$(field peak_ram_memory 'MB): ' "$out/run.log")" "${SLURM_JOB_ID:-local}" "$budget" \
        "$(field 'weights kept' 'peak ' "$out/weights.log")" "$(field 'weights kept' 'go: ' "$out/weights.log")" \
        "$(field 'weights kept' '), ' "$out/weights.log")" | tee -a "$SUMMARY"
    done
  done
done
echo "done $(date)"
