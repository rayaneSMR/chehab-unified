#!/bin/bash
#SBATCH -p nvidia
#SBATCH -q c2
# Any GPU of the partition (V100, A100, H100), provided HEonGPU was built for its architecture: with
# the default install (CUDA_ARCH 80, A100 only) the first kernel fails elsewhere ("named symbol not
# found"). Build it for all three once (see below), or submit with --gres=gpu:a100:1.
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
# Host memory: without it the job gets 3.75 GB per CPU (30 GB), which compiling lenet's program and
# running ResNet20's bootstrapping setup exceeded (OUT_OF_MEMORY).
#SBATCH --mem=128G
#SBATCH -t 48:00:00
#SBATCH -J unified-heongpu
#SBATCH -o unified_heongpu.%j.log
#SBATCH -e unified_heongpu.%j.err

# Validation of the unified peak-memory model (RL/fhe_rl/unified_memory.py) on HEonGPU: predicted
# peak GPU memory of each generated program, written before it runs, against the peak usage of
# HEonGPU's memory pool. Each run reports two peaks: the one the generated program samples every
# 100 us, and the exact one of the pool's counters (probes of scripts/add_gpu_probes.py).
#
# SETS selects what is measured (default: all of them):
#   bench  rewritten states of the 69 CHEHAB benchmarks (the same states as the Lattigo job)
#   train  the same on 50 expressions of the training set
#   probe  the states of $PROBE_SOURCES (bench set) again, with the exact peak of every circuit
#          statement: the sources the model underpredicted most in the first GPU measurements
#   nets   the networks of $NETWORKS (alexnet fails: it needs N = 2^17, above HEonGPU's 2^16)
#
#   sbatch scripts/measure_unified_heongpu.sbatch
#   SETS=probe sbatch scripts/measure_unified_heongpu.sbatch
#
# Results: RL/fhe_rl/datasets/memory_validation/unified/heongpu/<set>/{programs,measurements}.csv;
# networks in .../unified/heongpu/nets/<network>/ and .../nets/summary.tsv.
# Needs HEonGPU 1.1.4 installed by scripts/setup_heongpu.sh in $HEONGPU_DIR, for the GPUs the job may
# get, e.g. CUDA_ARCH="70;80;90" INSTALL_PREFIX=$HOME/local/heongpu-multi bash scripts/setup_heongpu.sh
# then HEONGPU_DIR=$HOME/local/heongpu-multi sbatch scripts/measure_unified_heongpu.sbatch. The memory
# measured is the same on every GPU: the program makes the same allocations from HEonGPU's pool.

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
# The programs are built with conda's nvcc and g++ (benchmarks/box_blur/heongpu/CMakeLists.txt): no module load cuda.
export HEONGPU_DIR=${HEONGPU_DIR:-$HOME/local/heongpu-conda}
# The measured programs are built for the GPU of this node only (compute capability, e.g. 7.0 -> 70).
CUDA_ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
export CUDA_ARCH=${CUDA_ARCH:-80}
if command -v cuobjdump >/dev/null && ! cuobjdump --list-elf "$HEONGPU_DIR/lib/libheongpu.a" 2>/dev/null | grep -q "sm_$CUDA_ARCH"; then
  echo "HEonGPU in $HEONGPU_DIR has no code for sm_$CUDA_ARCH (this node's GPU): rebuild it for it, see above" >&2
  exit 1
fi

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

SETS=${SETS:-"bench train probe nets"}
NETWORKS=${NETWORKS:-"conv2d cryptonets full_dnn mlp lola lenet resnet20_relu resnet20_silu resnet34_relu resnet34_silu resnet50_relu resnet50_silu alexnet"}
PROBE_SOURCES=${PROBE_SOURCES:-"benchmarks_53 benchmarks_30 benchmarks_62 benchmarks_68 benchmarks_34 benchmarks_22"}
RUNS=${RUNS:-3}
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/memory_validation/unified/heongpu"
mkdir -p "$OUT"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | sets: $SETS | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
[ -f "$HEONGPU_DIR/include/HEonGPU-1.1/heongpu/heongpu.hpp" ] || { echo "HEonGPU not found in $HEONGPU_DIR" >&2; exit 1; }

source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock, make_states

# Jobs that start together share build/: one builds at a time, the others then find it up to date.
TARGETS="veclang_runner"
[[ " $SETS " == *" nets "* ]] && TARGETS="$TARGETS dnn_tensor_benchmarks_runner_bin"
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target $TARGETS --parallel "${SLURM_CPUS_PER_TASK:-4}"

# One network: export the program, predict, add the exact-peak probes, build, run $RUNS times.
# Skipped when its export is byte-identical to the one measured and every run reached the end probe:
# measured.sha256 holds the SHA-256 of the export that ran; a network measured before that file
# existed uses its export if the export is not newer than its last run log (it is what ran).
measure_network() {
  local net=$1 dir="$OUT/nets/$1" measured="" run
  mkdir -p "$dir/project"
  cd "$dir"
  local complete=1
  for run in $(seq 1 "$RUNS"); do grep -q '^GPROBE end' "run_$run.log" 2>/dev/null || complete=0; done
  if [ "$complete" -eq 1 ]; then
    if [ -f measured.sha256 ]; then
      measured=$(cat measured.sha256)
    elif [ -f "$net.json" ] && [ ! "$net.json" -nt "run_$RUNS.log" ]; then
      measured=$(sha256sum "$net.json" | cut -d' ' -f1)
    fi
  fi
  echo "== $net: export ($(date +%T))"
  "$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin" --benchmark "$net" --optimizer none \
      --backend heongpu --export-program "$dir/$net.json" > export.log 2>&1 || { tail -n 5 export.log >&2; return 1; }
  if [ -n "$measured" ] && [ "$(sha256sum "$net.json" | cut -d' ' -f1)" = "$measured" ]; then
    echo "== $net: same program, already measured: skipped"
    cd "$PROJ_ROOT"
    return 0
  fi
  rm -f measured.sha256 run_*.log
  python3 "$PROJ_ROOT/RL/fhe_rl/unified_memory.py" "$dir/$net.json" > unified_prediction.txt 2>&1 || true
  cat unified_prediction.txt
  python3 "$PROJ_ROOT/scripts/add_gpu_probes.py" heongpu/generated_fhe.cu project/generated_fhe.cu
  cp "$PROJ_ROOT/benchmarks/box_blur/heongpu/CMakeLists.txt" project/
  local start=$(date +%s)
  # Host code at -O0: a network's circuit and main are each a function of hundreds of thousands of
  # lines, which gcc takes hours to optimise. The host code only calls libheongpu.a (built
  # optimised), so the GPU pool's allocations do not change.
  ( cd project && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS_RELEASE="-O0 -DNDEBUG" \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      && cmake --build build -j "${SLURM_CPUS_PER_TASK:-4}" ) > build.log 2>&1 || { tail -n 20 build.log >&2; return 1; }
  local build_s=$(( $(date +%s) - start ))
  for run in $(seq 1 "$RUNS"); do
    local status=0
    start=$(date +%s)
    project/build/generated_fhe > "run_$run.log" 2>&1 || status=$?
    local sampled exact
    sampled=$(grep -o 'peak_gpu_memory_(MB): [0-9.]*' "run_$run.log" | awk '{print $2}' || true)
    exact=$(awk '/^GPROBE end/ {printf "%.3f", $4 / 1048576}' "run_$run.log")
    printf "%s\t%d\t%s\t%s\t%d\t%d\t%d\t%s\n" "$net" "$run" "${sampled:-NA}" "${exact:-NA}" $(( $(date +%s) - start )) \
      "$build_s" "$status" "${SLURM_JOB_ID:-local}" | tee -a "$OUT/nets/summary.tsv"
    [ "$status" -eq 0 ] || break
  done
  local ok=1
  for run in $(seq 1 "$RUNS"); do grep -q '^GPROBE end' "run_$run.log" 2>/dev/null || ok=0; done
  [ "$ok" -eq 1 ] && sha256sum "$net.json" | cut -d' ' -f1 > measured.sha256
  rm -rf project/build  # large; rebuilt from project/generated_fhe.cu if needed
  cd "$PROJ_ROOT"
}

for set in $SETS; do
  case "$set" in
    bench|train)
      states=$(make_states "$set")
      echo "== $set: $(wc -l < "$states") states ($(date +%T))"
      python3 scripts/measure_expression_gpu_memory.py "$states" --out "$OUT/$set" --runs "$RUNS"
      ;;
    probe)
      states=$(make_states bench)
      pattern=$(echo $PROBE_SOURCES | sed 's/ /|/g')
      grep -E ":(${pattern})_s[0-9]+$" "$states" > "$OUT/probe_states.txt"
      echo "== probe: $(wc -l < "$OUT/probe_states.txt") states of $PROBE_SOURCES ($(date +%T))"
      python3 scripts/measure_expression_gpu_memory.py "$OUT/probe_states.txt" --out "$OUT/probe" --runs 1 --probe_ops
      ;;
    nets)
      mkdir -p "$OUT/nets"
      [ -f "$OUT/nets/summary.tsv" ] || printf "network\trun\tsampled_peak_MB\texact_peak_MB\twall_s\tbuild_s\texit\tjob\n" > "$OUT/nets/summary.tsv"
      for net in $NETWORKS; do
        measure_network "$net" || { echo "== $net failed" >&2; cd "$PROJ_ROOT"; }
      done
      ;;
    *) echo "unknown set $set" >&2 ;;
  esac
done
echo "done $(date)"
