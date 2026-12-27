#!/bin/bash
#SBATCH -p nvidia
#SBATCH -q c2
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J gpu-latency
#SBATCH -o gpu_latency.%j.log
#SBATCH -e gpu_latency.%j.err

# Real latency of 114 generated HEonGPU programs (17 families, several versions of each; see manifest.csv).
# Question: does the latency model rank the versions of one program as the GPU does?
# Submit from this folder. LIMIT=4 times only the first 4 programs, as a test:
#
#   sbatch --export=ALL,LIMIT=4 -t 00:30:00 gpu_latency.sbatch
#   sbatch gpu_latency.sbatch
#
# Needs HEonGPU 1.1.4 (scripts/setup_heongpu.sh). HEONGPU_DIR and HEONGPU_ENV replace the places searched below.
# Result: results/times_<gpu>_<job>.csv. The programs are already generated: the compiler is not built here.

set -o pipefail
ulimit -c 0   # no core files
type module >/dev/null 2>&1 || source /etc/profile
DIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$DIR/src" ] || { echo "submit this job from its own folder" >&2; exit 1; }
first() { for d in "$@"; do [ -n "$d" ] && [ -d "$d" ] && { echo "$d"; return; }; done; }
HEONGPU_DIR=$(first "$HEONGPU_DIR" "$HOME/local/heongpu-multi" "$HOME/local/heongpu-conda"); export HEONGPU_DIR
ENV_PATH=$(first "$HEONGPU_ENV" "$HOME/.conda/envs/heongpuEnv" "/scratch/$USER/conda/envs/chehabEnv")
[ -n "$HEONGPU_DIR" ] || { echo "HEonGPU not found: set HEONGPU_DIR" >&2; exit 1; }
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate 2>/dev/null
[ -n "$ENV_PATH" ] && conda activate "$ENV_PATH" 2>/dev/null
CUDA_ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' /' '__')
echo "node $(hostname) | $GPU | HEonGPU $HEONGPU_DIR | environment ${ENV_PATH:-none} | $(date)"

WORK=$(mktemp -d) || exit 1
trap 'rm -rf "${WORK:?}"' EXIT
mkdir -p "$DIR/results"
OUT="$DIR/results/times_${GPU}_${SLURM_JOB_ID:-local}.csv"
echo "file,process,first_ms,median_later_ms,fastest_later_ms,mean_ms,keys_ms,exit" > "$OUT"

# configure <folder> <nvcc> <g++> <gcc>: a new build folder, which holds the first program.
configure() {
  mkdir -p "$1" && cp "$DIR/CMakeLists.txt" "$1/" && cp "$DIR/src/${FILES[0]}" "$1/generated_fhe.cu" &&
    cmake -S "$1" -B "$1/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      -DCMAKE_CUDA_COMPILER="$2" -DCMAKE_CUDA_HOST_COMPILER="$3" -DCMAKE_CXX_COMPILER="$3" -DCMAKE_C_COMPILER="$4" > "$1/log" 2>&1
}
# compile <folder> <file>
compile() {
  rm -f "$1/build/generated_fhe"
  cp "$DIR/src/$2" "$1/generated_fhe.cu"
  cmake --build "$1/build" -j 2 > "$1/log" 2>&1 && [ -x "$1/build/generated_fhe" ]
}
value() { sed -n "s/^$1_(ms): //p" "$WORK/run" | tail -1; }
cached() { sed -n "s/^$2:[A-Z]*=//p" "$1" | head -1; }

FILES=($(ls "$DIR/src"))
[ -n "$LIMIT" ] && FILES=("${FILES[@]:0:$LIMIT}")

# The first set of compilers that builds the first program is kept.
tried=0
try() {
  [ -x "$2" ] && [ -x "$3" ] && [ -x "$4" ] || return 1
  tried=$((tried + 1))
  local folder="$WORK/try$tried"
  if configure "$folder" "$2" "$3" "$4" && compile "$folder" "${FILES[0]}"; then
    echo "compilers: $1"
    TOOLS=("$2" "$3" "$4")
    return 0
  fi
  echo "--- compilers $1 failed:" >&2
  grep -nE -A3 "[Ee]rror|undefined" "$folder/log" | head -20 >&2
  return 1
}
find_compilers() {
  local e=$CONDA_PREFIX cache mods
  try "of $e" "$e/bin/nvcc" "$e/bin/x86_64-conda-linux-gnu-g++" "$e/bin/x86_64-conda-linux-gnu-gcc" && return
  for cache in "$HOME"/heongpu*/build/CMakeCache.txt /scratch/"$USER"/*/build/CMakeCache.txt; do
    grep -q "^CMAKE_CUDA_COMPILER:" "$cache" 2>/dev/null && grep -qi heongpu "$cache" || continue
    try "of $cache" "$(cached "$cache" CMAKE_CUDA_COMPILER)" "$(cached "$cache" CMAKE_CXX_COMPILER)" "$(cached "$cache" CMAKE_C_COMPILER)" && return
  done
  for mods in "gcc/11.5.0 cuda/12.2.0" "gcc cuda/12.2.0" "gcc cuda"; do
    module load $mods 2>/dev/null
    try "of modules $mods" "$(command -v nvcc)" "$(command -v g++)" "$(command -v gcc)" && return
    module unload $mods 2>/dev/null
  done
  return 1
}
find_compilers || { echo "no compilers could build the first program" >&2; exit 1; }

SLOTS=4
for ((s = 0; s < SLOTS; s++)); do
  configure "$WORK/slot$s" "${TOOLS[@]}" || { echo "configuration failed" >&2; exit 1; }
done

# Four programs are built at the same time; then they are timed one by one, with no build running.
failed=0
for ((i = 0; i < ${#FILES[@]}; i += SLOTS)); do
  for ((s = 0; s < SLOTS; s++)); do
    f=${FILES[$((i + s))]}
    [ -n "$f" ] || continue
    ( rm -f "$WORK/slot$s/ok"; compile "$WORK/slot$s" "$f" && touch "$WORK/slot$s/ok" ) &
  done
  wait
  for ((s = 0; s < SLOTS; s++)); do
    f=${FILES[$((i + s))]}
    [ -n "$f" ] || continue
    if [ ! -f "$WORK/slot$s/ok" ]; then
      echo "$f,,,,,,,build failed" >> "$OUT"
      failed=$((failed + 1))
      echo "--- $f: build failed" >&2
      tail -5 "$WORK/slot$s/log" >&2
      continue
    fi
    # Three processes; in each one the program runs 20 times, always from fresh copies of its inputs.
    for run in 1 2 3; do
      timeout 300 "$WORK/slot$s/build/generated_fhe" --repetitions 20 > "$WORK/run" 2>&1 < /dev/null
      e=$?
      echo "$f,$run,$(value first_run),$(value median_later_run),$(value fastest_later_run),$(value circuit_execution_time),$(value galois_keys_generation_time),$e" >> "$OUT"
      if [ "$e" -ne 0 ]; then
        failed=$((failed + 1))
        echo "--- $f: exit $e" >&2
        tail -3 "$WORK/run" >&2
        break
      fi
    done
  done
  n=$((i + SLOTS)); [ "$n" -gt "${#FILES[@]}" ] && n=${#FILES[@]}
  echo "$n / ${#FILES[@]} programs | $(date +%T)"
done
echo "done | failures: $failed | $OUT"
