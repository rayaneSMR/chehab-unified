#!/bin/bash
#SBATCH -p nvidia
#SBATCH -q c2
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J gpu-plans
#SBATCH -o gpu_plans.%j.log
#SBATCH -e gpu_plans.%j.log

# Runs on a real GPU the programs made by scripts/gpu_plans.py: their time and memory with their memory plan, against the predictions.
# First: sbatch scripts/install_heongpu_plan.sbatch (once).
#
#   sbatch scripts/run_gpu_plans.sbatch                                            the first set: 3 versions of dot_product_3, 3 plans
#   PROGRAMS=experiments_reproduction/gpu_plans/OTHER sbatch scripts/run_gpu_plans.sbatch
#
# Results: gpu_plans.JOB.log, and the folder of the programs, results_<gpu>_<job>.csv.

set -o pipefail
ulimit -c 0   # no core files
type module >/dev/null 2>&1 || source /etc/profile
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
DIR="$ROOT/${PROGRAMS:-experiments_reproduction/gpu_plans/first}"
[ -d "$DIR/src" ] && [ -f "$ROOT/scripts/gpu_plans.py" ] || { echo "submit this job from the root of the repository; $DIR/src must exist"; exit 1; }
first() { for d in "$@"; do [ -n "$d" ] && [ -d "$d" ] && { echo "$d"; return; }; done; }
export HEONGPU_DIR=${HEONGPU_DIR:-$HOME/local/heongpu-plan}
grep -q cut_on_host "$HEONGPU_DIR/include/HEonGPU-1.1/heongpu/host/ckks/evaluationkey.cuh" 2>/dev/null || { echo "$HEONGPU_DIR has no HEonGPU with memory plans: sbatch scripts/install_heongpu_plan.sbatch"; exit 1; }
ENV_PATH=$(first "$HEONGPU_ENV" "$HOME/.conda/envs/heongpuEnv" "/scratch/$USER/conda/envs/chehabEnv" "$HOME/.conda/envs/chehabEnv")
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate 2>/dev/null
PYTHON=$(command -v python3)
[ -n "$ENV_PATH" ] && conda activate "$ENV_PATH" 2>/dev/null
CUDA_ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' /' '__')
echo "node $(hostname) | $GPU | HEonGPU $HEONGPU_DIR | environment ${ENV_PATH:-none} | commit $(git -C "$ROOT" rev-parse --short HEAD) | $(date)"

WORK=$(mktemp -d) || exit 1
trap 'rm -rf "${WORK:?}"' EXIT
OUT="$DIR/results_${GPU}_${SLURM_JOB_ID:-local}.csv"
echo "file,process,first_ms,median_later_ms,fastest_later_ms,peak_mb,setup_peak_mb,max_error,exit" > "$OUT"

# configure <folder> <nvcc> <g++> <gcc>: a new build folder, which holds the first program.
configure() {
  mkdir -p "$1" && cp "$ROOT/benchmarks/box_blur/heongpu/CMakeLists.txt" "$1/" && sed "s|@FOLDER@|$DIR/src|" "$DIR/src/${FILES[0]}" > "$1/generated_fhe.cu" &&
    cmake -S "$1" -B "$1/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      -DCMAKE_CUDA_COMPILER="$2" -DCMAKE_CUDA_HOST_COMPILER="$3" -DCMAKE_CXX_COMPILER="$3" -DCMAKE_C_COMPILER="$4" > "$1/log" 2>&1
}
# compile <folder> <file>
compile() {
  rm -f "$1/build/generated_fhe"
  sed "s|@FOLDER@|$DIR/src|" "$DIR/src/$2" > "$1/generated_fhe.cu"
  cmake --build "$1/build" -j 2 > "$1/log" 2>&1 && [ -x "$1/build/generated_fhe" ]
}
value() { sed -n "s/^$1: //p" "$WORK/run" | tail -1; }
cached() { sed -n "s/^$2:[A-Z]*=//p" "$1" | head -1; }

FILES=($(cd "$DIR/src" && ls *.cu))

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
  echo "--- compilers $1 failed:"
  grep -nE -A3 "[Ee]rror|undefined" "$folder/log" | head -20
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
find_compilers || { echo "no compilers could build the first program"; exit 1; }

SLOTS=4
for ((s = 0; s < SLOTS; s++)); do
  configure "$WORK/slot$s" "${TOOLS[@]}" || { echo "configuration failed"; exit 1; }
done

# measure <program> <file> <number of the run>: one process, 200 runs of the program in it.
measure() {
  timeout 600 "$1" --repetitions "${REPETITIONS:-200}" > "$WORK/run" 2>&1 < /dev/null
  local e=$? error
  error=$(sed -n 's/.*"max_abs_error":\([^,]*\),.*/\1/p' "$WORK/run" | tail -1)
  echo "$2,$3,$(value 'plan_first_(ms)'),$(value 'plan_median_later_(ms)'),$(value 'plan_fastest_later_(ms)'),$(value 'plan_peak_(MB)'),$(value 'setup_peak_(MB)'),$error,$e" >> "$OUT"
  [ "$e" -eq 0 ] && return 0
  failed=$((failed + 1))
  echo "--- $2: exit $e"
  tail -5 "$WORK/run"
  return 1
}
# Four programs are built at the same time; then they run one by one, with no build running. The second and the third run of each
# come after all the first ones: the machine is shared, and a slow moment must not touch the three runs of the same program.
failed=0
LATER=()
mkdir "$WORK/bin"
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
      echo "$f,,,,,,,,build failed" >> "$OUT"
      failed=$((failed + 1))
      echo "--- $f: build failed"
      grep -nE -A3 "[Ee]rror|undefined" "$WORK/slot$s/log" | head -20
      continue
    fi
    exe="$WORK/slot$s/build/generated_fhe"
    measure "$exe" "$f" 1 || continue
    if [ "$(df -Pk "$WORK" | awk 'NR==2{print $4}')" -gt 5000000 ] && mv "$exe" "$WORK/bin/$f"; then
      LATER+=("$f")
    else                                       # the disk is nearly full: now
      measure "$exe" "$f" 2 && measure "$exe" "$f" 3
    fi
  done
  n=$((i + SLOTS)); [ "$n" -gt "${#FILES[@]}" ] && n=${#FILES[@]}
  echo "$n / ${#FILES[@]} programs | $(date +%T)"
done
for run in 2 3; do
  for f in "${LATER[@]}"; do
    [ -f "$WORK/bin/$f" ] || continue
    measure "$WORK/bin/$f" "$f" "$run" || rm -f "$WORK/bin/$f"
  done
  echo "run $run of the ${#LATER[@]} programs | $(date +%T)"
done
echo
"$PYTHON" "$ROOT/scripts/gpu_plans.py" report "$DIR" "$OUT"
echo "done | failures: $failed | $OUT"
