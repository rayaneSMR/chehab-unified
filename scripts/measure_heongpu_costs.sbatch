#!/bin/bash
#SBATCH -p nvidia
#SBATCH -q c2
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J heongpu-costs
#SBATCH -o heongpu_costs.%j.log
#SBATCH -e heongpu_costs.%j.err

# GPU costs assumed by the memory-aware bootstrapping simulation (see
# benchmarks/memory_costs/heongpu_costs/generated_fhe.cu): bootstrap, rotation, transfers, overlap.
# Needs HEonGPU 1.1.4 in $HEONGPU_DIR, built for the GPU the job gets (scripts/setup_heongpu.sh). The compilers
# are the ones of a HEonGPU build tree, else those of a conda environment, else the cluster's modules.
#
#   HEONGPU_ENV=$HOME/.conda/envs/heongpuEnv HEONGPU_DIR=$HOME/local/heongpu-multi sbatch --gres=gpu:a100:1 scripts/measure_heongpu_costs.sbatch
#
# An argument picks another program of benchmarks/memory_costs, for example merged_bootstrap (is it faster to merge a
# layer into a bootstrap?). If its folder has a runs.txt, the program runs once per line, with the line as arguments.
#
# Result: benchmarks/memory_costs/<program>/costs_<gpu>_<job>.tsv

set -o pipefail
type module >/dev/null 2>&1 || source /etc/profile

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
DIR="$ROOT/benchmarks/memory_costs/${1:-heongpu_costs}"
export TEST_DIR="$DIR"
[ -f "$DIR/generated_fhe.cu" ] || { echo "submit this job from the repository root" >&2; exit 1; }
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate 2>/dev/null
conda activate "${HEONGPU_ENV:-/scratch/${USER}/conda/envs/chehabEnv}" 2>/dev/null || conda activate chehabEnv 2>/dev/null
ENV_DIR=$CONDA_PREFIX
export HEONGPU_DIR=${HEONGPU_DIR:-$HOME/local/heongpu-conda}
[ -d "$HEONGPU_DIR" ] || { echo "HEONGPU_DIR=$HEONGPU_DIR does not exist" >&2; exit 1; }
CUDA_ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
# HEonGPU only runs on the GPUs it was built for; the check is skipped if its architectures cannot be read.
ARCHS=$(strings -a "$HEONGPU_DIR/lib/libheongpu.a" 2>/dev/null | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' ')
[ -z "$ARCHS" ] || [[ " $ARCHS" == *" sm_$CUDA_ARCH "* ]] || { echo "HEonGPU is built for $ARCHS, not sm_$CUDA_ARCH" >&2; exit 1; }
echo "node $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) | HEonGPU $HEONGPU_DIR ($ARCHS)"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$DIR"/generated_fhe.cu $(ls "$DIR"/*.hpp 2>/dev/null) "$ROOT/benchmarks/box_blur/heongpu/CMakeLists.txt" "$WORK/"

# build <name> <nvcc> <g++> <gcc>: stops at the first set of compilers that works.
build() {
  [ -x "$2" ] && [ -x "$3" ] && [ -x "$4" ] || { echo "compilers $1: not found (nvcc '$2', g++ '$3')"; return 1; }
  echo "compilers $1: $2 with $3"
  rm -rf "$WORK/build"
  if cmake -S "$WORK" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
       -DCMAKE_CUDA_COMPILER="$2" -DCMAKE_CUDA_HOST_COMPILER="$3" -DCMAKE_CXX_COMPILER="$3" -DCMAKE_C_COMPILER="$4" \
       > "$WORK/log" 2>&1 && cmake --build "$WORK/build" -j "${SLURM_CPUS_PER_TASK:-4}" >> "$WORK/log" 2>&1; then
    echo "compilers $1: built"; return 0
  fi
  { echo "--- compilers $1 failed"; grep -nE -A4 "[Ee]rror|undefined reference" "$WORK/log" | head -40; } >&2
  return 1
}
cached() { sed -n "s/^$2:[A-Z]*=//p" "$1" | head -1; }

compile() {
  local cache env mods
  if [ -x "$ENV_DIR/bin/nvcc" ]; then
    build "of $ENV_DIR" "$ENV_DIR/bin/nvcc" "$ENV_DIR/bin/x86_64-conda-linux-gnu-g++" "$ENV_DIR/bin/x86_64-conda-linux-gnu-gcc"; return
  fi
  for cache in "$HOME"/heongpu*/build/CMakeCache.txt /scratch/"$USER"/*/build/CMakeCache.txt; do
    grep -q "^CMAKE_CUDA_COMPILER:" "$cache" 2>/dev/null && grep -qi heongpu "$cache" || continue
    build "of $cache" "$(cached "$cache" CMAKE_CUDA_COMPILER)" "$(cached "$cache" CMAKE_CXX_COMPILER)" "$(cached "$cache" CMAKE_C_COMPILER)" && return
  done
  for mods in "gcc/11.5.0 cuda/12.2.0" "gcc cuda/12.2.0" "gcc cuda"; do
    module load $mods 2>/dev/null
    build "of modules $mods" "$(command -v nvcc)" "$(command -v g++)" "$(command -v gcc)" && return
    module unload $mods 2>/dev/null
  done
  module avail cuda 2>&1 | tail -15 >&2
  return 1
}
compile || { echo "no compilers could build the program" >&2; exit 1; }

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' /' '__')
OUT="$DIR/costs_${GPU}_${SLURM_JOB_ID:-local}.tsv"
COLUMNS_="name level_or_MB median unit"
if [ -f "$DIR/runs.txt" ]; then
  COLUMNS_=$(sed -n 's/^# columns: //p' "$DIR/runs.txt")
  status=0
  while read -r -a args; do
    [ "${#args[@]}" -gt 0 ] && [[ "${args[0]}" != \#* ]] || continue
    # One process per line: a variant that does not fit in the GPU's memory does not stop the others.
    "$WORK/build/generated_fhe" "${args[@]}" < /dev/null | tee -a "$WORK/run.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { status=1; echo "failed: ${args[*]}" >&2; }
  done < "$DIR/runs.txt"
else
  "$WORK/build/generated_fhe" | tee "$WORK/run.log"
  status=${PIPESTATUS[0]}
fi
{
  echo "# $(nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | head -1) | exit $status"
  echo "$COLUMNS_" | tr ' ' '\t'
  grep '^COST' "$WORK/run.log" | cut -f2-
} > "$OUT"
echo "results: $OUT (exit $status)"
exit "$status"
