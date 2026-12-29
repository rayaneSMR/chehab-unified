#!/bin/bash
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J install-plan
#SBATCH -o install_heongpu_plan.%j.log
#SBATCH -e install_heongpu_plan.%j.log

# HEonGPU 1.1.4 with the functions that a memory plan needs (scripts/patch_heongpu_cut_keys.py: load and free one key at a time),
# in ~/local/heongpu-plan. The HEonGPU already installed is not changed. To run once, before scripts/run_gpu_plans.sbatch.
#
#   sbatch scripts/install_heongpu_plan.sbatch

set -o pipefail
fail() { echo "INSTALL FAILED: $*"; exit 1; }
first() { for d in "$@"; do [ -n "$d" ] && [ -x "$d/bin/nvcc" ] && { echo "$d"; return; }; done; }
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$ROOT/scripts/patch_heongpu_cut_keys.py" ] || fail "submit this job from the root of the repository"
PREFIX=$HOME/local/heongpu-plan
[ -f "$PREFIX/lib/libheongpu.a" ] && { echo "INSTALL OK: already there"; exit 0; }
[ ! -e "$PREFIX" ] || fail "$PREFIX exists but is not complete: look at it, then remove it"
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate || fail "no central miniconda"
PYTHON=$(command -v python3)
ENV_PATH=$(first "$HEONGPU_ENV" "$HOME/.conda/envs/heongpuEnv" "/scratch/$USER/conda/envs/chehabEnv" "$HOME/.conda/envs/chehabEnv")
[ -n "$ENV_PATH" ] || fail "no conda environment with nvcc: set HEONGPU_ENV"
echo "node $(hostname) | environment $ENV_PATH | $(date)"
conda activate "$ENV_PATH" || fail "cannot activate $ENV_PATH"

# The usual installation, with the patch right after the download.
SETUP=$(mktemp); LOG=$ROOT/install_heongpu_plan.build.log
trap 'rm -f "$SETUP"' EXIT
sed "s|^cd heongpu\$|cd heongpu\n\"$PYTHON\" \"$ROOT/scripts/patch_heongpu_cut_keys.py\" .\ngrep -q '<tuple>' src/lib/host/ckks/cosine_approx.cu \|\| sed -i '1i #include <tuple>' src/lib/host/ckks/cosine_approx.cu|" "$ROOT/scripts/setup_heongpu.sh" > "$SETUP"
grep -q patch_heongpu_cut_keys "$SETUP" || fail "scripts/setup_heongpu.sh is not the one expected"
ENV_NAME=$ENV_PATH INSTALL_PREFIX=$PREFIX CUDA_ARCH=${CUDA_ARCH:-80} JOBS=${SLURM_CPUS_PER_TASK:-8} bash "$SETUP" > "$LOG" 2>&1
status=$?
grep "^patched" "$LOG"
if [ $status -ne 0 ] || [ ! -f "$PREFIX/lib/libheongpu.a" ]; then
  grep -nE -A5 "[Ee]rror|undefined reference" "$LOG" | head -60
  tail -n 15 "$LOG"
  [ -e "$PREFIX" ] && mv "$PREFIX" "$PREFIX.failed.$SLURM_JOB_ID"
  fail "build (exit $status), everything is in $LOG"
fi
echo "INSTALL OK | $PREFIX | $(date)"
