#!/bin/bash
#SBATCH -p condo
#SBATCH -q c2
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -J audit-programs
#SBATCH -o audit_programs.%j.log
#SBATCH -e audit_programs.%j.err

# Audit of levels and bootstrapping on every backend (scripts/audit_programs.py):
#   old    the programs measured so far, as exported then (memory_validation/unified)
#   nets   the 12 networks exported again with the current compiler, on both backends
#   bench  the 69 CHEHAB benchmarks and $REWRITES random rewrites of each, on both backends
#   train  $SOURCES training expressions and $REWRITES random rewrites of each, on both backends
#
#   sbatch scripts/audit_programs.sbatch
#   SOURCES=500 REWRITES=30 sbatch scripts/audit_programs.sbatch
#
# Results: RL/fhe_rl/datasets/audit/<commit>/{old,nets,bench,train}.csv, summaries in the log.

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock

SOURCES=${SOURCES:-200}
REWRITES=${REWRITES:-20}
NETWORKS=${NETWORKS:-"conv2d cryptonets full_dnn mlp lola lenet resnet20_relu resnet20_silu resnet34_relu resnet34_silu resnet50_relu resnet50_silu alexnet"}
COMMIT=$(git rev-parse --short HEAD)
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/audit/$COMMIT"
mkdir -p "$OUT"
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $COMMIT | $(date)"

with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target veclang_runner dnn_tensor_benchmarks_runner_bin --parallel "${SLURM_CPUS_PER_TASK:-4}"

echo "== old: the programs measured so far"
python3 scripts/audit_programs.py --out "$OUT/old.csv" \
  --programs 'RL/fhe_rl/datasets/memory_validation/unified/*/*/*/program.json' \
             'RL/fhe_rl/datasets/memory_validation/unified/*/nets/*/*.json'

echo "== nets: exported with commit $COMMIT"
for backend in lattigo heongpu; do
  for net in $NETWORKS; do
    dir="$OUT/nets/$backend/$net"
    mkdir -p "$dir"
    ( cd "$dir" && "$PROJ_ROOT/build/benchmarks/dnn_tensor/dnn_tensor_benchmarks_runner_bin" --benchmark "$net" \
        --optimizer none --backend "$backend" --export-program "$dir/program.json" > export.log 2>&1 \
      && rm -rf heongpu lattigo he ) || echo "$backend $net: export failed ($(tail -n 1 "$dir/export.log"))"
  done
done
python3 scripts/audit_programs.py --out "$OUT/nets.csv" --label nets --programs "$OUT/nets/*/*/program.json"

echo "== bench: the CHEHAB benchmarks and $REWRITES rewrites of each"
python3 scripts/audit_programs.py --out "$OUT/bench.csv" --label bench \
  --dataset RL/fhe_rl/datasets/benchmarks.txt --sources 0 --rewrites "$REWRITES"

echo "== train: $SOURCES training expressions and $REWRITES rewrites of each"
python3 scripts/audit_programs.py --out "$OUT/train.csv" --label train \
  --dataset RL/fhe_rl/datasets/final_llm_dataset.txt --sources "$SOURCES" --rewrites "$REWRITES"

echo "done $(date)"
