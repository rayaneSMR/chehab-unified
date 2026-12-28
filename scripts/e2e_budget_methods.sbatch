#!/bin/bash
#SBATCH -p compute
#SBATCH --time=48:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH -J budget-e2e
#SBATCH -o logs/budget_e2e.%j.log
#SBATCH -e logs/budget_e2e.%j.err

# End-to-end comparison of the budget methods on the 46 CHEHAB benchmarks (the instances of benchmarks/ that
# run_benchmarks_unified.py runs, written by scripts/extract_chehab_benchmarks.py), encrypted with Lattigo (CKKS):
#   1. each policy rewrites each benchmark at every budget (RL/fhe_rl/compare_budget_methods.py);
#   2. every distinct program, the benchmarks as written included, is compiled, built, and run alone on the
#      node $RUNS times, 3 by default (scripts/measure_expression_memory.py);
#   3. execution time, peak RAM, rotation keys and C_exec against the benchmark as written, the budgets met by
#      the measured peak, and the better method (scripts/e2e_budget_methods.py).
#
#   sbatch --export=ALL,A=<job>[:<job>...],D=<job>[:<job>...] scripts/e2e_budget_methods.sbatch
#
# A, B, C, D, STEP, PAYOFF, FHE_RL_*: as in scripts/compare_budget_multipliers.sbatch.
#   BUDGETS=<b>:<b>...  amounts of memory, with their unit. Default 48MB:64MB:80MB:96MB:112MB: the multiples of
#                       16 MB at which at least one benchmark starts too big and can be rewritten to fit
#   RANGE="lo hi" POINTS=<n>  budgets relative to each program's starting peak instead
#   DATASET=<file>      other programs, with their payoff table in PAYOFF (made if it does not exist)
#   PREF="speed keys"   the preference the policies run at (default "1 0", speed only)
#   OUT=<directory>     of an interrupted run: the policies' results in it are kept, the measurements redone
# The two trees of depth 10 with 1,024 inputs take minutes per run; the programs run from the shortest to the
# longest, so if the time runs out the rest is measured, and its tables come from
#   python scripts/e2e_budget_methods.py report RL/eval/budget_e2e_<job>
# Results: RL/eval/budget_e2e_<job>/ (e2e.csv: one line per model, benchmark and budget), the tables at the
# end of the log. Run `cd benchmarks/memory_costs && go mod download` once on a login node first.

set +u
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
set -euo pipefail
command -v go >/dev/null || { echo "go not found" >&2; exit 1; }
export PYTHONUNBUFFERED=1 GOFLAGS=-mod=mod

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT/RL" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export PYTHONPATH="$PROJ_ROOT/RL:$PROJ_ROOT/RL/pytrs:${PYTHONPATH:-}"
export GOCACHE="$PROJ_ROOT/.gocache"
export FHE_RL_EXTRA_RULES=${FHE_RL_EXTRA_RULES:-rules_depth.txt}
export FHE_RL_EXEC_COST=${FHE_RL_EXEC_COST:-compiled}
export FHE_RL_NO_REVISIT=${FHE_RL_NO_REVISIT:-0}

METHODS=()
for m in A B C D; do
    if [ -n "${!m:-}" ]; then METHODS+=(--method "$m=${!m}"); fi
done
[ ${#METHODS[@]} -gt 0 ] || { echo "set A, B, C or D to the jobs of that method" >&2; exit 1; }
PREF=${PREF:-"1 0"}
if [ -n "${RANGE:-}" ]; then GRID=(--range "${RANGE/ /,}" --points "${POINTS:-8}")
else GRID=(--budgets "${BUDGETS:-48MB:64MB:80MB:96MB:112MB}"); fi
CPUS=${SLURM_CPUS_PER_TASK:-4}
OUT=${OUT:-RL/eval/budget_e2e_${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
echo "budget e2e: ${METHODS[*]} | node ${SLURMD_NODENAME:-$HOSTNAME} | commit $(git rev-parse --short HEAD) | $(date)"

# The lowest memory a rewrite reaches, per benchmark: which budgets can be met at all.
DATASET=$(realpath "${DATASET:-RL/fhe_rl/datasets/chehab_benchmarks.txt}")
PAYOFF=$(realpath -m "${PAYOFF:-RL/fhe_rl/datasets/payoff_depth/chehab_benchmarks.csv}")
if [ ! -s "$PAYOFF" ]; then
    echo "== payoff table of $DATASET =="
    mkdir -p "$(dirname "$PAYOFF")"
    python scripts/payoff_table.py "$DATASET" --out "$PAYOFF.$$" --width 8 --workers "$CPUS" > "$OUT/payoff.log" 2>&1 \
        || { tail -20 "$OUT/payoff.log" >&2; exit 1; }
    mv "$PAYOFF.$$" "$PAYOFF"
fi

echo "== 1. the policies =="
( cd RL && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u -m fhe_rl.compare_budget_methods "${METHODS[@]}" \
    --step "${STEP:-auto}" "${GRID[@]}" --preference "${PREF/ /,}" \
    --dataset "$DATASET" --payoff "$PAYOFF" \
    --workers "$CPUS" --out "$OUT" )

echo; echo "== 2. the encrypted runs, $(date) =="
python scripts/e2e_budget_methods.py collect "$OUT"
python -u scripts/measure_expression_memory.py "$OUT/programs.txt" --out "$OUT/measured" --runs "${RUNS:-3}" \
    --jobs "$CPUS" > "$OUT/measure.log" 2>&1 || { tail -20 "$OUT/measure.log" >&2; exit 1; }

echo; echo "== 3. measured results, $(date) =="
python scripts/e2e_budget_methods.py report "$OUT"
echo "done $(date)"
