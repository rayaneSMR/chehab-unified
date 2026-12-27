#!/bin/bash
#SBATCH -p compute
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -J test-agent
#SBATCH -o test_env_agent.%j.log
#SBATCH -e test_env_agent.%j.log

# Tests of the environment of the single agent (RL/fhe_rl/env_agent.py): the six actions, their masks,
# the plan's memory and transfers, the rewards. No GPU, no training.
#
#   sbatch scripts/test_env_agent.sbatch
#   ENV_NAME=another_conda_env sbatch scripts/test_env_agent.sbatch

set -eo pipefail

if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
ENV_NAME=${ENV_NAME:-fhe-rl}
conda activate "$ENV_NAME" 2>/dev/null || conda activate "/scratch/${USER}/conda/envs/$ENV_NAME" 2>/dev/null \
  || { echo "the conda environment $ENV_NAME was not found. The existing ones:"; conda env list; exit 1; }

PROJ_ROOT="/scratch/${USER}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ_ROOT"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset FHE_RL_PLANNER FHE_RL_AGENT_REWARD
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"

echo "conda environment $ENV_NAME | $(command -v python3) | $(python3 --version 2>&1)"
# Everything the tests import, with the names of all the missing packages at once.
python3 - <<'PY' || exit 1
import importlib, sys
missing = []
for name in ("pytest", "numpy", "scipy", "yaml", "torch", "gymnasium"):
    try:
        importlib.import_module(name)
    except ImportError as e:
        missing.append(f"{name} ({e})")
if missing:
    sys.exit("missing in this environment: " + ", ".join(missing))
sys.path[:0] = ["RL", "RL/pytrs"]
import fhe_rl.env_agent                      # shows any other missing package
print("imports ok")
PY
if [ ! -f build/CMakeCache.txt ]; then
    echo "build/ is not configured: run cmake -S . -B build first."; exit 1
fi
source "$PROJ_ROOT/scripts/memory_states.sh"   # with_lock
with_lock "$PROJ_ROOT/build/.measure_lock.d" \
  cmake --build build --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

# Three independent parts at the same time.
OUT="$PROJ_ROOT/logs/test_env_agent.${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
run() { python3 -m pytest -p no:cacheprovider -q -rs -s --durations=5 "${@:2}" > "$OUT/$1.txt" 2>&1; }
run plan tests/test_agent_plan.py & A=$!
run env_heongpu tests/test_env_agent.py -k heongpu & B=$!
run env_lattigo tests/test_env_agent.py -k lattigo & C=$!
FAILED=0
for p in $A $B $C; do wait $p || FAILED=1; done

for part in plan env_heongpu env_lattigo; do
    echo; echo "=================== $part"
    tail -n 60 "$OUT/$part.txt" | cut -c1-400
done
echo
[ $FAILED = 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED: the full output is in $OUT"
echo "done $(date)"
exit $FAILED
