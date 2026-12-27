# Sourced by the jobs of the single agent, from the project root, after their #SBATCH lines: the conda
# environment ($ENV_NAME, default fhe_rl), the packages, the compiler and the C++ library it needs.
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
ENV_NAME=${ENV_NAME:-fhe_rl}
conda activate "$ENV_NAME" 2>/dev/null || conda activate "/scratch/${USER}/conda/envs/$ENV_NAME" 2>/dev/null \
  || { echo "the conda environment $ENV_NAME was not found. The existing ones:"; conda env list; exit 1; }
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset FHE_RL_PLANNER FHE_RL_AGENT_REWARD
echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job ${SLURM_JOB_ID:-local} | commit $(git rev-parse --short HEAD) | $(date)"
echo "conda environment $ENV_NAME | $(command -v python3) | $(python3 --version 2>&1)"

# Everything the agent imports, with the names of all the missing packages at once.
python3 - <<'PY' || exit 1
import importlib, sys
missing = []
for name in ("pytest", "numpy", "scipy", "yaml", "pandas", "sklearn", "torch", "torch_geometric", "gymnasium", "stable_baselines3"):
    try:
        importlib.import_module(name)
    except ImportError as e:
        missing.append(f"{name} ({e})")
if missing:
    sys.exit("missing in this environment: " + ", ".join(missing))
sys.path[:0] = ["RL", "RL/pytrs"]
import fhe_rl.policy_agent                   # shows any other missing package
print("imports ok")
PY

[ -f build/CMakeCache.txt ] || { echo "build/ is not configured: run cmake -S . -B build first."; exit 1; }
source scripts/memory_states.sh              # with_lock
with_lock "$PWD/build/.measure_lock.d" cmake --build build --target veclang_runner --parallel "${SLURM_CPUS_PER_TASK:-4}"

# The compiler, built with a recent GCC, needs a more recent libstdc++ than the system's: that of the conda
# environment, else the GCC's own. compiled_memory.py hides the compiler's errors: they are shown here.
RUNNER="$PWD/build/RL/veclang_runner/veclang_runner"
starts() { "$RUNNER" --serve 1 1 1 < /dev/null; }
if ! starts 2> /dev/null; then
    CXX=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' build/CMakeCache.txt)
    OLD_PATH=${LD_LIBRARY_PATH:-}
    for lib in "$CONDA_PREFIX/lib" "$(dirname "$("$CXX" -print-file-name=libstdc++.so.6)")"; do
        [ -e "$lib/libstdc++.so.6" ] || continue
        export LD_LIBRARY_PATH="$lib${OLD_PATH:+:$OLD_PATH}"
        if starts 2> /dev/null; then echo "libstdc++ from $lib"; break; fi
    done
fi
starts || { echo "the compiler does not start in $ENV_NAME:"; ldd "$RUNNER" || true; exit 1; }
echo "the compiler starts"
