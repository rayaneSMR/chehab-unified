#!/bin/bash
#SBATCH -p compute
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH -J orbit-joint
#SBATCH -o orbit_joint.%j.log
#SBATCH -e orbit_joint.%j.err

# Orbit against the joint placement on Orbit's own benchmarks and cost model.
#
# For each benchmark, Orbit (github.com/cmu-cryptosystems/Orbit) compiles its input MLIR at its sw51
# setting (N = 2^17, L_bts = 16, S_f = S_min = 2^51: the joint placement knows the scales Delta and Delta^2
# only), then RL/fhe_rl/orbit_input.py places the same input with the joint placement and prices both plans
# with Orbit's latency table by the same rules. Orbit's own estimate of its plan is recorded beside it.
# ReLU variants of AlexNet, SqueezeNet and VGG16 carry fixed bootstraps in their input, which the trace
# does not model yet; they are not in the default list.
#
# Setup, once, on a login node (it downloads):
#   SETUP=1 bash scripts/compare_orbit.sbatch
# Then:
#   sbatch scripts/compare_orbit.sbatch
#   BENCHES="ResNet:ReLU" STEPS=35 sbatch scripts/compare_orbit.sbatch
#
# Results: RL/fhe_rl/datasets/orbit_compare/summary.tsv; Orbit's outputs in build/orbit/mlirs_output/.

set -eo pipefail

NETID=${NETID:-$(whoami)}
PROJ_ROOT="/scratch/${NETID}/chehab-unified"
[ -d "$PROJ_ROOT" ] || PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORBIT="$PROJ_ROOT/build/orbit"
ORBIT_COMMIT=${ORBIT_COMMIT:-ec4c2a3ef98ef2f6811772c3834f3f27e1b2c6ad}

if [ "${SETUP:-0}" = 1 ]; then
  [ -d "$ORBIT/.git" ] || git clone https://github.com/cmu-cryptosystems/Orbit.git "$ORBIT"
  git -C "$ORBIT" checkout -q "$ORBIT_COMMIT"
  # Not requirements.txt: the restricted license bundled with gurobipy 12.0.x expired on 2026-11-23; 14.0
  # bundles one until 2028-11-29, enough for partitioned runs. gurobipy 14 needs Python 3.10 or later, so the
  # venv is made from the first such interpreter found (ORBIT_PYTHON to choose one).
  PY=${ORBIT_PYTHON:-}
  if [ -z "$PY" ]; then
    for c in python3.13 python3.12 python3.11 python3.10 python python3; do
      if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        PY=$(command -v "$c"); break
      fi
    done
  fi
  [ -n "$PY" ] || { echo "no Python 3.10 or later found: set ORBIT_PYTHON" >&2; exit 1; }
  echo "venv from $PY ($("$PY" --version))"
  rm -rf "$ORBIT/venv"
  "$PY" -m venv "$ORBIT/venv"
  "$ORBIT/venv/bin/pip" install -q --upgrade pip
  "$ORBIT/venv/bin/pip" install -q networkx numpy matplotlib more-itertools joblib "gurobipy>=14"
  # Fails here, not in the job, when the bundled license has expired.
  "$ORBIT/venv/bin/python" -c "import gurobipy as gp; gp.Model(); print('gurobipy', gp.gurobi.version())"
  exit 0
fi

[ -x "$ORBIT/venv/bin/python" ] || { echo "run SETUP=1 bash scripts/compare_orbit.sbatch first" >&2; exit 1; }
# The joint placement runs in the project's environment; Orbit in its own venv (below).
if [ -f "/share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate" ]; then
    source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
fi
conda activate /scratch/${USER}/conda/envs/chehabEnv 2>/dev/null || conda activate chehabEnv 2>/dev/null || true
JOINT_PY=$(command -v python3)
BENCHES=${BENCHES:-"ResNet:ReLU ResNet:SiLU SqueezeNet:SiLU VGG16:SiLU AlexNet:SiLU MobileNet:SiLU"}
STEPS=${STEPS:-0}
CPUS=${SLURM_CPUS_PER_TASK:-8}
JOB=${SLURM_JOB_ID:-local}
COSTS="$ORBIT/cost_models/profiled_LATTIGONEW_CPU64k_3_16.json"
OUT="$PROJ_ROOT/RL/fhe_rl/datasets/orbit_compare"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "benchmark\tplacer\tterms\tbootstraps\trescales\ttotal_s\tlower_s\tproved\tsolve_s\tapart_s\torbit_estimate_s\torbit_compile_s\tjob\n" > "$SUMMARY"

echo "node ${SLURMD_NODENAME:-$HOSTNAME} | job $JOB | commit $(git -C "$PROJ_ROOT" rev-parse --short HEAD) | orbit $(git -C "$ORBIT" rev-parse --short HEAD) | $(date)"

for bench in $BENCHES; do
  model=${bench%%:*}; act=${bench##*:}; name="${model}${act}64k"
  echo "== $name"
  # run_orbit.py starts its optimizer as "python3": the venv's bin first on PATH makes that the venv's Python.
  ( cd "$ORBIT" && export PATH="$ORBIT/venv/bin:$PATH" && /usr/bin/time -f "orbit wall %e s" python3 scripts/optimizer/orbit/run_orbit.py \
      --model "$model" --act "$act" --n 64 --Lm 16 --Sw 51 --threads "$CPUS" ) || echo "orbit failed on $name"
  mlir=$(find "$ORBIT/mlirs_output/orbit/$model/51/$act" -name "orbit_${name}_Lm16_Sw51_bypass_noqbp_comp_part.mlir" 2>/dev/null | head -1 || true)
  log="${mlir%.mlir}.txt"
  # Orbit's own estimate of its plan ("Final tdag latency: 4356.159 sec. (accurate estimation)") and its compile
  # time. Either may be missing if Orbit failed: never let that stop the job.
  estimate=$(grep -m1 "Final tdag latency" "$log" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
  compile=$(grep -m1 "Orbit Compilation time" "$log" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
  echo "orbit plan: ${mlir:-none} | estimate ${estimate:-none} s | compile ${compile:-none} s"
  args=()
  [ -n "$mlir" ] && args=(--orbit "$mlir")
  ( cd "$PROJ_ROOT/RL" && "$JOINT_PY" -m fhe_rl.orbit_input "$ORBIT/mlirs_input/$name.mlir" "$COSTS" "${args[@]}" --steps "$STEPS" ) \
    | tail -n +2 \
    | awk -F'\t' -v OFS='\t' -v name="$name" -v est="$estimate" -v comp="$compile" -v job="$JOB" \
        '{ $1 = name; if ($2 == "orbit") print $0, est, comp, job; else print $0, "", "", job; fflush() }' \
    | tee -a "$SUMMARY" || echo "joint failed on $name"
done
