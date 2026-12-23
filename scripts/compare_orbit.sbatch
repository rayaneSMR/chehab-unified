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
  python3 -m venv "$ORBIT/venv"
  # Not requirements.txt: the restricted license bundled with its gurobipy 12.0.2 expired on 2026-11-23;
  # a later gurobipy bundles a later one (14.0.0: until 2028-11-29), enough for partitioned runs.
  "$ORBIT/venv/bin/pip" install -q networkx numpy matplotlib more-itertools joblib gurobipy
  "$ORBIT/venv/bin/python" -c "import gurobipy; print('gurobipy', gurobipy.gurobi.version())"
  exit 0
fi

[ -x "$ORBIT/venv/bin/python" ] || { echo "run SETUP=1 bash scripts/compare_orbit.sbatch first" >&2; exit 1; }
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
  ( cd "$ORBIT" && /usr/bin/time -f "orbit wall %e s" "$ORBIT/venv/bin/python" scripts/optimizer/orbit/run_orbit.py \
      --model "$model" --act "$act" --n 64 --Lm 16 --Sw 51 --threads "$CPUS" ) || echo "orbit failed on $name"
  mlir=$(find "$ORBIT/mlirs_output/orbit/$model/51/$act" -name "orbit_${name}_Lm16_Sw51_bypass_noqbp_comp_part.mlir" 2>/dev/null | head -1)
  log="${mlir%.mlir}.txt"
  estimate=$(grep -m1 "No Modswitch/Upscale Cost" "$log" 2>/dev/null | awk '{print $(NF-1)}')
  compile=$(grep -m1 "Orbit Compilation time" "$log" 2>/dev/null | grep -oE '[0-9.]+' | head -1)
  args=()
  [ -n "$mlir" ] && args=(--orbit "$mlir")
  ( cd "$PROJ_ROOT/RL" && python3 -m fhe_rl.orbit_input "$ORBIT/mlirs_input/$name.mlir" "$COSTS" "${args[@]}" --steps "$STEPS" ) \
    | tail -n +2 \
    | awk -F'\t' -v OFS='\t' -v name="$name" -v est="$estimate" -v comp="$compile" -v job="$JOB" \
        '{ $1 = name; if ($2 == "orbit") print $0, est, comp, job; else print $0, "", "", job; fflush() }' \
    | tee -a "$SUMMARY"
done
