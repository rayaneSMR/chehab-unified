#!/bin/bash
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J lattigo-speed
#SBATCH -o lattigo_speed.%j.log
#SBATCH -e lattigo_speed.%j.log

# Speed of each Lattigo operation on a compute node, for the parameters of the 14 test programs, against the cost model
# (scripts/lattigo_speed.py). It uses benchmarks/memory_costs/oplatency, unchanged. The trainings are not concerned.
#
#   (cd benchmarks/memory_costs && go mod download)          once, on the login node: the compute nodes may have no internet
#   sbatch scripts/measure_lattigo_speed.sbatch

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
ROOT=$PWD
FILE=benchmarks/memory_costs/oplatency/test_programs.json
[ -f "$FILE" ] || { echo "submit this job from the root of the repository"; exit 1; }
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate 2>/dev/null
module load go 2>/dev/null || true
export PATH="/share/apps/NYUAD5/go/1.25.4/bin:$PATH"
command -v go >/dev/null || { echo "go was not found"; exit 1; }
echo "node $(hostname) |$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2) | $(go version) | $(date)"
uptime

OUT="logs/lattigo_speed/$(hostname -s)_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "${WORK:?}"' EXIT
export GOCACHE="$WORK/cache"
# In a copy: go could complete go.mod and go.sum, and the next git pull would be refused.
cp -r benchmarks/memory_costs/go.mod benchmarks/memory_costs/go.sum benchmarks/memory_costs/oplatency "$WORK/"
( cd "$WORK" && GOFLAGS=-mod=mod go build -o measure ./oplatency ) || { echo "BUILD FAILED. On the login node: (cd benchmarks/memory_costs && go mod download), then submit again"; exit 1; }
echo "built | $(date +%T)"

for name in $(python3 scripts/lattigo_speed.py exports "$FILE" "$OUT"); do
  "$WORK/measure" "$OUT/$name.json" "${SAMPLES:-101}" 0 > "$OUT/$name.tsv" || { echo "$name failed"; rm -f "$OUT/$name.tsv"; }
  echo "$name measured | $(date +%T)"
done
uptime
python3 scripts/lattigo_speed.py report "$FILE" "$OUT"
echo "done $(date) | $ROOT/$OUT"
