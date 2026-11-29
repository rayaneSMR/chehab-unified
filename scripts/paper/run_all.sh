#!/usr/bin/env bash
# Reproduce all the figures and tables of the paper from the committed results.
#   scripts/paper/run_all.sh [OUT_DIR]          (default: paper_outputs/)
# Writes OUT_DIR/figures/*, OUT_DIR/tables/*.tex and OUT_DIR/numbers.txt (the numbers of the text).
# Extra inputs not in the repository can be passed through the environment:
#   KEYSEL_PASSES="--pass 1=<k1.csv> --pass 2=<k2.csv> --pass 3=<k3.csv>"   CHEHAB RL with the key selection pass
#   MO_RUN9=<bisection_unified_missing_19348949.xlsx>                       bisection run on the 9 missing benchmarks
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-paper_outputs}"
PY="${PYTHON:-python}"
mkdir -p "$OUT"
: > "$OUT/numbers.txt"

run() {
  echo "==================== $1" | tee -a "$OUT/numbers.txt"
  "$PY" "scripts/paper/$1.py" --out "$OUT" "${@:2}" 2>&1 | tee -a "$OUT/numbers.txt"
}

# shellcheck disable=SC2086
run fig_keyselection ${KEYSEL_PASSES:-}
run fig_coyote
run fig_joint_vs_separated
run fig_tradeoff_evolution
run tab_mo_quality ${MO_RUN9:+--run9 "$MO_RUN9"}
run fig_noise_distribution
run tab_near_threshold
run tab_ablation_constraint
echo "Outputs in $OUT/ (numbers of the text in $OUT/numbers.txt)"
