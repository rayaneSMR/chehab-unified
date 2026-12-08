# Sourced by the measurement jobs of the unified memory model (measure_unified_*.sbatch), from the
# project root. make_states <set> prints the path of the states file of <set>, generating it once:
#   bench  random walks from the 69 CHEHAB benchmarks
#   train  random walks from 50 expressions of the training set
# Walks of 40 rewrites keeping steps 0, 10, 20 and 40, with seed 0 (scripts/random_walk_states.py):
# the Lattigo and HEonGPU jobs measure the same states. A lock lets them start together.

make_states() {
  local dir="$PWD/RL/fhe_rl/datasets/memory_validation/unified/states"
  local file="$dir/$1.txt"
  mkdir -p "$dir"
  (
    flock 9
    if [ ! -s "$file" ]; then
      case "$1" in
        bench) python3 scripts/random_walk_states.py RL/fhe_rl/datasets/benchmarks.txt --out "$file.tmp" >&2 ;;
        train) python3 scripts/random_walk_states.py RL/fhe_rl/datasets/final_llm_dataset.txt --sources 50 \
                 --out "$file.tmp" >&2 ;;
        *) echo "unknown states set $1" >&2; exit 1 ;;
      esac
      mv "$file.tmp" "$file"
    fi
  ) 9>"$dir/.lock" || return 1
  echo "$file"
}
