# Sourced by the measurement jobs of the unified memory model (measure_unified_*.sbatch), from the
# project root. make_states <set> prints the path of the states file of <set>, generating it once:
#   bench  random walks from the 69 CHEHAB benchmarks
#   train  random walks from 50 expressions of the training set
# Walks of 40 rewrites keeping steps 0, 10, 20 and 40, with seed 0 (scripts/random_walk_states.py):
# the Lattigo and HEonGPU jobs measure the same states.

# with_lock <dir> <command...>: runs the command while holding <dir> as a lock. Jobs that start together
# run on different nodes, where flock on the shared file system does not exclude each other; mkdir is
# atomic across nodes. A lock older than 2 hours is left by a killed job and is taken over.
with_lock() {
  local lock=$1 rc=0
  shift
  until mkdir "$lock" 2>/dev/null; do
    [ -n "$(find "$lock" -maxdepth 0 -mmin +120 2>/dev/null)" ] && rmdir "$lock" 2>/dev/null
    sleep 5
  done
  "$@" || rc=$?
  rmdir "$lock"
  return $rc
}

generate_states() {
  local file=$2
  [ -s "$file" ] && return 0
  case "$1" in
    bench) python3 scripts/random_walk_states.py RL/fhe_rl/datasets/benchmarks.txt --out "$file.tmp" >&2 ;;
    train) python3 scripts/random_walk_states.py RL/fhe_rl/datasets/final_llm_dataset.txt --sources 50 \
             --out "$file.tmp" >&2 ;;
    *) echo "unknown states set $1" >&2; return 1 ;;
  esac
  mv "$file.tmp" "$file"
}

make_states() {
  local dir="$PWD/RL/fhe_rl/datasets/memory_validation/unified/states"
  mkdir -p "$dir"
  with_lock "$dir/.lock.d" generate_states "$1" "$dir/$1.txt" || return 1
  echo "$dir/$1.txt"
}
