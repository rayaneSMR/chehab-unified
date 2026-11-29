# Wrong outputs in compiled programs: affected benchmarks, causes and fixes

*Nov 6, 2026. Branch `unified-ram-film`.*

## Summary

Some compiled SEAL programs produced wrong outputs. They compiled and ran without error, so nothing flagged them until we added an output check to the benchmark script on Nov 1. There were three bugs, fixed on Nov 2 and 3:

1. The compiler dropped negated lanes (`(- x)`) when a vector mixed them with other operations.
2. Several rewrite rules changed the value of the expression (sign errors).
3. Rotation vectorization combined vectors of different lengths, which the compiler packs wrongly.

There was also a fourth, separate problem: the reference outputs of Max and Sort were wrong, which made some correct programs look wrong.

**The original RL agent is affected.** All three bugs are present in every earlier branch we checked, starting from the first commit, so results of the original agent that went through the compiler may be wrong. See [Impact on the original agent](#impact-on-the-original-agent).

After the fixes, the new eval (Nov 6, model of job 19038296) shows **no wrong output** on any benchmark that has expected values.

## Affected programs

The Nov 2 e2e eval used the joint noise model of job 18977759 and the code before the fixes. It ran 10 preferences × 4 noise budgets (230, 236, 369, 9000000 bits), so 40 runs per benchmark. Results: `RL/test_results/results_nov2/e2e/`, column `outputs_match` (removed from branch `PLDI2026submission` as obsolete; available at commit `c4f9993c`).

| Benchmark | Wrong runs | When | Most likely cause |
|---|---|---|---|
| Sobel Gx (N = 3, 4, 5) | 40 / 40 each | every preference and budget | negations (bug 1 and/or bug 2) |
| Sobel Gy (N = 3, 4, 5) | 40 / 40 each | every preference and budget | negations (bug 1 and/or bug 2) |
| Roberts Cross (N = 3, 4, 5) | 40 / 40 each | every preference and budget | negations (bug 1 and/or bug 2) |
| Maximum (N = 3) | 40 / 40 | every run | wrong reference output (problem 4) |
| Maximum (N = 4) | 4 / 40 | w_ops = 1.0, every budget | negations (bug 1 and/or bug 2) |
| Maximum (N = 5) | 4 / 40 | w_ops = 1.0, every budget | negations (bug 1 and/or bug 2) |
| Sort (N = 4) | 40 / 40 | every run | wrong reference output (problem 4) |
| L2 Distance (N = 16) | 1 / 40 | w_ops = 0.8, B = 9000000 | rotations (bug 2 or 3) |
| L2 Distance (N = 32) | 6 / 40 | w_ops = 0.8 and 0.9, every budget | rotations (bug 2 or 3) |

That's 455 wrong runs out of 1,840. Every other benchmark matched on all 40 runs: Box Blur, Dot Product, Hamming Distance, Linear and Polynomial Regression, Matrix Multiplication, Sort (N = 3). The random polynomial trees can't be checked, because they have no reference output.

How the causes were attributed:
- Every failing Sobel, Roberts and Max (N = 4, 5) program contains negations (1 to 13 `negate` operations).
- The failing L2 programs have no negations but do use rotations (1 or 3 keys), and only at preferences that favor fewer operations, where the agent vectorizes with rotations.
- The new eval ran with all fixes at once, so we can't tell which of bugs 1 and 2 caused a given negation failure.

## The issues and their fixes

### Bug 1: the compiler dropped negated lanes (fixed in `a8286e29`, Nov 2)

**Where:** `process_composed_vectors` in `src/fheco/dsl/compiler.cpp`, which lowers the agent's `(Vec ...)` expressions to ciphertext operations.

**What happened:** when the lanes of a vector have different top operations, the compiler splits them into groups (`+`, binary `-`, `*`, negation), builds each group with zeros in the other lanes, and adds the results. The old code was a fixed `if / else if` chain over combinations of `+`, `-` and `*`. The negation group was used only when it was the only group. Mixed with any other group, its lanes were silently replaced by 0:

```
(Vec (+ a b) (- c))   gave   [a+b, 0]   instead of   [a+b, -c]
```

**Fix:** collect every non-empty group, negations included, and add them all.

### Bug 2: rewrite rules that changed the value (fixed in `800aeff9`, Nov 2)

Rules in `RL/rules.txt` and the vectorize rules in `RL/pytrs/rewrite_rule.py`:

| Rule | Before (wrong) | After |
|---|---|---|
| `sub-a*b-0-a*b`, `sub-a+b-0-a+b`, `sub--a-0--a` | `e → 0 - e` (flips the sign) | `e → e - 0` |
| `assoc-balan-min-1..4`, `assoc-balan-min-mul-1..3` | e.g. `x-(y-(z-t)) → (x-y)-(z-t)` | `(x-y)+(z-t)` |
| `simplify-add-negate-2-1`, `-2-2` | e.g. `x+(-y-z) → x-(x+y)` | `x-(y+z)` |
| vectorize: a `(- a)` lane in a `VecMinus` | stored as `a - 0` = a | `0 - a` |
| vectorize to `VecNeg`: a `(- a b)` lane | gave `-a` | stored as `-(a-b)`, so `VecNeg` gives `a-b` |
| rotation vectorize: `(- a)` lanes | duplicated, `a - a` = 0 | `[0, a]`, so `0 - a` |
| rotation vectorize with `VecMinus` | lanes n..2n-1 negated | built as `VecAdd` with the second half negated |

### Bug 3: vectors of different lengths after rotation vectorization (fixed in `800aeff9`, Nov 2)

Rotation vectorization widens a vector from n to 2n lanes. If the widened vector was then combined with an n-lane vector, the compiler packed it wrongly. The fix rejects such rewrites (`vector_lengths_consistent` in `rewrite_rule.py`).

Commit `1ac58f14` (Nov 3) also rewrote the de-rotate rules to a fixpoint and skips rotations they cannot rewrite.

### Problem 4: wrong reference outputs for Max and Sort (fixed in `a8286e29`)

`generate_max.py` and `generate_sort.py` did not compute an expected output. The runner also used a stale copy of the generators from `build/`. The fix rewrites both generators to evaluate the same decision tree as `fhe()`, and the runner now copies the generators from the sources. This was a problem with the check, not with the compiled programs: Max (N = 3) and Sort (N = 4) may well have been correct.

## Why none of this was caught before

- **The generated SEAL program never compares its outputs.** It decrypts and prints them, nothing more. The old hand-written `main.cpp` had a comparison, but the pipeline doesn't use it.
- **The reference outputs it reads are placeholders.** The compiler writes `fhe_io_example_adapted.txt` for the vectorized layout with every expected output set to 0.
- **The expression validation is structural only.** `validate_expression` checks arity, the rotation shift and vector lengths of `Vec` nodes, but never evaluates anything. Its length check also doesn't compare sibling vectors under `VecAdd`, `VecMinus` or `VecMul`.
- **The value check for rewrites was never used.** `RewriteRule.apply_rule_check` evaluates the expression before and after a rewrite on random inputs, but nothing calls it. We checked every branch of every fork (rayaneSMR, MarwaOB, mokraneimed, mounirmelzi, nazim-aouni) and the full git history.

The only output check is `check_outputs` in `scripts/run_benchmarks_unified.py` (since Nov 1). It compares the decrypted outputs with `fhe_io_example.txt`, whose values are computed in plain Python.

## Results after the fixes

New e2e eval (Nov 6): model of job 19038296 (`RL/fhe_rl/trained_models/unified_joint_noise_19038296_best_4.6M.zip`), code at `1ac58f14` or later, same 10 preferences × 4 budgets, 1,840 runs. **All 1,600 runs with a reference output matched** (40 benchmarks × 40 runs), including Sobel, Roberts Cross, Max, Sort and L2 Distance. The 240 runs of the 6 random polynomial trees are unchecked, since they have no reference output.

## Impact on the original agent

Every branch we checked contains all three bugs:

| Branch | Compiler bug 1 | Sign errors in rules (bug 2) | Vectorize bugs (bugs 2 and 3) |
|---|---|---|---|
| `a54bbe8c` (first commit) | yes | yes | yes |
| `main`, `melzi-gnn-integration` | yes | yes | yes |
| `mounir/main` | yes | yes | yes |
| `mokrane/multi_obj_RL`, `mokrane/chehab_morl`, `mokrane/unified-RL` | yes | yes | yes |

What this means:

1. **Compiled results of the original agent may be wrong**, mainly on programs with subtractions and negations (Sobel, Roberts Cross, Max, Sort) and on programs vectorized with rotations (L2 Distance, possibly Dot Product and Hamming Distance at large N). Their outputs were never checked. Their execution times may also be too low, since dropped lanes do no work.
2. **Cost reductions measured without compiling may be too optimistic.** A rule that changes the value can also make the expression cheaper.
3. **Agents trained before Nov 2 learned on the wrong rules**, so they may rely on rewrites that no longer exist or now behave differently.

**Recommendation:** re-evaluate the original agent with the current code (`unified-ram-film`, `1ac58f14` or later) through `scripts/run_benchmarks_unified.py`, and check `outputs_match`. If its results drop noticeably with the fixed rules, retrain it.

## How to check correctness of an e2e eval

```bash
python - <<'EOF'
import glob, pandas as pd
df = pd.concat([pd.read_csv(f) for f in glob.glob("RL/test_results/e2e_*.csv")])
print(df.groupby("benchmark")["outputs_match"].value_counts(dropna=False).unstack(fill_value=0))
EOF
```

`True` means the outputs matched. `False` means wrong outputs. Empty means no reference output (the polynomial trees).
