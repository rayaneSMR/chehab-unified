# Memory budgets of the constrained agent

This document describes how the memory budget of the constrained RL agent is defined, sampled in training, given to the policy, and set in evaluation and deployment. It first describes, step by step, how budgets were handled before, then what replaced each part and why, what was removed from the reward, how programs whose memory cannot be estimated are handled, the curriculum, and what is still to be decided. The memory itself comes from the unified peak-memory estimator (`RL/PEAK_MEMORY_ESTIMATOR.md`). Commits are on branch `unified-ram-film`.

## 1. The problem

The agent rewrites an FHE program to make it faster under a memory limit: the program it produces must fit in the memory of the device it runs on. The limit B is therefore an input of the policy: the same agent must serve a laptop and a 141 GB GPU. Two questions follow:

1. **Training:** which budgets does the agent see, so that it learns to respect any budget it may be given?
2. **Evaluation and deployment:** which budgets is it tested on, and how does a device's memory become the policy's input?

Both need a definition that can be justified, not a hand-picked list.

## 2. The previous design and why it was replaced

### 2.1 How it worked, step by step

This is the behaviour of `env_unified.py`, `policy.py`, `policy_film_b.py`, `train.py`, `test.py` and `callbacks.py` before commit `cccb413a`.

1. **Budget lists.** Training took `--budgets`, a comma-separated list of absolute budgets. Without it, `__main__.py` used `[1500, 2000, 2600, 1_000_000]` MB for memory and `[230, 236, 369, 9_000_000]` bits for noise (`fheEnvUnified.DEFAULT_MEM_BUDGETS`, `DEFAULT_NOISE_BUDGETS`). The list went to `train_agent(budget_options=...)` and to every environment.
2. **Sampling at reset.** `reset` picked one budget uniformly from the list, `int(self.np_random.choice(self.active_budgets))`, *before* estimating the program, then `options["budget"]` could override it. The budget did not depend on the program.
3. **Encoding.** `set_noise_budget(budget)` built `budget_one_hot_encoding`: a vector of the list's length with a 1 at the budget's index. A budget not in the list was snapped to the nearest one (`min(..., key=abs(option - budget))`), so the policy saw a budget it was trained on, whatever the real budget was.
4. **Observation.** `budget_one_hot_encoding` (4 values), `noise_ratio` = current constraint / B clipped to [0, 20], and with the margin barrier `budget_margin` = (B − M) / B clipped to [−1, 1].
5. **Policy.** With FiLM, the one-hot (`film_a`) or the one-hot concatenated with the preference vector (`film_b`) produced γ and β, which rescale and shift the program's embedding; a small embedding of the one-hot was also concatenated to it. The one-hot thus conditioned the whole policy on which of the four budgets was active.
6. **Unconstrained.** Any budget above 100,000 (`UNCONSTRAINED_BUDGET_THRESHOLD`, MB or bits) counted as unconstrained: no bonus, no masking. 1,000,000 MB was the unconstrained entry of the memory list.
7. **Rewards at the end of an episode.**
   - NATO-SC (`nato_sc`, `lagrangian_pid_nato`): over budget, speed reward − 50 × ((M − B) / B)²; within budget, speed reward + 5 × M / B (the bonus, section 6), unless unconstrained.
   - Margin barrier: over budget, −100; within budget, speed reward + the same bonus.
   - PID Lagrangian (`algos/lagrangian_pid.py`): after each finished episode, reward − λ × 100 (M − B) / B when over, and λ updated from (M − B) / B.
8. **Masking** (`noise_masking`): each candidate rewrite is estimated, and masked if its result exceeds B, only for a constrained budget.
9. **Curriculum.** `CurriculumCallback` widened the list of active budgets by phases (`set_active_budgets`), but `train.py` never created it: `--curriculum` was accepted and had no effect.
10. **Evaluation.** `test --budgets` gave the budgets to test (absolute), and `--train_budgets` the list the model was trained on, needed to rebuild its one-hot. Each budget was passed as `options["budget"]` and snapped as in step 3. `extra_metrics` counted budgets above 100,000 MB as unconstrained.
11. **Deployment** (`run.py`): an absolute budget, snapped to the training list the same way.
12. **A program whose memory could not be estimated** (the compiler rejected it): `_estimate` returned the previous value it had computed, or 0 the first time, silently.

### 2.2 What was wrong with it

| Aspect | Previous design | Problem |
|---|---|---|
| Budgets | four absolute values, `[1500, 2000, 2600, 1_000_000]` MB, the last meaning unconstrained | chosen by hand; the programs range from about 1 MB (small expressions) to 166 GB (resnet50), so a fixed list is far above some programs and far below others |
| Binding | with the previous estimator, no training expression exceeded any of them | the constraint never bound: the agent never had to trade speed for memory |
| Policy input | a 4-value one-hot, which also drives FiLM (`policy_film_b.py`) | only four budgets can be represented; any other budget is snapped to the nearest (`set_noise_budget`), so 32,000 MB or 67 MB cannot be expressed |
| Unconstrained | any budget above 100,000 MB | the networks need real budgets above 100 GB (a CPU node's RAM): they were treated as unconstrained |
| Reward | a bonus of 5 × (memory / budget) when within budget | pays for using memory (section 6) |
| Estimate failures | the previous program's value, or 0 | a program the compiler rejects gets another program's memory; with relative budgets it would also get another program's budget (section 7) |
| Curriculum | `--curriculum` accepted, never wired | no effect, silently (section 8) |

## 3. Design: budgets relative to the program's own peak

For a program P with starting peak M₀(P) (the estimator on the program the agent receives), the budget is

  **B = r · M₀(P)**

and the policy sees r, not B. r < 1 means the program does not fit yet and must be reduced; r ≥ 1 means it fits and the agent may speed it up, staying under B.

### 3.1 Why relative to M₀

- **Scale:** r means the same thing for a 1 MB expression and a 166 GB network. An absolute budget only makes sense for programs of one size.
- **It binds by construction:** every r < 1 forces the agent to reduce memory. The previous budgets never did.
- **Both regimes are meaningful:** r < 1 is "make it fit"; r ≥ 1 is "make it faster without exceeding the device". The second is the speed/memory trade-off: a faster program often needs more rotation keys.
- **Deployment is one estimator call:** the device's memory B gives r = B / M₀, with M₀ the estimator on the input program (milliseconds). No search is needed per program.
- **Precedent:** compilers that reduce memory under a budget define the budget as a fraction of the program's unconstrained peak, swept over the fraction: MOCCASIN uses 80% of the peak ([arXiv 2304.14463](https://arxiv.org/pdf/2304.14463v2.pdf)); a 2026 study of dynamic tensor rematerialization uses budgets r · peak over a range of r, and reports that some fractions are infeasible ([arXiv 2610.14369](https://arxiv.org/pdf/2610.14369)).

### 3.2 Training: one policy for every budget

r is sampled anew for each episode, so that a single policy learns every budget, including ones it never saw. This is the setting of constraint-conditioned safe RL: CCPO (Yao et al., NeurIPS 2023, [arXiv 2310.03718](https://arxiv.org/abs/2310.03718v2)) trains one policy conditioned on the cost threshold, sampled during training, and evaluates it on thresholds unseen in training (zero-shot).

- **Distribution:** r is log-uniform in [r_min, r_max]: log r is uniform. Halving and doubling the budget are equally likely, which matches a quantity that is a ratio. A uniform r would make budgets above 1 more frequent than those below, for a range like [0.5, 1.5].
- **Unconstrained episodes:** a share of the episodes (default 25%, as one budget in four before) has no budget. The agent then optimizes speed alone, which is also what it should do on a device with ample memory.
- **Range:** [r_min, r_max] is set from the payoff table (section 7). Until then the default is [0.5, 1.5], marked provisional in the code.

### 3.3 Policy input

The observation key `budget_condition` holds two values:

| Value | Constrained episode | Unconstrained episode |
|---|---|---|
| log₂ r, clipped to [−4, 4] | log₂(B / M₀) | 4 |
| unconstrained flag | 0 | 1 |

- **log₂, not r:** r = 0.5 and r = 2 are symmetric around 1 (−1 and +1), and the input stays bounded.
- **Clipped to [−4, 4]:** budgets from M₀/16 to 16 M₀. Beyond 16 M₀ the budget never binds in practice; below M₀/16 it is far under what rewrites can reach.
- **The flag** separates "unconstrained" from "a very large budget". Both have log₂ r at the clip, but only the first means "no limit at all".
- **FiLM:** the policies condition on this vector exactly as they did on the one-hot (`policy.py`, `policy_film_b.py` take the key that is present), so a continuous budget conditions the whole policy.
- `noise_ratio` (current memory / B) is unchanged: it tells the policy how close the current program is to the budget.

### 3.4 Evaluation and deployment

- **Absolute budgets:** `options["budget"]` in MB, as the evaluation scripts and `run.py` already pass it, is converted at reset to r = B / M₀. A budget of 1,000,000 MB or more means unconstrained (the sentinel of the previous lists).
- **Relative budgets:** `options["budget_ratio"]` sets r directly, for an evaluation grid. `None` means unconstrained.
- **Planned evaluation** (to be fixed with the range, section 7):
  - the training-set sample and the CHEHAB benchmarks on a grid of r over the trained range, plus values outside it, to test the generalization to unseen budgets;
  - the networks also on real device memories: GPUs of 24, 40, 80, 94 and 141 GB, and common CPU RAM sizes. This is where the device input matters: ResNet34 needs about 77 GB on HEonGPU, so it fits an 80 GB GPU but not a 40 GB one. Evaluating on actual device capacities follows MCUNet (SRAM of real microcontrollers, [arXiv 2007.10319](https://arxiv.org/abs/2007.10319)) and Checkmate (the memory of a V100, [arXiv 1910.02653](https://arxiv.org/pdf/1910.02653)).

## 4. Implementation

| File | Change |
|---|---|
| `RL/fhe_rl/env_unified.py` | `DEFAULT_MEM_BUDGET_RATIOS = (0.5, 1.5)`, `DEFAULT_UNCONSTRAINED_SHARE = 0.25`, `UNCONSTRAINED_MEM_BUDGET = 1_000_000`, `BUDGET_LOG2_CLIP = 4`; constructor arguments `budget_ratios`, `unconstrained_share`; `reset` estimates M₀ first, then calls `_set_relative_budget(options)`; observation `budget_condition` in place of `budget_one_hot_encoding`; `set_budget_ratios(lo, hi)` (also for a curriculum); `_unconstrained()` replaces the three tests against 100,000 MB |
| `RL/fhe_rl/policy.py`, `RL/fhe_rl/policy_film_b.py` | read `budget_condition` when present, else `budget_one_hot_encoding` |
| `RL/fhe_rl/train.py`, `RL/fhe_rl/__main__.py` | `--budget_ratios r_min,r_max` and `--unconstrained_share` for training; `--budgets` now applies to the noise constraint only |
| `RL/fhe_rl/compiled_memory.py` | `extra_metrics` treats 1,000,000 MB or more as unconstrained (was 100,000) |
| `RL/test_unified_ram_film.py` | checks `budget_condition`, B / M₀ = 2^(log₂ r), and the conversion of an absolute budget |
| `RL/fhe_rl/env_unified.py` (section 7) | `EstimateError`; `_estimate` raises; reset skips or raises; a rewrite that cannot be estimated is undone; counters in the step info |
| `RL/fhe_rl/callbacks.py`, `RL/fhe_rl/train.py` (section 8) | `CurriculumCallback` takes ratio ranges or budget lists; `curriculum_phases`; `--curriculum` wired |

What did not change:
- **The noise constraint** keeps its absolute budgets (`DEFAULT_NOISE_BUDGETS`) and its one-hot, so the trained noise models still load.
- **The penalties:** NATO-SC's quadratic penalty on (M − B) / B, the margin barrier's −100, and the PID Lagrangian work on B in MB, whatever r it came from.
- **Trained memory models** cannot be reused: their budget input had another meaning. They are retrained.

Check of the sampling (4,000 resets, [0.5, 1.5]): 25.2% unconstrained; r within [0.5, 1.5]; median 0.853 against √0.75 = 0.866 for a log-uniform r; an absolute 300 MB on a 400 MB program gives r = 0.75.

## 5. Training and evaluation commands

```
# training: memory budgets r in [0.5, 1.5], one episode in four unconstrained
python -m fhe_rl train --constraint mem --budget_ratios 0.5,1.5 --unconstrained_share 0.25 ...

# evaluation: absolute budgets in MB (e.g. device memories), converted per program
python -m fhe_rl test --constraint mem --budgets 24576,40960,81920,96256,144384 ...
```

## 6. Removed: the budget-use bonus

Within budget, the end-of-episode reward under NATO-SC and the margin barrier was the speed reward plus **5 × (memory / budget)**. With a budget of 2,000 MB:

| Final program | Speed reward | Bonus | Total |
|---|---|---|---|
| A: fast, 500 MB | 10 | 5 × 500 / 2000 = 1.25 | 11.25 |
| B: equally fast, 1,900 MB | 10 | 5 × 1900 / 2000 = 4.75 | 14.75 |

B is no faster than A, yet earns 3.5 more for using more memory. The bonus paid the agent to fill its budget even when the memory bought no speed. If more memory does make the program faster, the speed reward already pays for it. With relative budgets the effect grows: at r = 1.5 the agent would be rewarded for increasing memory by 50% for nothing.

It is removed in `env_unified.py` and `env.py`, for both constraint methods and for both metrics: the same argument holds for the noise budget. Within budget the reward is now the speed reward alone.

## 7. Programs whose memory cannot be estimated

The memory of a program is that of the program the compiler generates for it; a program the compiler rejects has none. Before, `_estimate` hid the failure (section 2.1, step 12). Now it raises `EstimateError`, and each caller decides (`env_unified.py`):

| Where | Now |
|---|---|
| reset, training (expression taken from the dataset) | the expression is skipped for the next one and counted (`skipped_expressions`); if none of the dataset can be estimated, `EstimateError` |
| reset, an expression asked for (`options["expression"]`: evaluation, deployment) | `EstimateError` with the expression: a run must not report a number computed for another program |
| a rewrite whose result cannot be estimated | the rewrite is undone and penalized −1, like the env's other invalid actions (no match, rule timeout); the episode goes on |
| END | no new estimate: every state kept was estimated when it was reached |
| masking (`noise_masking`) | unchanged: a candidate whose estimate fails is masked |

`estimate_failures` counts every failed estimate; both counters are in the step info. An evaluation of a program the compiler rejects now stops instead of reporting a wrong value; evaluation scripts that should continue past such programs need to catch `EstimateError` per expression.

## 8. Curriculum

`--curriculum` now adds a `CurriculumCallback` to training (`train.py`), with phases from `callbacks.curriculum_phases`, over equal thirds of the training:

- **Memory:** r_max stays; r_min goes geometrically from min(1, r_max) to the full r_min. For [0.5, 1.5]: (1.0, 1.5), then (0.71, 1.5), then (0.5, 1.5). The agent first meets budgets the program already fits (learn to speed up without exceeding them), then tighter and tighter ones. The callback calls `set_budget_ratios` on every environment.
- **Noise:** the absolute budgets from the loosest, one group more per phase: [9,000,000], then [9,000,000, 369, 236], then all four (`set_active_budgets`, as before).

Without `--curriculum`, the full range is sampled from the start, as before.

## 9. Still to decide

1. **The range of r.** The payoff table (`scripts/payoff_table.py`, job 19879965 on Lattigo) gives, for each program, M₀, the smallest memory reachable by rewrites (M_min) and the memory of the fastest program found (M_fast). It is used once, for the range, not per program at deployment:
   - **r_min:** just below the typical M_min / M₀, so that the agent sees budgets it can reach and a few it cannot (reported as infeasible);
   - **r_max:** around the typical M_fast / M₀, the point beyond which the budget no longer constrains the fastest program.

   The same table on HEonGPU follows (the script has `--backend heongpu`; the job needs a variable to pass it).
2. **The evaluation grid** of r and the device memories of section 3.4, from the same table.
3. **The PID Lagrangian and unconstrained episodes:** the wrapper updates λ after every finished episode, including unconstrained ones, where (M − B) / B is about −1 (B = 1,000,000 MB). Each unconstrained episode therefore pulls λ down. This was already so with the previous lists (their last budget was unconstrained); with 25% unconstrained episodes it should be checked, and the update probably skipped when the budget is unconstrained.
4. **How often rewrites are undone** (section 7): `estimate_failures` in the training logs will show whether programs the compiler rejects are frequent.
