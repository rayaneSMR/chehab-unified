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
- **Range:** [r_min, r_max] = [0.751, 1.116], the 10th percentile of M_min / M₀ and the 90th of M_fast / M₀ over the payoff table (section 9).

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
| `RL/fhe_rl/env_unified.py` | `DEFAULT_MEM_BUDGET_RATIOS = (0.751, 1.116)` (provisional (0.5, 1.5) before section 9), `DEFAULT_UNCONSTRAINED_SHARE = 0.25`, `UNCONSTRAINED_MEM_BUDGET = 1_000_000`, `BUDGET_LOG2_CLIP = 4`; constructor arguments `budget_ratios`, `unconstrained_share`; `reset` estimates M₀ first, then calls `_set_relative_budget(options)`; observation `budget_condition` in place of `budget_one_hot_encoding`; `set_budget_ratios(lo, hi)` (also for a curriculum); `_unconstrained()` replaces the three tests against 100,000 MB |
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
# training: memory budgets r in [0.5, 1.5], one episode in four unconstrained (the default range is now [0.751, 1.116], section 9)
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
| a rewrite whose result cannot be estimated | the rewrite is undone and penalized −1, like the env's other invalid actions (no match, rule timeout); the episode goes on, and the action counts toward its `max_steps` (section 10.5) |
| END | no new estimate: every state kept was estimated when it was reached |
| masking (`noise_masking`) | unchanged: a candidate whose estimate fails is masked |

`estimate_failures` counts every failed estimate; both counters are in the step info. An evaluation of a program the compiler rejects now stops instead of reporting a wrong value; evaluation scripts that should continue past such programs need to catch `EstimateError` per expression.

## 8. Curriculum

`--curriculum` now adds a `CurriculumCallback` to training (`train.py`), with phases from `callbacks.curriculum_phases`, over equal thirds of the training:

- **Memory:** r_max stays; r_min goes geometrically from min(1, r_max) to the full r_min. For [0.5, 1.5]: (1.0, 1.5), then (0.71, 1.5), then (0.5, 1.5). The agent first meets budgets the program already fits (learn to speed up without exceeding them), then tighter and tighter ones. The callback calls `set_budget_ratios` on every environment.
- **Noise:** the absolute budgets from the loosest, one group more per phase: [9,000,000], then [9,000,000, 369, 236], then all four (`set_active_budgets`, as before).

Without `--curriculum`, the full range is sampled from the start, as before.

## 9. The range of r, measured

### 9.1 The payoff table

`scripts/payoff_table.py` (job 19879965, Lattigo, 32 CPUs, 10 h) searched, for 1,994 training programs and the 69 CHEHAB benchmarks, the smallest and the fastest program the environment's rewrites reach (beam search of width 8, at most 75 rewrites, the episode length). For each program: M₀ (as given), M_min (the smallest found) and M_fast (the memory of the fastest found). A budget B teaches the speed/memory trade-off only when M_min ≤ B < M_fast: below, no rewrite fits (infeasible); from M_fast up, the fastest program fits and the budget does not bind.

The job was cancelled on its last 6 programs, after 4.5 h without progress. Its CSV kept only its first 185 rows (Python buffers the file); every program is in the log, from which the figures below are computed.

| Programs (M₀) | n | M_min / M₀: p10, p25, median | M_fast / M₀: median, p90, max | M_fast > M₀ |
|---|---|---|---|---|
| all | 2061 | 0.75, 0.88, 1.00 | 1.00, 1.12, 33.8 | 601 |
| < 100 MB | 1728 | 0.80, 0.92, 1.00 | 1.00, 1.10, 1.5 | 495 |
| 100–500 MB | 128 | 0.61, 0.84, 0.98 | 1.02, 1.33, 33.8 | 66 |
| 500–2000 MB | 204 | 0.67, 0.73, 0.79 | 0.84, 1.17, 28.9 | 39 |
| > 2000 MB | 1 | 0.83 | 8.19 | 1 |

Half of the programs have no trade-off at all: 981 of 2061 have M_fast > 1.01 M_min, and on half of the small ones the program as given is both the smallest and the fastest. Larger programs have room on both sides.

### 9.2 Budgets that bind, by range

r drawn log-uniformly, 200 draws per program:

| r in | infeasible | binding | not binding |
|---|---|---|---|
| [0.751, 1.116] (rule below) | 54.3% | 8.5% | 37.2% |
| [0.85, 1.15] | 36.3% | 10.2% | 53.5% |
| [0.95, 1.15] | 15.2% | 13.3% | 71.5% |
| [0.75, 1.25] | 42.4% | 7.5% | 50.0% |
| [0.5, 1.5] (the provisional default) | 55.7% | 4.3% | 40.0% |

No common range binds more than 13% of the episodes: each program's interval is narrow and placed differently. Drawing each program's budget in its own interval was considered and rejected: it needs per-program constants (a share inside the interval, margins outside, a fallback for programs without one) that no method prescribes.

### 9.3 The rule

**r_min is the 10th percentile of M_min / M₀ and r_max the 90th percentile of M_fast / M₀: the budgets span the memory that rewrites reach on 80% of the programs.** That gives [0.751, 1.116].

The range that binds most, [0.95, 1.15], was not chosen: its lowest budget is 5% under M₀, so a deployment budget below the program's own peak (a device too small, r = 0.8) would lie outside everything training showed. The 54% of infeasible episodes are the ones where the agent learns to make the program as small as it can, the behaviour a too-small device needs; that most budgets do not bind is a measured property of the programs, reported as such.

## 10. The multiplier: one value per budget

### 10.1 Why one multiplier cannot serve a range of budgets

`PIDLagrangianWrapper` (`algos/lagrangian_pid.py`, Stooke et al., ICML 2020) keeps one λ for every episode. It penalises a final program above its budget, reward −= λ · 100 · max(0, e) with e = (M − B) / B, and updates λ after every episode with the signed error e:

- infeasible budgets give small positive errors (M slightly above B) and push λ up;
- unconstrained episodes give e ≈ −1 (B = 1,000,000 MB) and loose budgets negative errors, and pull it down.

λ follows the average sign of the errors over all budgets: it either falls to 0 (the constraint is never learned) or rises to its clamp (20) and penalises every budget equally hard, the unreachable ones included. A PID Lagrangian enforces one threshold; one policy for a range of thresholds, as in constraint-conditioned RL (CCPO, Yao et al., NeurIPS 2023), needs the constraint side to depend on the threshold too. (Item 3 of the previous open list.)

### 10.2 Option B: λ(r) in the reward (`--algo lagrangian_conditioned`)

λ becomes a function of the budget, as Feasible Actor-Critic (Ma et al., 2021) makes it a function of the state:

    λ(r) = λ_max · σ(f_ψ(log₂ r)),   f_ψ: 1 → 16 → 1,   λ_max = 20 (the PID clamp), λ(r) = 0.1 at the start (the PID's start)

The shaping is the PID's, with λ evaluated at the episode's own r. ψ takes one step of dual ascent on Σᵢ λ(rᵢ) · eᵢ per batch of finished constrained episodes (one per environment): λ(r) grows where budgets r are exceeded and shrinks where they are met. Unconstrained episodes are neither penalised nor used. Files: `algos/budget_multiplier.py` (λ(r)), `algos/lagrangian_conditioned.py` (the wrapper).

### 10.3 Option C: PPO-Lagrangian with a cost critic (`--algo ppo_lagrangian`)

PPO-Lagrangian (Ray et al., 2019, Safety Gym) keeps the constraint out of the reward. The episode's cost is 100 · max(0, e) on its last step; a cost critic V_c estimates its expectation, cost advantages come from GAE as for the reward, and the policy is updated with

    A = (A_reward − λ(r) · A_cost) / (1 + λ(r))

with λ(r) as in B, updated on the constrained episodes of each rollout. The cost critic reads the policy's encoder features (which include log₂ r) without training the encoder, so it estimates the expected violation at each budget, as CCPO's cost critic does; the policy and its checkpoints are unchanged. The difference with B: in B, the penalty moves the reward whenever λ moves, and the one value function has to follow it; in C the reward is fixed and the violation has its own critic. File: `algos/ppo_lagrangian.py` (cost critic, multiplier and their optimisers are saved with the model).

### 10.4 Toy check

A toy environment (episodes of 5 steps, each fast: reward +1 and memory +5, or small: memory −4, from M₀ = 100; budgets r = 0.6 infeasible, 0.9 binding, 1.3 loose, or none), 60,000 steps each:

| | λ | r = 0.6 | r = 0.9 | r = 1.3 | unconstrained |
|---|---|---|---|---|---|
| A: one PID λ | 20 (clamp) | all fast, violation 108% | all fast, violation 39% | all fast | all fast |
| B: λ(r) | 20 at r = 0.75 → 2.2 at r = 1.15 | all small (the closest) | budget met | all fast | all fast |
| C: PPO-Lagrangian | 13.7 at r = 0.75 → 0.03 at r = 1.15 | all small | budget met | all fast | all fast |

A's λ hit its clamp and the policy still ignored the budgets; B and C behave right at every budget. C's λ(r) decreases smoothly with r and does not saturate.

### 10.5 The comparison on the real problem

Three runs that differ only in the multiplier (`scripts/train_budget_multiplier.sbatch`): same data, policy (FiLM, GNN embedder), 1.5M steps (30% of a full run), 8 environments, budgets in [0.751, 1.116] with a quarter unconstrained, and `--method none`, so that the multiplier is the only constraint mechanism (`nato_sc` adds a fixed −50 · violation² in the environment).

```bash
for a in lagrangian_pid lagrangian_conditioned ppo_lagrangian; do
  sbatch --export=ALL,ALGO=$a scripts/train_budget_multiplier.sbatch; done
# then, with the three job ids:
sbatch --export=ALL,A=<job>,B=<job>,C=<job> scripts/compare_budget_multipliers.sbatch
```

Evaluation (`fhe_rl/eval_budget_grid.py`): each policy on the 69 benchmarks at r = 0.75, 0.85, 0.95, 1.05, 1.15 and unconstrained, deterministic, without rollback (the policy's own result). Per r: the share of reachable budgets met (reachable: r ≥ M_min / M₀ in the benchmarks' payoff table), the mean violation of those exceeded, and the speed against the same policy unconstrained. Training logs λ at the same r (`lagrangian/lambda_r*`, `unified/lambda_r*`).

**First runs (2026-12-15).** Jobs 19888965 (A), 19888966 (B) and 19888967 (C).
- **A and B were killed for memory** (65 and 67 GB of 64 GB) during their first evaluation at step 300,000; **C** during its second, at step 600,000 (67 GB). The earlier training runs peaked at 7–11 GB.

**Cause, found with a per-process memory log** (`e801e16c`): only the main process grows, during the evaluation, linearly (B: 1.1 → 6.8 GB in 7 minutes); the expressions stay at about 2 KB. In `fheEnvUnified.step`, the three invalid actions (a rule with no match, a rewrite that times out, a rewrite whose program the compiler rejects, which section 7 undoes) returned early, before the `max_steps` check. The state is then unchanged, so a deterministic policy picks the same invalid action again: the episode never ends, and the evaluation keeps one record per step. Every lookup is cached, so the loop is fast. Sampling in training escapes it. The third case was introduced with section 7 (before, a failed estimate silently returned the previous value).

**Fix: the episode has at most `max_steps` = 75 actions, invalid ones included.** The invalid actions now go through the same end of `step` as the others: penalized −1, state unchanged, and the 75th action ends the episode with the final reward. Checked: an episode of invalid actions only, and one of rewrites the compiler rejects, both end at step 75 with the state unchanged; before, neither ended. The three runs are restarted on the fix.

Found on the way: `PIDLagrangianWrapper` has no `save_state`; the checkpoint callback calls it inside a `try`, so λ was never saved and a resumed run restarted from λ = 0.1. The new wrapper and PPO-Lagrangian save their state.

**Results of the restarted runs (2026-12-17).** Jobs 19902024 (A), 19902025 (B), 19902027 (C), commit `1b8cb465`, 1.5M steps each (29–33 h); evaluation job 19924830 (`eval/budget_grid_19902024_19902025_19902027.csv`). The script's summary averages the violation over every program that exceeded, unreachable ones included, and the speed as a mean of ratios, which a few programs dominate (B at r = 0.75: mean 65.4, median 2.08). Medians, reachable programs only for the violation:

| | r | within (reachable) | median M / M₀ | median violation (reachable, exceeded) | median speed | programs whose result does not depend on r |
|---|---|---|---|---|---|---|
| A | 0.75 / 0.85 / 0.95 / 1.05 / 1.15 | 36 / 42 / 48 / 55 / 86% | 1.03 / 1.03 / 1.02 / 1.00 / 1.00 | 17 / 21 / 14 / 6 / 7% | 1.00 at every r | 36 / 69 |
| B | same | 36 / 32 / 45 / 74 / 94% | 1.00 at every r | 33 / 18 / 3 / 5 / 5% | 2.08 / 1.20 / 1.00 / 1.00 / 1.00 | 16 / 69 |
| C | same | 27 / 37 / 39 / 51 / 77% | 1.02 / 1.02 / 1.02 / 1.04 / 1.04 | 17 / 18 / 5 / 9 / 21% | 1.00 at every r | 44 / 69 |

Reachable programs: 11, 19, 31, 69 and 69. At r ≥ 1.05 the starting program meets the budget, yet 6–49% of the programs end above it.

**λ at the end of training:** A 0; B 19.7–20 at every r (its clamp); C 0.12–0.15 at every r (it starts at 0.1). None of the three trained a price that depends on the budget, so the comparison does not test where λ acts, which it was meant to:

- **B saturates because of infeasible budgets.** For 88.7% of the training programs of the payoff table, M_min / M₀ > 0.751 (median 0.995): most budgets below the starting peak cannot be met. Their violation is positive whatever the policy does, and a constraint with no feasible point has no finite Lagrange multiplier: dual ascent raises it without bound. λ(r) sees r, not the program, and infeasible budgets occur at every r, so they raise λ(r) to its clamp at every r — the failure of section 10.1, one level down.
- **C does not move because it is updated about 60 times less often.** It took one dual step per rollout (2,048 steps × 8 environments, about 92 steps in 1.5M); B takes one per 8 finished episodes. With Adam at 10⁻³, 92 steps move λ from 0.1 to about 0.15.

### 10.6 Corrections

1. **B and C take their dual steps on the same schedule:** one step per batch of n_envs finished constrained episodes (`PPOLagrangian._dual_step`, called by `_CostRecorder`), so that they differ only in where λ acts. `lagrangian/dual_updates` logs the count.
2. **The multiplier is a function of the episode's starting state, λ(p, r)** (Feasible Actor-Critic, Ma et al., 2021: one constraint per state, multipliers learned as a network of the state by dual ascent). Whether a budget can be met depends on the program and r together, so a multiplier of r alone cannot tell the budgets that can be met from those that cannot. Given the program too, λ rises to its cap only where no rewrite meets the budget (FAC: the policy then minimises the violation there) and stays free elsewhere. Every episode is treated the same way; no payoff table is used. `algos/budget_multiplier.py`, used by B and C alike:

       ν(s₀) = softplus(f_ψ(s₀)),   max_ψ Σᵢ ν(s₀ᵢ) · eᵢ,   λ(s₀) = min(ν(s₀), λ_max = 20)

   - **Input:** s₀ is the episode's first observation, the program's GNN embedding (fixed embedder, so the input does not drift as the policy trains) and the budget input [log₂ r, unconstrained].
   - **f_ψ reads them as the policy does:** FiLM of the embedding by the budget (`policy.CustomFeaturesExtractor`), then a head with the cost critic's architecture (128, 64, 32). Read as one more input among 258, log₂ r (within ±0.4) was ignored: λ came out the same at every r.
   - **softplus, cap where λ is used** (projected onto [0, λ_max]). With λ = λ_max · σ(f), the derivative vanishes at the cap, and a program pushed to it by its infeasible budgets stayed there at the budgets it meets.
   - **Each sample's λ is its episode's:** B penalises the final reward with λ(s₀); C weights every advantage of the episode with λ(s₀).
   - **Synthetic check** (program P meets every budget; Q cannot go below M₀; 8 episodes per step, r log-uniform in [0.751, 1.116]): after 3,000 dual steps, λ(P, r) = 0 at every r; λ(Q, r) = 20 at r = 0.75 and 0.95, 0 at r ≥ 0.99. A real run of 1.5M steps takes about 3,500 dual steps.
   - **Logs:** `lambda_r*` is the mean λ of the last 512 finished episodes nearest each r; `lambda_at_cap` the share of them at the cap, which estimates the share of infeasible budgets.
   - Models of option C trained before this change do not load with it (the multiplier's weights differ).

B and C are retrained with `scripts/train_budget_multiplier.sbatch` and evaluated as in section 10.5; A (job 19902024) stays the baseline.

## 11. Still to decide

1. **The multiplier,** from the comparison of the retrained B and C (section 10.6).
2. **The evaluation grid** of r and the device memories of section 3.4.
3. **HEonGPU:** the same payoff table on HEonGPU (`--backend heongpu`; the job needs a variable to pass it).
4. **How often rewrites are undone** (section 7): `estimate_failures` in the training logs will show whether programs the compiler rejects are frequent.
