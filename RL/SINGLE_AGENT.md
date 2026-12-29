# The single agent that rewrites the program and plans its memory

State as of 2026-12-27 (branch `planner`). **Changed since then** (29 December): the training (5,000,000 actions, 8 environments, 16,384 actions per update, 15 epochs, learning rate 1e-4, rewards divided by 25), its programs (`scripts/training_programs.py`, never those of the tests), its limits (`balanced`), the order of the operations (the compiler's until planning starts), expressions read up to 10,000 characters, and the baseline "all the simple methods". Sections 5, 8, 9 and 12 describe the state before. One RL agent rewrites an FHE program and decides what stays in the fast memory, in the same episode. This file describes its state, actions, reward, network, training, results and fixes. The memory comes from the peak-memory estimator (`RL/PEAK_MEMORY_ESTIMATOR.md`), the computation cost from `fhe_rl/exec_cost.py` (`RL/MEMORY_BUDGETS.md`, 8.6.4). The earlier agent, which only rewrites, is `env_unified.py` and is unchanged.

Contents: 1 problem · 2 state and plan · 3 actions · 4 time and memory · 5 memory limits · 6 reward A · 7 network · 8 training and logs · 9 baselines · 10 results · 11 history of fixes · 12 known limits · 13 open · 14 files and commands

**Every time and every memory size of this file is predicted by the models, unless marked "measured".** *Time* means time of the delivered program / time of the starting plan: 1 is no gain, lower is better.

## 1. The problem

A program must be fast and fit a memory limit. Two kinds of decisions matter:

| Decision | Changes |
|---|---|
| Which program computes the result | operations, levels, rotation keys |
| What stays in the fast memory between two uses, and in which order operations run | memory peak, transfers |

They depend on each other: a faster program often needs more rotation keys, so more memory. For `dot_product_8`, the best known program uses 0, 1, 2, then 3 rotation keys as the limit grows.

**Design rules**

1. **One agent, one episode.** Rewriting and planning actions can follow each other in any order.
2. **No planner inside.** Only the agent's actions change the plan. Planning methods are used as baselines only.
3. **The environment may refuse an action, never choose one.** It checks legality, compiles, and predicts memory and time.
4. **The delivered program is the fastest one met in the episode that fits**, not the last one.

## 2. State and plan

The state is the expression, the program the compiler makes of it, and a complete plan (`agent_plan.py`).

**An interval** is the time between two uses of the same data: a key, an input, a plaintext, or a result. During it, the data is **in** (it occupies the memory) or **out** (the memory is free, and the data is loaded again at the end). A result is also copied out once, the first time it leaves.

**Repeated use:** the same program runs again and again with the same keys. A key or a plaintext then also has an interval from its last use to its first use in the *next* run.

**A plan** is an order of the operations and one decision (in or out) per interval.

| Rule | Content |
|---|---|
| Starting plan | the compiler's order; everything in if it fits, else everything out |
| After `REORDER` or a rewrite | an interval that still exists keeps its decision; a new one takes the default of the episode (in, or out) |
| Recognizing data after a rewrite | by what it computes, not by its number |

**What the agent observes**

| Table | One row per | Columns |
|---|---|---|
| `ops` (up to 512) | operation, in the current order | kind, position, level, share of the computation, memory needed, memory used, over the limit |
| `intervals` (up to 512) | interval | kind of data, out, next run, start, end, size, smallest free memory inside |
| `keys` (up to 32) | rotation step | step, has a key, number of rotations |
| `globals` (13 values) | the state | limit, peak, time, share of transfers, steps left, best score... |
| `observation` | the expression | the frozen GNN embedding; zeros above 4,000 characters |

## 3. Actions

An action is (type, first, second).

| Type | First | Second | Effect |
|---|---|---|---|
| `REWRITE` | a rule (65) | which match | another program with the same result |
| `DECOMPOSE_KEY` | rotation step *r* | step *a* | every rotation by *r* becomes one by *a*, then one by *r − a*; removes the key *r*, adds none |
| `OFFLOAD` | interval | – | the data leaves during it |
| `KEEP` | interval | – | the data stays during it |
| `REORDER` | operation | new position | moves one operation to a legal place |
| `END` | – | – | ends the episode |

Illegal actions are masked. An action that fails changes nothing and costs 1.

### 3.1 Restrictions, and why they lose nothing

| Restriction | Reason | Check |
|---|---|---|
| `KEEP` only if the data fits | `KEEP` was the first cause of going over the limit in 100% of the cases | from a plan that fits to another: offload first, then keep |
| `OFFLOAD` only if memory is short (over the limit, or some data cannot be kept) | it only costs time otherwise | every reachable state of four tiny programs: same best time |
| `REORDER` hidden when everything is in and fits | no order can be faster | tested on every move |
| No return to a plan already seen in the episode | 30% of the steps were returns | a shortest path never repeats a state |
| 27 rules hidden (`IDLE_RULES`: a → a + 0...) | 91% of the rewrites, none changed the compiled program | with them, the same search finds 3 to 8 programs instead of 15 to 111 |
| A rewrite that failed is not offered again for this program | repeated failures cost seconds | same expression, same failure |

Each restriction has an option (`keep_fits`, `short_only`, `no_return`, `hide_idle`, `hide_failed`). The tiny programs do not prove the general case.

### 3.2 Comparison agents

Same environment, only the masks differ (`phases`):

| `phases` | Allowed |
|---|---|
| `interleaved` (default) | every action at any time |
| `two_phase` | no `REWRITE` and no `DECOMPOSE_KEY` after the first planning action |
| `plan_only` | no change of the program |

**`--actions rewrites`** (job: `ACTIONS=rewrites`) runs the **agent of before**, of the branch `unified-ram-film`: its own environment (`env_unified.py`), network, reward and training command (`scripts/old_agent.py`). Since 29 December, all the agents train on the same list of programs: `final_llm_dataset.txt` and 10% of small generated networks, without the programs of the tests (`scripts/training_programs.py`). It is not the single agent with fewer actions. The default, `rewrites_plan`, is the single agent. In both cases the tests also give `..., then rule`: the program of the same episodes, planned by the simple rule. Metrics and comparison: `scripts/compare_agents.py`.

## 4. Time and memory

> time = computation + bytes moved / link speed

- **Computation:** modular multiplications of the compiled program, each operation at its level (`exec_cost.program_cost`), × N × a constant per library. Additions count 0.
- **Link:** 26 GB/s (HEonGPU). For Lattigo, 3 GB/s is an assumption.
- **Memory during an operation:** what it needs + every interval that is in and covers it. The peak is the largest value, and at least what the setup needs.
- Transfers do not overlap the computation.

### 4.1 Worked example

`rotations`, limit 26.9 MB, from the logs of job 20088123 (before the restriction on `KEEP`):

| Step | Action | Time (ms) | Peak (MB) | Keys |
|---|---|---|---|---|
| 0 | start, everything out | 1.210 | 19.3 | 3 |
| 1 | `KEEP` relinearization key | 1.089 | 22.3 | 3 |
| 2 | `KEEP` key 2 | 0.968 | 25.3 | 3 |
| 3, 4 | `KEEP` keys 3 and 1 | 0.726 | **28.3, over** | 3 |
| 5 | `DECOMPOSE_KEY` 2 = 1 + 1 | 0.766 | 25.3 | **2** |
| 6 to 9 | four `KEEP` | **0.444** | 26.3 | 2 |

Delivered: 0.444 / 1.210 = **0.367**. The simple rule, without rewriting, reaches 0.500. "Rewrites, then simple rule" also reaches 0.367.

## 5. Memory limits

For a program, let *least* be the peak of its starting order with everything out, and *full* the peak with everything in. A limit is set by its share *s* between 0 and 1:

> B = least · (2 · full / least)^s

so *s* = 0 is the smallest memory of the first program, and *s* = 1 is twice "everything kept". A plan always fits at the start.

| | Limits |
|---|---|
| Training (`--limits tight`, default) | 75% with *s* in [0, 0.5], 25% in [0.5, 1] |
| Training (`balanced`) | half below *full*, half above |
| Tests | *s* = 0.1, 0.3, 0.4, 0.6, 0.9 |

**Why the lower half:** it is where rewriting and planning need each other (section 10.3).

## 6. Reward A

Default since 2026-12-27 (`--reward lagrangian`). With C the time, C₀ the starting time, B the limit, and **D the delivered program**, the fastest one met in the episode that fits:

| When | Reward |
|---|---|
| each step | (C before − C after) / C before |
| end of the episode | 100 · (C₀ − C of D) / C₀ |
| end, only if nothing fitted | the last state is judged, minus λ · 100 · (M − B) / B, with M its peak |
| failed action | − 1 |

### 6.1 The end judges the delivered program

Before, the end judged the **last** state, while the compiler receives the **best** one. An agent that found a good program and moved away from it lost the reward of what it had found.

| Episode: start 1.210 ms, best 0.444 ms (fits), last 0.726 ms (over the limit) | Reward of the end |
|---|---|
| last state judged | 100 · 0.40 = 40, minus the penalty |
| **delivered program judged** | **100 · 0.633 = 63.3** |

Exploring after a good program now costs nothing, except the small rewards of the steps: over an episode, their sum is at most ln(C₀ / C end), about 1 for a program 3 times faster.

`--judge last` gives the previous behaviour.

**Consequence.** Reward A now has the same goal as best-so-far: the best program of the episode that fits. Two differences remain:

| | Reward A | Best-so-far |
|---|---|---|
| Paid | at the end of the episode | at the step that finds a better program |
| Scale | the gain | exp(gain) |

The first one makes A harder to learn from: the agent must find out which of up to 150 actions deserved the reward.

### 6.2 The memory limit

A program over the limit is never delivered, so it earns nothing at the end. No penalty is needed when at least one state of the episode fits, which is always the case with the limits of section 5.

The multiplier λ serves only the episodes where nothing fits. It was also corrected (`lagrangian_violation.py`): the original controller (`lagrangian_pid.py`, unchanged) updates λ with (M − B) / B **also when it is negative**, so episodes far below their limit bring λ to 0. The error is now

> max(0, M − B) / B − tolerance, with a tolerance of 1% on average

as in PID Lagrangian (Stooke et al., 2020), where a cost is never negative.

| 400 episodes, one in four 20% over, the others far below | λ at the end |
|---|---|
| original | 0 |
| violations only | above 1, still rising |

### 6.3 No discount

`--gamma 1` by default: with 0.99, a gain paid 150 steps later would count for 22%.

**The earlier agent's reward A exactly:** `--gamma 0.99 --penalty original` (it judges the last state).

### 6.4 The other reward

`--reward best_so_far`: 100 × the improvement of the best score of the episode; score = exp((C₀ − C) / C₀) if the plan fits, −(M − B) / B if not. This score is the one of the feasibility-first method (`MEMORY_BUDGETS.md`, 8.7), but only a new best is paid. Used by jobs 20087689, 20088123, 20092085, 20096141 and 20096142.

## 7. Network

`policy_agent.py`, 324,000 weights, for PPO of stable-baselines3.

1. **Encoder.** Each row of the tables becomes 64 numbers. Twice, each row is updated from the rows it is linked to: an operation from its operands, users, neighbours and intervals; an interval from its two operations and its key; a key from its intervals; a summary of the state from all.
2. **Choice.** The type of action first, then its parameters. Illegal choices have probability 0.

| Action | How its parameters are chosen |
|---|---|
| `KEEP`, `OFFLOAD` | one score per interval |
| `DECOMPOSE_KEY` | one score per key, then per part |
| `REORDER` | one score per operation, then per place |
| **`REWRITE`** | **the rule, then the match, from the summary only** |

The last line is a known asymmetry: the network does not see each place where a rule applies.

`END` starts at a probability of 1%, so that episodes are not cut before anything is learned.

## 8. Training and logs

| Setting | Value |
|---|---|
| PPO | learning rate 3e-4, 1,536 steps per update, batches of 256, 8 epochs, clip 0.1, GAE 0.98, entropy 0.01 |
| Length | 200,000 steps, at most 150 actions per episode, 3 environments |
| Programs | 14: 8 small ones, `fc_2layer_4`, and 5 networks with 7 to 31 rotation keys (`make_agent_networks.py`, random weights) |
| Machine | CPU only, 4 cores, 8 GB |

**Everything is saved:** each episode (`*_episodes.csv`) and each step (`*_steps.jsonl.xz`: action, probability, value, reward, penalty, whole state). Results are written after each method, so a stopped job keeps them. `memory_gb` in the log is the memory of the job's processes.

**Effort.** Each test episode starts with empty caches; the number of programs compiled and the seconds are recorded for every method.

## 9. Baselines

| Method | Isolates |
|---|---|
| random legal actions | learning anything |
| network, not trained | the training |
| simple rule: keep what saves the most while it fits, no rewriting | rewriting |
| 50 random rewrites, each program planned by the simple rule | – |
| **50 guided rewrites, then the simple rule** (`best_first`) | **learning, against a good search** |
| two-phase agent | interleaving |

The simple rule is nearly optimal: equal to the exact plan (integer program) for the first program and its order in the 45 cases first computed; largest gaps found on finer limits: 0.067 (`rotations`), 0.034 (`mlp_8_8_x2`).

## 10. Results

### 10.1 Trainings

| Job | Commit | Reward | Limits | Result |
|---|---|---|---|---|
| 20087417, 20087672 | `7f7b4a5e`, `cddd3927` | A, γ 0.99 | 40 to 110% of the compiler's memory | 0.952 (random 0.970) |
| 20087689 | `cddd3927` | best-so-far | same | 0.832 |
| 20088122 | `f6e8cd23` | A, γ 0.99 | up to *full* | 0.747 (random 0.904, simple rule 0.575) |
| 20088123 | `f6e8cd23` | best-so-far | same | **0.586** |
| 20089875 | `6ee77913` | best-so-far | up to 2 × *full* | cancelled: 2 to 8 s per step on networks |
| 20092085 | `6f5da4f8` | best-so-far | same | out of memory at 78,336 steps |
| 20096141 | `dca88ae0` | best-so-far, interleaved | tight | 0.660 |
| 20096142 | `dca88ae0` | best-so-far, two-phase | tight | 0.647 |

**Three seeds, 70 cases (29 December):** two-phase best-so-far 0.659, two-phase reward A 0.681, interleaved best-so-far 0.698, interleaved reward A 0.837. Interleaving is rejected. Simple methods without learning do better (0.613, then about 0.586 with a better way to split the keys). Newest analysis: `Claude outputs/Research_iteration_6/JOBS_20111809_TO_16_ANALYSIS.md`.

One seed each, tested on the training programs. Results of different rows with different limits cannot be compared.

### 10.2 What the agent of job 20088123 learned

| | Trained | Random | Untrained |
|---|---|---|---|
| Time | 0.586 | 0.904 | 0.916 |
| Share of the best known gain | **90%** | 27% | 23% |
| Gain that comes from transfers | 99.9% | 100% | 91% |
| Delivered programs that were changed, of 128 | 17 | 16 | 21 |

It learned planning. It did not learn rewriting, and shows no sign of learned coordination. In 10 of its 16 test cases, the best known solution contains no rewriting.

### 10.3 Where the two decisions need each other

14 programs × 15 limits:

| Needed for the best known time | Cases |
|---|---|
| rewriting alone | 71 |
| **both together** | **69** (37 with a gain of 0.05 or more) |
| nothing to gain | 55 |
| planning alone | 15 |

The search behind this map is too shallow on the networks: the guided baseline gains 0.05 to 0.19 more than the simple rule there. "Both together" does not mean that the actions must be interleaved.

### 10.4 Score to beat

Job 20096141, before training:

| Method | 18 main cases | 70 cases |
|---|---|---|
| random | 0.913 | 0.915 |
| simple rule | 0.704 | 0.796 |
| random rewrites, then rule | 0.565 | 0.697 |
| **guided rewrites, then rule** | **0.501** | **0.642** |

The 18 cases were frozen before any result of the agents (`Results/test_cases_frozen.csv` of iteration 5).

### 10.5 During the training of jobs 20096141 and 20096142 (finished since)

| | Interleaved (about 74,000 steps) | Two-phase (about 110,000 steps) |
|---|---|---|
| Time, start of the training → last episodes | 0.90 → 0.86 | 0.91 → 0.65 |
| At about 74,000 steps | 0.86 | 0.71 |

Not a conclusion: one seed, before the final tests.

## 11. History of fixes

| # | Problem | Found by | Fix | Commit |
|---|---|---|---|---|
| 1 | plan decisions lost after a rewrite: constants recognized by their number | tests | recognized by their content | `ecc9cc22` |
| 2 | `REORDER` distances divided by the size of the batch | local test of the network | divided by the size of the program | `7f7b4a5e` |
| 3 | only averages were saved | review | every step and state saved | `cddd3927` |
| 4 | 30% of the limits impossible, 54% too large | limits recomputed | limits from *least* to *full* | `f6e8cd23` |
| 5 | rewriting could gain nothing below *full* | search without learning | limits up to 2 × *full* | `a2e829c8` |
| 6 | `KEEP` breaks the limit; 94% useless rewrites; returns | analysis of 7,831 episodes | restrictions of section 3.1 | `a2e829c8` |
| 7 | 2 to 8 s per step on networks | profile | one walk of the program for all the rules; 0.11 to 0.36 s | `6f5da4f8` |
| 8 | everything fits at the start in 65% of the episodes | limits recomputed | half below *full*, then `tight` | `dca88ae0` |
| 9 | out of memory (6 GB): up to 4,000 programs kept per process | failed job | 300 programs, 8 GB; stays near 4 GB (measured) | `dca88ae0` |
| 10 | results lost when a job stops | failed job | saved after each method | `dca88ae0` |
| 11 | test limits 20, 50, 80% missed the interaction zone | map of section 10.3 | 10, 30, 40, 60, 90% | `dca88ae0` |
| 12 | λ of reward A falls to 0 when most episodes end below their limit | reading the controller, test | it follows the violations only | next commit |
| 13 | effort of the methods unknown | review | compilations and seconds recorded | next commit |
| 14 | reward A judged the last program, not the delivered one | review | the delivered program is judged | next commit |

### 11.1 Tried and rejected

| Idea | Why |
|---|---|
| Hide `REORDER` every time memory is not short | 15 cases: better in 5, same in 7, worse in 3 |
| Offer all 92 rules | the search is lost among equal programs |

## 12. Known limits

- **Predicted times.** On an A100, the computation model ranks the versions of a program well (median rank 0.95, 114 programs, measured), but its values are 31% off in the median, and plaintext products are strongly underestimated. It is reliable at N = 2^14 only.
- **The plans were never executed on a GPU.**
- HEonGPU's bootstrap has no time model: programs that need it are refused.
- The compiler renumbers packed inputs after a rewrite: some decisions can be lost, or given to other data. The plan stays valid.
- The five networks are stress tests with random weights.
- Tests use the training programs. Five benchmarks are also in `final_llm_dataset.txt` and must be removed from it before a larger training.

## 13. Open

1. ~~Does interleaving help?~~ No, 3 seeds (section 10.1).
2. The same two agents with reward A: is a reward paid only at the end enough to learn from?
3. Seeds 1 and 2 for what is kept.
4. If the agent still does not prefer useful rewrites: one score per place where a rule applies (section 7).
5. A two-phase agent with restarts; comparisons at equal compilations and equal time.
6. Programs never seen in training.
7. The final ranking checked with the measured cost per operation, then plans on a real GPU. `gen_func_heongpu.cpp` changes its inputs in place and must be fixed first.

## 14. Files and commands

| File | Role |
|---|---|
| `scripts/compare_agents.py` | compares agents and simple methods over the seeds: limits met, time, keys, hypervolume, 95% intervals |
| `RL/fhe_rl/env_agent.py` | environment: actions, masks, rewards, limits |
| `RL/fhe_rl/agent_plan.py` | intervals, plans, memory and time |
| `RL/fhe_rl/policy_agent.py` | network |
| `RL/fhe_rl/algos/lagrangian_violation.py` | penalty and multiplier of reward A |
| `RL/fhe_rl/agent_baselines.py` | simple rule, random and guided rewrites |
| `RL/fhe_rl/agent_log.py` | logs |
| `scripts/train_agent_small.py`, `.sbatch` | training and final tables |
| `scripts/show_agent_episodes.py`, `scripts/analyze_agent_actions.py` | reading the logs |
| `scripts/make_agent_networks.py` | the five networks |
| `tests/test_agent_plan.py`, `test_env_agent.py`, `test_policy_agent.py` | tests |

```bash
sbatch scripts/train_agent_small.sbatch                          # reward A, interleaved
PHASES=two_phase sbatch scripts/train_agent_small.sbatch         # reward A, two-phase
REWARD=best_so_far sbatch scripts/train_agent_small.sbatch       # the other reward
JUDGE=last sbatch scripts/train_agent_small.sbatch               # reward A, last program judged
GAMMA=0.99 PENALTY=original sbatch scripts/train_agent_small.sbatch   # reward A as in the earlier agent
python3 scripts/show_agent_episodes.py logs/small_agent.<job>
python3 scripts/analyze_agent_actions.py logs/small_agent.<job>
```
