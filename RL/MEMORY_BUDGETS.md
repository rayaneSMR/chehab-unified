# Memory budgets of the constrained policy

State as of 2026-12-18 (branch `unified-ram-film`). How the constrained RL agent's memory budget is defined, sampled in training, given to the policy, enforced by a Lagrange multiplier, and set in evaluation and deployment. The memory comes from the peak-memory estimator (`RL/PEAK_MEMORY_ESTIMATOR.md`).

Contents: 1 problem · 2 previous design · 3 relative budgets · 4 range of r · 5 reward · 6 programs that cannot be estimated · 7 curriculum · 8 the multiplier (8.7: feasibility first, no multiplier) · 9 files and commands · 10 open

## 1. The problem

The agent rewrites an FHE program to make it faster, and the program it produces must fit the memory of the device it runs on. The limit is an input of the policy: one agent serves a laptop and a 141 GB GPU. So: which budgets does it see in training, and how does a device's memory become its input?

## 2. The previous design and why it was replaced

Before `cccb413a`, training sampled one of four absolute budgets, `[1500, 2000, 2600, 1_000_000]` MB, given to the policy as a one-hot.

| Aspect | Previous design | Problem |
|---|---|---|
| Budgets | four hand-picked values, the last meaning unconstrained | programs range from 1 MB to 166 GB: a fixed list is far above some and far below others |
| Binding | no training expression exceeded them (previous estimator) | the agent never had to trade speed for memory |
| Policy input | 4-value one-hot, also driving FiLM | any other budget snapped to the nearest; 32,000 MB could not be expressed |
| Unconstrained | any budget above 100,000 MB | the networks need real budgets above 100 GB |
| Reward | bonus 5 × (memory / budget) within budget | paid for using memory (section 5) |
| Estimate failures | the previous program's value, or 0 | a rejected program got another program's memory (section 6) |
| Curriculum | `--curriculum` accepted, never wired | no effect (section 7) |

## 3. Budgets relative to the program's own peak

For a program P with starting peak M₀(P), the budget is **B = r · M₀(P)** and the policy sees r. r < 1: make it fit; r ≥ 1: make it faster without exceeding B.

- **Scale-free:** r means the same for a 1 MB expression and a 166 GB network.
- **Binds by construction:** every r < 1 forces a reduction.
- **Deployment is one estimator call:** a device's memory B gives r = B / M₀.
- **Precedent:** memory-constrained compilers use budgets as fractions of the unconstrained peak, swept over the fraction (MOCCASIN, [arXiv 2304.14463](https://arxiv.org/pdf/2304.14463v2.pdf); dynamic tensor rematerialization, [arXiv 2610.14369](https://arxiv.org/pdf/2610.14369)).

**Training.** r is sampled per episode so that one policy learns every budget, as in constraint-conditioned safe RL (CCPO, Yao et al., NeurIPS 2023, [arXiv 2310.03718](https://arxiv.org/abs/2310.03718v2)), which also evaluates on unseen thresholds. r is **log-uniform** in [r_min, r_max] (halving and doubling equally likely), and 25% of the episodes are unconstrained (speed alone).

**Policy input,** observation key `budget_condition`:

| Value | Constrained | Unconstrained |
|---|---|---|
| log₂ r, clipped to [−4, 4] | log₂(B / M₀) | 4 |
| unconstrained flag | 0 | 1 |

log₂ makes r = 0.5 and 2 symmetric; the clip spans M₀/16 to 16 M₀; the flag separates "no limit" from "a large budget". FiLM conditions the whole policy on this vector (`policy.py`, `policy_film_b.py`). `noise_ratio` (current memory / B) tells the policy how close it is.

**Evaluation and deployment.** `options["budget"]` in MB is converted at reset to r = B / M₀ (1,000,000 MB or more = unconstrained); `options["budget_ratio"]` sets r directly. Planned grid: the benchmarks and a training sample over the trained range and beyond it (unseen budgets); the networks also on real device memories (GPUs of 24, 40, 80, 94, 141 GB and common RAM sizes, as MCUNet and Checkmate evaluate on real devices). ResNet34 needs about 77 GB on HEonGPU: it fits an 80 GB GPU, not a 40 GB one.

## 4. The range of r, measured

`scripts/payoff_table.py` (job 19879965, Lattigo) searched, for 1,994 training programs and the 69 benchmarks, the smallest (M_min) and the fastest (M_fast) program the rewrites reach (beam width 8, at most 75 rewrites). A budget teaches the trade-off only when M_min ≤ B < M_fast; below it is infeasible, above it does not bind.

| Programs (M₀) | n | M_min / M₀: p10, p25, median | M_fast / M₀: median, p90, max |
|---|---|---|---|
| all | 2061 | 0.75, 0.88, 1.00 | 1.00, 1.12, 33.8 |
| < 100 MB | 1728 | 0.80, 0.92, 1.00 | 1.00, 1.10, 1.5 |
| 100–500 MB | 128 | 0.61, 0.84, 0.98 | 1.02, 1.33, 33.8 |
| 500–2000 MB | 204 | 0.67, 0.73, 0.79 | 0.84, 1.17, 28.9 |

Half of the programs have no trade-off: on half of the small ones the program as given is both the smallest and the fastest.

| r in (log-uniform, 200 draws per program) | infeasible | binding | not binding |
|---|---|---|---|
| [0.751, 1.116] (chosen) | 54.3% | 8.5% | 37.2% |
| [0.95, 1.15] | 15.2% | 13.3% | 71.5% |
| [0.5, 1.5] (provisional) | 55.7% | 4.3% | 40.0% |

**Rule: r_min is the 10th percentile of M_min / M₀ and r_max the 90th percentile of M_fast / M₀**, so the budgets span the memory rewrites reach on 80% of the programs: [0.751, 1.116]. No common range binds more than 13% of episodes, because each program's interval is narrow and placed differently. [0.95, 1.15] binds most but would leave a device smaller than the program (r = 0.8) outside training. Per-program budget intervals were rejected: they need constants no method prescribes.

## 5. Reward: the budget-use bonus removed

Within budget the reward was the speed reward + 5 × M / B. Two equally fast programs at 500 and 1,900 MB under a 2,000 MB budget earned 11.25 and 14.75: the bonus paid for filling the budget. If memory buys speed, the speed reward already pays for it. Removed for both constraint methods and both metrics; within budget the reward is the speed reward alone.

## 6. Programs whose memory cannot be estimated

A program the compiler rejects has no memory. `_estimate` raises `EstimateError` (`env_unified.py`):

| Where | Now |
|---|---|
| reset in training | the expression is skipped and counted (`skipped_expressions`) |
| reset on an expression asked for (evaluation, deployment) | `EstimateError`: never report another program's number |
| a rewrite whose result cannot be estimated | undone, penalised −1, like the other invalid actions |
| masking | a candidate whose estimate fails is masked |

**Episodes end after `max_steps` = 75 actions, invalid ones included.** The invalid actions used to return before the step limit; a deterministic policy then repeated the same invalid action forever, and the first comparison runs were killed for memory during evaluation (65–67 GB). Fixed: every action goes through the same end of `step`. Counters `estimate_failures` and `skipped_expressions` are in the step info.

## 7. Curriculum

`--curriculum` adds a `CurriculumCallback` with three phases over equal thirds of training. Memory: r_max stays and r_min goes geometrically from min(1, r_max) to r_min (the agent first meets budgets the program already fits). Noise: absolute budgets from the loosest, one group more per phase. Without it the full range is sampled from the start.

## 8. The multiplier

### 8.1 Why one λ cannot serve a range of budgets

`PIDLagrangianWrapper` (A, Stooke et al., ICML 2020) keeps one λ and penalises the final reward by λ · 100 · max(0, e), e = (M − B) / B. Infeasible budgets push λ up; unconstrained and loose ones pull it down. λ settles at 0 (the constraint is never learned) or at its cap (every budget penalised equally, the unreachable ones included). One threshold per run is what a PID Lagrangian enforces; a range of thresholds needs the multiplier to depend on the threshold too.

### 8.2 Two conditioned multipliers

- **B, λ in the reward** (`--algo lagrangian_conditioned`): the same shaping with λ evaluated at the episode's own condition, updated by dual ascent on Σᵢ λᵢ eᵢ.
- **C, PPO-Lagrangian** (`--algo ppo_lagrangian`, Ray et al., 2019): the reward stays fixed; a cost critic estimates the episode's violation and the policy is updated with A = (A_reward − λ A_cost) / (1 + λ).

A toy check (5-step episodes, fast: reward +1 and memory +5, or small: memory −4) confirmed the diagnosis: A's λ hit its cap and the policy still ignored every budget; B and C met the reachable budgets and minimised the violation of the infeasible one.

### 8.3 First comparison on the real problem

Jobs 19902024 (A), 19902025 (B), 19902027 (C): 1.5M steps each, FiLM + GNN, budgets in [0.751, 1.116], `--method none` so the multiplier is the only constraint. Evaluation on the 69 benchmarks at r = 0.75 … 1.15 and unconstrained (job 19924830, `eval/budget_grid_19902024_19902025_19902027.csv`), medians:

| | within the reachable budgets (r = 0.75 → 1.15) | median violation of reachable budgets exceeded | median speed | programs whose result ignores r |
|---|---|---|---|---|
| A | 36 → 86% | 17 / 21 / 14 / 6 / 7% | 1.00 | 36 / 69 |
| B | 36 → 94% | 33 / 18 / 3 / 5 / 5% | 2.08 at r = 0.75, 1.00 from 0.95 | 16 / 69 |
| C | 27 → 77% | 17 / 18 / 5 / 9 / 21% | 1.00 | 44 / 69 |

At the end of training λ was 0 for A, 19.7–20 at every r for B (its cap) and 0.12–0.15 at every r for C (it starts at 0.1). None learned a price that depends on the budget:
- **B saturated because of infeasible budgets.** For 88.7% of the training programs M_min / M₀ > 0.751: most budgets below the starting peak cannot be met. A constraint with no feasible point has no finite multiplier, and since λ(r) could not tell those budgets apart from the others at the same r, it rose to its cap at every r: the failure of 8.1, one level down.
- **C barely moved** because it took one dual step per rollout (about 92 in 1.5M steps), against one per n_envs episodes for B.

### 8.4 The current design: λ(program, r), as in Feasible Actor-Critic

Whether a budget can be met depends on the program and r together. Feasible Actor-Critic (Ma et al., 2021) learns one multiplier per state as a network of the state, by dual ascent. Applied here, the state is the episode's start (`algos/budget_multiplier.py`, used by B and C alike):

    ν(s₀) = softplus(f_ψ(s₀)),   max_ψ Σᵢ ν(s₀ᵢ) · eᵢ,   λ(s₀) = min(ν(s₀), λ_max = 20)

- **Input s₀:** the program's GNN embedding (fixed embedder) and the budget input [log₂ r, unconstrained flag].
- **f_ψ reads them as the policy does:** FiLM of the embedding by the budget (`policy.CustomFeaturesExtractor`), then a (128, 64, 32) head. Read as one input among 258, log₂ r was ignored.
- **softplus, capped where λ is used**, so that a program pushed to the cap by its infeasible budgets can come back down at the budgets it meets (a sigmoid's derivative vanishes at the cap).
- **λ rises to its cap only where no rewrite meets the budget** (the policy then minimises the violation there, as FAC prescribes) and stays free elsewhere. Every episode is treated the same way; no payoff table and no gating are used.
- **Same dual schedule for B and C:** one step per n_envs finished constrained episodes, so they differ only in where λ acts (B: the final reward; C: every advantage of the episode).
- **Synthetic check:** a program P that meets every budget and Q that cannot go below M₀; after 3,000 dual steps λ(P, r) = 0 at every r; λ(Q, r) = 20 at r ≤ 0.95 and 0 at r ≥ 0.99. A 1.5M-step run takes about 3,500 dual steps.
- **Logs:** `lambda_r*` (mean λ of the last 512 episodes nearest each r), `lambda_at_cap` (estimates the share of infeasible budgets), `dual_updates`.

### 8.5 Result of the retrained B and C

B (19927755) and C (19927756) retrained with this multiplier, A (19902024) unchanged; 69 benchmarks, one training run each (job 19938294, `eval/budget_grid_19902024_19927755_19927756.csv`). *Within*: programs that meet a reachable budget. *Cost*: median (mean) C_exec over the fastest unconstrained result of the three policies.

| r | reachable | within A / B / C | largest violation of a reachable budget, A / B / C | cost A | cost B | cost C |
|---|---|---|---|---|---|---|
| 0.75 | 11 | 4 / 2 / 2 | 1756 / 33 / 33% | 1.00 (1.4) | 5.04 (20.9) | 2.78 (11.9) |
| 0.85 | 19 | 8 / 6 / 4 | 1719 / 18 / 18% | 1.00 (1.4) | 2.50 (9.3) | 2.07 (7.7) |
| 0.95 | 31 | 15 / 14 / 12 | 2418 / 12 / 19% | 1.00 (1.3) | 1.61 (3.7) | 1.53 (16.5) |
| 1.05 | 69 | 38 / 52 / 57 | 2813 / 16 / 15% | 1.04 (3.7) | 1.37 (2.8) | 1.34 (18.6) |
| 1.15 | 69 | 59 / 66 / 67 | 2560 / 6 / 5% | 1.07 (4.0) | 1.31 (2.7) | 1.51 (20.6) |
| unconstrained | | | | 1.00 (1.4) | 1.00 (1.4) | 1.28 (14.2) |

- **The policies now respond to the budget:** the result ignores r on 0 programs for B and 6 for C (1 and 23 before), and the largest violation of a reachable budget falls from 2797% (B) and 3047% (C) to 33%.
- **C gained most at loose budgets** (35 → 57 programs at r = 1.05, 53 → 67 at 1.15); B was already there (51 → 52, 65 → 66).
- **B is the better baseline:** it meets about as many budgets as C and keeps its speed when unconstrained, where C has programs hundreds of times slower.
- **Neither reduces memory below the start.** For r < 1 the median violation is 33.3, 17.6 and 5.3%, which is exactly 1/r − 1: the median program over its budget ends at M₀. They learned not to grow, not to shrink, so they meet fewer budgets below the start than A, although a rewrite that meets them exists.

### 8.6 Why B and C do not go below the start, and the rules that were missing

Analysis of 2026-12-21, done locally on the benchmarks and the training set; the prototypes are not yet in the repository (8.6.5).

#### 8.6.1 What the current rules can reduce

The payoff table's memory search (`scripts/payoff_table.py`, beam 8, up to 75 rewrites) was rerun on the 33 benchmarks whose smallest program is below 0.95 × the start, recording the rule of each step and the memory after it.

| Rules | Share of the memory removed along the 33 paths |
|---|---|
| `mul/sub/add-vectorize` | 88% |
| `rot-*-vectorize` | 9% |
| `rotate_k` (fewer rotation keys) | 2% |
| all others | under 1% |

- Almost every reduction comes from **packing**: the starting program encrypts each scalar input separately (benchmarks_14: 64 of its 101 MB are input ciphertexts); vectorizing puts them in a few ciphertexts (4 MB). The `rotate_k` rules then trade a little speed for fewer rotation keys (3 MB each at N = 2^14).
- **No path goes up before it goes down:** memory decreases or stays the same at every step. There is no trap that needs a temporary increase.
- Packing also makes the program faster, so speed and memory agree on these rewrites.
- With these rules, few budgets below the start can be met: 32 of the 69 benchmarks can go below 0.95 × M₀, 12 below 0.751; 10% of the training programs below 0.751.

#### 8.6.2 What B and C do: they use every action and come back to M₀

At r = 0.75, B's programs cost 5 times the fastest program (median), the starting programs 7 times. The first guess was that B stops after a few rewrites. `eval_budget_grid.py` now records, for every episode, the rules chosen (`actions`) and the memory after each (`memory_path`) (`03c1a78d`), and job 19966922 reran the evaluation with it. **The guess was wrong:**

| | actions per episode (median) | END as first action | episodes ending exactly at M₀ |
|---|---|---|---|
| A, every r | 11–15 | 0–2 / 69 | 12–16 / 69 |
| B, r = 0.75 → 1.15 | **75** (the limit) | 0–1 / 69 | **46** → 17 / 69 |
| B, unconstrained | 75 | 0 | 11 / 69 |
| C, r = 0.75, 0.85 | **75** | 0–1 / 69 | **61**, 47 / 69 |
| C, r ≥ 0.95 | 5–7 | 12–24 / 69 | 35–36 / 69 |

B, and C at tight budgets, never stop: they take all 75 actions and still end at the starting memory, more often the tighter the budget. Their actions therefore leave the memory unchanged or undo each other (identity rewrites such as `add-a-a+0` then `add-0-2`, or rewrites the compiler rejects, which are undone). 

**They loop on identity rewrites that cancel each other.** Most frequent actions:

| | actions |
|---|---|
| B, r = 0.75 | `mul-a+b-1-a+b` 17%, `mul-a-a*1` 17%, `add-a-a+0` 13%, `sub-0-0-0` 11%, `sub-0-2` 8%, `add-0-0+0` 8%, `add-0-2` 7%: all insert or remove ×1, +0, −0 |
| C, r = 0.75 | `mul-a-b-1-a-b` 40%, `exp-assoc-0` 14%, `mul-a-a*1` 8%, `mul-1-2` 8%, `mul-1` 7% |
| B, C at r = 1.05 and unconstrained | identities still frequent, but packing appears (`add-vectorize`, `mul-vectorize` 3–14%) |

One episode in full (B, r = 0.75, `expr_2`, M₀ = 30.6 MB): two `add-vectorize`, then `sub-a*b-0-a*b` (a·b → a·b − 0) and `sub-0-2` (a − 0 → a) alternately for the remaining 73 actions, memory 30.6 MB throughout.

What it means:
1. **The loop is a way of doing nothing without END.** A round trip costs almost nothing (the insertion loses 250/n of the speed reward, the removal gains 250/(n + 250)), and it ends on the starting program, so the memory penalty equals END's. Nothing makes END preferable.
2. **At tight budgets the policies stop packing**, the only rewrite that lowers memory with the current rules (8.6.1), although packing never raises memory on the smallest paths. Likely cause: λ at its cap for the infeasible budgets pushes toward touching nothing.
3. The loop costs 75 compilations per episode instead of about 10.

**Proposed fix: no return to a state already visited in the episode.** An action leading to an expression already visited in the episode is masked. This cannot remove an optimal policy: the final reward and the memory penalty depend only on the final program; the speed part of the step reward, (x − y)/x for C_exec going from x to y, satisfies (x − y)/x ≤ ln(x/y) (since 1 − 1/t ≤ ln t), and the logarithms sum to 0 around a cycle, so a cycle earns at most 0; the key part, (k − k′)/n, sums to exactly 0 (this holds for non-negative preference weights and the default `lambda_env = lambda_kl = 0`, whose bonuses are not sums of differences). **Implemented (`FHE_RL_NO_REVISIT=1`, `env_unified.py`).** Computing the result of every action to build the mask cost 102 ms per step against 55, so the block is lazy: an action whose result is already visited is treated as an invalid rewrite (reward −1, no compilation, state unchanged) and is masked from then on in that state. The visited set holds the expressions of the episode, reset at each episode. Off by default, so older runs are unchanged. Local test (WSL, 513 random steps on the benchmarks): 57 ms per step and 3 returns without it, 48 ms and 0 returns with it; on `expr_2`-like loops, `sub-a*b-0-a*b` → `sub-0-2` is masked after the first round trip.

#### 8.6.3 The missing rules: reducing the multiplicative depth

**Why depth matters for memory.** Each level of multiplicative depth adds one prime to every ciphertext and every key, and past a depth the program needs bootstrapping, whose keys alone take gigabytes. Lowering the depth therefore lowers almost every component of the peak.

**What the current rules cannot do.** They regroup products only for vectors, and only up to 4 factors (`assoc-balan-mul-*`). For scalar expressions they have neither associativity of `*` nor distribution. A long product `a·(b·(c·(d·…)))` keeps its depth, and so does a polynomial in Horner form `1 + x(1 + x(1 + …))`. Adding only local rules (associativity, distribution) does not help either: the depth goes down only after many rewrites that leave it unchanged, so neither a greedy search nor the policy finds the way (tested: 5 rewrites, depth 14 → 13).

**The prototype rule `reduce-depth`.** One action, applied to the whole expression at once (as the `de-rotate` rules are), and only where it strictly lowers the depth. It rewrites:
1. **every product of n factors** into the grouping of least depth: repeatedly multiply the two shallowest factors (tree-height reduction, Baer & Bovet 1968, Brent 1974; that this grouping is optimal follows from the exchange argument of Huffman's algorithm, with max in place of +);
2. **every polynomial of one variable with constant coefficients** into **Estrin's form** (Estrin 1960): pairs c₂ᵢ + c₂ᵢ₊₁x combined with x², x⁴, …; depth about log₂ d instead of d.

Both keep the value of the expression (checked on random inputs). C_exec is unchanged or lower on the benchmarks, higher on Horner polynomials (8.6.4).

**Implemented** in `pytrs/depth.py` (rule type `reduce-depth`, declared in `rules_depth.txt`). The environment loads it when `FHE_RL_EXTRA_RULES=rules_depth.txt` (files separated by `:`, relative to `RL/`); unset, the action space is the old one, so trained models still load. Through the environment (Lattigo, one step):

| Program | Memory | C_exec | Step reward |
|---|---|---|---|
| benchmarks_24 | 876.9 → 358.3 MB | 40,271 → 40,267 | +0.0001 |
| benchmarks_67 | 699.9 → 179.4 MB | 18,279 → 18,265 | +0.0008 |
| Horner degree 14 | 16,073.4 → 55.3 MB | 7,044 → 9,262 | −0.31 |
| benchmarks_6 (no deep product) | masked | | |

On some programs one application exposes new product chains and the action stays available; each application strictly lowers the depth of the subtrees it rewrites, so the sequence ends (benchmarks_24, 67: after 2 applications).

**Results, Lattigo, current compiler:**

| Set | Programs the rule applies to | Memory after / before |
|---|---|---|
| benchmarks | 27 / 69 | median 0.85, lowest **0.26** (benchmarks_67: 700 → 179 MB); lower in 25 of the 27 |
| training set | 6,115 / 41,233 (15%) | sample of 60: median **0.41**, lowest 0.27, lower every time |
| network expressions: `horner_poly_deg14`, `deg26` | 2 / 2 | **16,073 → 55 and 63 MB**: depth 14 → 4 and 26 → 5, no bootstrapping anymore |
| network expressions: activations of degree 2–4, convolutions, matmul, fc | — | no gain: their depth is already the least |

Example: benchmarks_22 goes down to 0.947 × M₀ with the current rules in 6 rewrites, and to 0.396 with this one action.

With this one action added (and no search combining it with the others, so a lower bound):

| Benchmarks that can go below | current rules | + `reduce-depth` |
|---|---|---|
| 0.95 × M₀ | 32 / 69 | **41 / 69** |
| 0.85 × M₀ | 19 / 69 | **27 / 69** |
| 0.751 × M₀ | 12 / 69 | **22 / 69** |

On 21 of the 27 programs it applies to, the single action goes lower than the best the current rules reach in up to 44 rewrites.

**What is and is not new.** Tree-height reduction and Estrin's scheme are classic compiler methods. What they bring here is the memory-reducing actions the policy lacked, at no cost in speed, which makes budgets below the start reachable, and so learnable, for many more programs. The new budget method itself (multiplier, reward) remains to be designed on top of it.

#### 8.6.4 A flaw found on the way: C_exec ignores depth

`pytrs/cost.py` counts operations in the tree, but not levels or bootstrapping. It rates the Horner form of `horner_poly_deg14` (16 GB, needs bootstrapping) as cheaper than Estrin's (55 MB): 7,044 against 9,262. A policy that optimizes speed is thus pushed toward the deepest forms. C_exec should charge an operation by the level it runs at, and charge the bootstraps.

**Implemented: C_exec of the compiled program (`fhe_rl/exec_cost.py`, `FHE_RL_EXEC_COST=compiled`).** The cost is counted in modular multiplications, on the program the compiler generates for the state (the one the memory estimator compiles anyway, so no extra compilation):

* **Additions:** one modular addition per coefficient and prime of the two polynomials, counted like the multiplications of a product by a plaintext. They were first left out: a program with only additions had a cost of 0, and no slowdown of it was seen by the reward. Measured, an addition takes 0.6 to 0.75 times a product by a plaintext. On 44 CHEHAB benchmarks as written (1.2 ms to 2 s), the measured time per counted operation is between 2.6 and 3.8 ns, and 1.1 ns for the three that only add.

* **Operations:** each one costs what textbook RNS-CKKS with hybrid key switching costs at the level it runs at (`joint_dp.Work`, the model of the joint placement). A key switch at level l works on l + 1 primes: the INTT of the polynomial, the decomposition of its digits into Q + P, the inner product with the key, and the ModDown. The levels are those of the compiler's program, replayed with its bootstraps (`joint_dp.as_compiled`).
* **Bootstraps:** each one costs the operations of Lattigo v5.0.7's bootstrapping circuit, counted from its source with the same model, on the bootstrapping parameters:
  * ModUp: two key switches (to and from the sparse secret), and the lift to the top level;
  * CoeffsToSlots and SlotsToCoeffs: one cost per DFT matrix, from `MultiplyByDiagMatrixBSGS`: one decomposition, one hoisted rotation per baby step, one plaintext product per vector, and one ModDown and key switch per giant step;
  * the conjugation;
  * EvalMod, once per part: the power basis and the Paterson–Stockmeyer products of its polynomial, then the double-angle squarings.

  The vectors and baby and giant steps of each matrix are those Lattigo itself reports (`benchmarks/memory_costs/btpcounts`, which now also records `giant_steps`).
* **No fitted constant.** Measured on the ResNet20 parameters (`oplatency`, job 19938238), the model gives these ratios:

  | ratio | model | measured |
  |---|---|---|
  | bootstrap / rotation at level 10 | 178.0 | 177.8 |
  | bootstrap / rotation at level 5 | 423.5 | 417.5 |
  | bootstrap / multiplication at level 10 | 171.3 | 169.9 |
  | multiplication / rotation at level 10 | 1.039 | 1.046 |
  | rescale / rotation at level 10 | 0.174 | 0.186 |
  | plaintext product / rotation at level 10 | 0.020 | 0.025 |

  The model counts no memory traffic, which is what the cheapest operations spend most of their time on: it underrates plaintext products by about 20%.

**Effect on the step reward of `reduce-depth`** (one step through the environment, Lattigo):

| Program | Memory | C_exec tree → compiled | Step reward, tree | Step reward, compiled |
|---|---|---|---|---|
| benchmarks_24 | 876.9 → 358.3 MB | 41,100 → 28,600 | +0.0001 | **+0.30** |
| benchmarks_67 | 699.9 → 179.4 MB | 45,900 → 17,500 | +0.0008 | **+0.62** |
| Horner degree 14 | 16,073 → 55 MB | 259,600 → 2,860 | −0.31 | **+0.99** |

With the compiled C_exec, speed and memory point the same way for depth: the rewrite that removes the bootstraps is the one that saves the most time. Step time is unchanged (46 ms with it, 47 ms without, 513 random steps). The no-revisit argument of 8.6.2 still holds, since this cost also depends only on the state. HEonGPU's bootstrap is not modelled yet (an error if asked).

#### 8.6.5 Next steps

1. Done (8.6.2): B and C do not stop early, they loop for 75 actions; next, which actions they loop on. The summary of 8.6.2 was produced by:
   ```bash
   python3 - <<'EOF'
   import csv, collections
   g = collections.defaultdict(list)
   for r in csv.DictReader(open("RL/eval/budget_grid_19902024_19927755_19927756.csv")):
       a = r["actions"].split()
       g[(r["model"], r["ratio"])].append((len(a), a[0] if a else "", float(r["m"]) / float(r["m0"])))
   for k in sorted(g):
       v = g[k]; n = sorted(x[0] for x in v)
       print(k, "actions median", n[len(n)//2], "| END first:", sum(x[1] == "END" for x in v), "/", len(v),
             "| ends at M0:", sum(abs(x[2] - 1) < 1e-6 for x in v))
   EOF
   ```
2. Done: `reduce-depth` in pytrs and in the environment (8.6.3), no return to a visited state (8.6.2). Next: retrain B and C with `FHE_RL_EXTRA_RULES=rules_depth.txt FHE_RL_NO_REVISIT=1`; the action space grows by one rule, so they are evaluated separately from the old models.
3. Recompute the payoff table with it (M_min falls for many programs, so more budgets below the start become reachable).
4. Done: C_exec of the compiled program (8.6.4). Next: train with it (`FHE_RL_EXEC_COST=compiled`); the evaluation scripts still report the tree C_exec (`test._get_split_costs`).
5. The new budget method: feasibility first (8.7), to be compared with A, B and C.

Prototypes (local, outside the repository): `C:\claude-work\shrink\estrin_rule.py` (the rule), `paths.py` (the payoff search with its path), `estrin_test.py` and `estrin_scan.py` (checks and scans), `bench_*.jsonl` (the 33 paths).

### 8.7 A new method without a multiplier: feasibility first (D)

**Why change the approach.** A, B and C all price the budget with a Lagrange multiplier, and their failures come from it. A has one λ for many budgets (8.1). B and C learn λ(program, r), which is finite only where the budget can be met: on the infeasible budgets, more than half of the episodes, it climbs to its cap (8.3, 8.4). The penalty also arrives only at the end of the episode, so no single step is credited for lowering the memory, and B and C learned not to grow rather than to shrink (8.5). Yet the problem itself states what to prefer, with no price to learn: meet the budget if possible, as fast as possible; otherwise come as close to it as possible (the rule FAC prescribes for infeasible budgets).

**The method** (`--method feasibility_first`, `env_unified.feasibility_score`, PPO with no wrapper):

1. **Deb's feasibility rules as a score** (Deb 2000, the constraint handling of evolutionary optimization). Given the budget B, the score of a state is:

       F(s) = exp(w · r(s))       if M(s) ≤ B, or the episode is unconstrained
       F(s) = −(M(s) − B) / B     otherwise

   r(s) is the reward vector from the start (speed (C₀ − C)/C₀, keys), with the preference weights w. A state within the budget scores above 0 and one over it below 0, so the three rules hold: within beats over; within, the faster wins; over, the smaller violation wins. exp keeps the order of w · r, equals 1 at the start, and has the slope of the speed reward there. Within the budget, memory earns nothing, as section 5 requires.
2. **The episode's objective is 100 · F(s_T)**, the score of its final program, undiscounted. The scale is that of the other methods' final reward. Undiscounted, because the episode is judged by its result alone; PPO's γ = 0.99 then only reduces the variance of the advantages (GAE, Schulman et al. 2016).
3. **It is paid as it accrues**, by potential-based shaping with potential F and γ = 1 (Ng, Harada and Russell 1999): each step earns 100 · (F(s′) − F(s)), and an invalid action −1 as in the other methods. Shaping of this form leaves the optimal policies unchanged. The return is exactly 100 · (F(s_T) − F(s₀)).

**What it changes:**
- **No multiplier:** nothing to learn, nothing to saturate, no dual step, no payoff table.
- **Infeasible budgets are handled by the same rule:** below the start, every step that lowers the memory earns its share of the violation removed, so the policy minimizes the violation without first learning that the budget cannot be met.
- **Memory is credited at the step that lowers it,** at no extra compilation (the memory of every state is estimated anyway). Meeting the budget pays the jump from below 0 to above 0 at that step.
- **Stalling pays nothing:** a step that changes nothing earns 0, whereas with γ < 1 in the shaping an episode stuck over its budget would gain by delaying its end (tested: +5.8 with γ = 0.99, 0 with γ = 1).
- **The optimum is the problem's definition.** The environment is deterministic and the return depends only on the final program, so a policy that maximizes it reaches, from each start, the fastest program within the budget if one is reachable, and otherwise the one with the least violation.

**Relation to published methods:**
- **Sauté RL** (Sootla et al., ICML 2022): puts the remaining budget of a cumulative cost into the state and replaces the reward once it is spent. Here the constraint is on the final state, not a sum.
- **Lexicographic RL** (Skalse et al., IJCAI 2022): one value function per objective. Here a single scalar carries the order.
- **CCPO** (Yao et al., NeurIPS 2023): thresholds as inputs, still Lagrangian.
- **FAC** (Ma et al., 2021): one multiplier per state, B and C here.

We found no published use of Deb's rules as a shaping potential for a budget-conditioned policy.

**Local tests** (WSL, Lattigo, with `reduce-depth`, no revisits and the compiled C_exec):

| benchmarks_67, reduce-depth then END | F(s₀) | F after | reward of the step | reward of END |
|---|---|---|---|---|
| r = 0.30 (below what any rewrite reaches but this one) | −2.333 | +1.859 | +419.2 | 0 |
| r = 0.75 | −0.333 | +1.859 | +219.2 | 0 |
| r = 1.05, unconstrained | +1.000 | +1.859 | +85.9 | 0 |

On 12 random episodes the sum of the rewards equals 100 · (F(s_T) − F(s₀)) to the third decimal, minus 1 per invalid action. A 512-step training run (2 environments) runs and saves `model_<job>_feasibility_first_film_a_gnn.zip`.

**Comparison.** D is trained like A, B and C (same data, policy, length and budgets), and evaluated with them on the same grid:

```bash
sbatch --export=ALL,ALGO=ppo,METHOD=feasibility_first,FHE_RL_EXTRA_RULES=rules_depth.txt,FHE_RL_NO_REVISIT=1,FHE_RL_EXEC_COST=compiled scripts/train_budget_multiplier.sbatch
sbatch --export=ALL,A=<A>,B=<B>,C=<C>,D=<D>,FHE_RL_NO_REVISIT=1 scripts/compare_budget_multipliers.sbatch   # section 8.8
```

### 8.8 How two methods are compared

**Models.** One training per seed and method. While trainings run, there is no `model_<job>_*.zip` (written when a training ends); the comparison then takes each run's checkpoint at the last training step all of them have reached, so that no method is judged after a longer training.

**Budgets.** 8 values of r evenly spaced in log r, as training samples them, from 0.357 to 1.116: the lowest r_min and the highest r_max of the two ranges used (0.751–1.116 without `reduce-depth`, 0.357–1.000 with it), and unconstrained. M_min comes from `payoff_depth/bench.csv`, computed with the same rules and C_exec as the training.

**Which method is better.** The order is that of the problem: the budget first, then the speed.
1. Budgets met: the share of the reachable budgets each method meets. If the 95% interval of the difference excludes 0, the method that meets more is better.
2. Otherwise the speed: the geometric mean of C_exec / C₀ over the cases where every run meets the budget, so that both are measured on the same cases (programs whose C_exec is 0 at the start, only additions, have no ratio and count for the budgets only). If the interval of the ratio excludes 1, the faster is better.
3. Otherwise the runs do not separate them.

The intervals are bootstraps over programs and seeds (Efron and Tibshirani 1993; over seeds as in Agarwal et al. 2021): 10,000 times, programs and seeds are drawn again with replacement and the difference is recomputed.

**Measured end to end** (`scripts/e2e_budget_methods.sbatch`). The same comparison on encrypted runs, on the 46 CHEHAB benchmarks of the earlier end-to-end evaluation (`chehab_benchmarks.txt`, written from the C++ benchmarks by `scripts/extract_chehab_benchmarks.py`; the 69 programs of `benchmarks.txt` are 43 CHEHAB benchmarks and 26 random programs). Every distinct program, the benchmarks as written included, is compiled for Lattigo, built, and run 3 times alone on a node. It gives the execution time, the peak RAM and C_exec as reductions against the benchmark as written, the number of rotation keys, and the budgets met by the measured peak instead of the estimated one. Rotation keys are given as a number, not a reduction: a benchmark as written has no rotation, so no key.

Its budgets are amounts of memory, the same for every program, as a device sets them: 48, 64, 80, 96 and 112 MB, the multiples of 16 MB at which at least one benchmark (without the two trees of 1,024 inputs, 5.8 GB) starts too big and can be rewritten to fit. The policy receives each one as r = B / M₀. Many benchmarks start within a budget and meet it without any rewrite, so the tables also give the share met among those that start too big ("too big: met").

**Whether a training still learns** (`scripts/training_progress.py`). For the last million steps, the share of episodes within budget and the C_exec reduction are taken as the median rollout of 10 equal parts and tested for a trend (Mann-Kendall), with the Theil-Sen slope as its size. Rewards are not compared: each method defines its own. With `--program_order file` (8.9) these curves also follow the part of the dataset being read, so a trend is not proof of learning.

### 8.9 The order of the training programs

Every environment read `final_llm_dataset.txt` from the top, in the same order. The 8 parallel environments therefore trained on nearly the same programs at the same time, and the last 30% of the file, whose programs are about twice as long, came as one block. In the logs of the six runs with seeds 1–3, the share of episodes within budget jumps from about 50% to 98% and back, at a different step in each run.

`--program_order random` draws, in each environment, a new random order for every pass over the dataset (random reshuffling, as usual in stochastic gradient training): each program is still seen once per pass, and a rollout mixes the whole dataset. The default stays `file`, so that earlier runs can be reproduced.

## 9. Files and commands

| File | Role |
|---|---|
| `RL/fhe_rl/env_unified.py` | relative budgets (`DEFAULT_MEM_BUDGET_RATIOS = (0.751, 1.116)`, `DEFAULT_UNCONSTRAINED_SHARE = 0.25`), `budget_condition`, `EstimateError`, the 75-action limit |
| `RL/fhe_rl/policy.py`, `policy_film_b.py` | FiLM on `budget_condition` |
| `RL/fhe_rl/algos/budget_multiplier.py` | λ(s₀) |
| `RL/fhe_rl/algos/lagrangian_conditioned.py`, `algos/ppo_lagrangian.py`, `algos/lagrangian_pid.py` | B, C, A |
| `RL/fhe_rl/callbacks.py`, `train.py` | curriculum, λ logs |
| `RL/fhe_rl/eval_budget_grid.py`, `payoff.py` | the budget-grid evaluation of a model |
| `RL/fhe_rl/compare_budget_methods.py` | the comparison of methods over several seeds (8.8) |
| `scripts/e2e_budget_methods.sbatch`, `e2e_budget_methods.py` | the same comparison on encrypted runs: execution time, peak RAM, keys (8.8) |
| `scripts/training_progress.py` | learning curves and trend test from the training logs (8.8) |
| `scripts/payoff_table.py` | M_min and M_fast per program |
| `scripts/train_budget_multiplier.sbatch`, `scripts/compare_budget_multipliers.sbatch` | the comparison |

```bash
python -m fhe_rl train --constraint mem --budget_ratios 0.751,1.116 --unconstrained_share 0.25 --algo ppo_lagrangian ...
python -m fhe_rl test  --constraint mem --budgets 24576,40960,81920,96256,144384 ...   # absolute MB, converted per program
sbatch --export=ALL,A=<job>:<job>:<job>,D=<job>:<job>:<job> scripts/compare_budget_multipliers.sbatch   # one job per seed
python scripts/training_progress.py A=<log>,<log>,<log> D=<log>,<log>,<log>                       # still learning?
```

The noise constraint keeps its absolute budgets and one-hot, so trained noise models still load; trained memory models must be retrained.

## 10. Open

1. Budgets below the start (8.5, 8.6): A, B and C retrained with `reduce-depth` and no revisits (jobs 19975751–53); then with the compiled C_exec.
2. The evaluation grid of r and the device memories (section 3).
3. The payoff table on HEonGPU.
4. How often rewrites are undone (`estimate_failures` in the training logs).
5. Compare the feasibility-first method D (8.7) with A, B and C.
