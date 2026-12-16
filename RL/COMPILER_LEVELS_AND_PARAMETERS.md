# CKKS parameters and bootstrap placement in the CHEHAB compiler

State as of 2026-12-15 (branch `unified-ram-film`). This document records how the compiler chooses the CKKS parameters and where it places bootstraps, what changed since the first unified version (`0eb699dd`, 2026-09-29), the issues found and their fixes, and what the paper may claim.
The memory estimator reads whichever program the compiler generates (`RL/PEAK_MEMORY_ESTIMATOR.md`), so none of the choices below changes how memory is estimated. They change the programs that are measured.

Code: `src/fheco/dsl/compiler.cpp` (depth and parameter choice), `src/fheco/ckks/ckks_params.cpp` (the parameter selector), `src/fheco/ckks/level_dag.cpp` (bootstrap placement).

## 1. Parameter selection

### 1.1 The rule, the same on both backends

1. **Depth:** the longest chain of level-consuming operations in the program:
   - **Lattigo:** cipher × cipher products, squares and the program's rescales. Lattigo does not rescale a cipher × plain product; its scale grows, and the bootstrapper scales its input down.
   - **HEonGPU:** every product of a ciphertext, by a ciphertext or by a plaintext, and squares. The HEonGPU generator rescales every product as soon as it is computed (`multiply_plain` included), so each one takes a prime.
2. **Levels:** depth + 1, at least 3 (`std::max(max_mul_depth + 1, 3)`).
3. **Depth above 12:** 12 levels and bootstrapping, at N = 2^16.
4. **Primes** (`CKKSParamSelector::default_params`): Q = one 55-bit prime + one 40-bit prime per level, scale 2^40; P = {45, 45}.
5. **Ring degree:** the smallest N whose 128-bit security bound holds Q + P (2^12 up to 109 bits, 2^13 up to 218, 2^14 up to 438, 2^15 up to 881, else 2^16).
6. **Bootstrapping** (`default_params_with_bootstrap`): N = 2^16, full slots, Hamming weight 192, standard ring, bootstrapping P = max(4, ⌈√|Q|⌉) primes of 61 bits.

The network benchmarks (`benchmarks/dnn_tensor`) give their own parameters (`custom_params`); every other program uses the rule.

### 1.2 What changed since the first unified version

| | First version (`0eb699dd`) | Now |
|---|---|---|
| Lattigo depth | cipher × cipher products and squares | the same **and the program's rescales** (`015d20ae`): without them the ResNets got too few bootstraps (2 instead of 5) |
| Lattigo parameters | the rule of 1.1 | **unchanged** (`ckks_params.cpp` has not changed) |
| HEonGPU parameters | **hard-coded in the generator**: N = 2^14, Q = {60, 40 × 7}, P = {60}, no depth analysis. A program deeper than 7 levels failed | **the rule of 1.1**, the same selector as Lattigo |
| HEonGPU depth | none | every product of a ciphertext, plaintext products included (`7f419c21`) |
| HEonGPU bootstrapping | none | `regular_bootstrapping` generated with Lattigo's default layout (EvalMod 8 levels at 60 bits) (`9f0f9d23`) |
| ResNet presets | P primes 61 bits | **60 bits**: HEonGPU accepts at most 60, and Q + P = 1,756 ≤ 1,761 bits keeps 128-bit security at 2^16 (`9f0f9d23`) |
| full_dnn and cryptonets presets | first prime 33 bits | **40 bits**: the outputs (about 48) overflowed 33 bits on both libraries (`32a44e96`) |
| Small network presets | N = 2^9 (insecure, below HEonGPU's minimum), primes of 26–29 bits | secure N (2^13 or 2^14), primes ≥ 30 bits, the same for both libraries (`6bc1d5d5`, `3ce2b591`) |

Memory depends on the number of primes and on N, not on the primes' sizes, so the 33 → 40 and 61 → 60 bit changes do not change memory.

### 1.3 The spare level

Without bootstrapping, the rule gives one level more than the depth (at least 3). The audit (section 3) measured about 1.4 unused levels per program on average. This is the rule's stated margin; it is kept as it is and costs one prime per program.

## 2. Bootstrap placement

### 2.1 What the compiler does: lazy bootstrapping

`LevelDAG::get_bootstrap_locations` walks the program in topological order and tracks the level of every ciphertext.
- A ciphertext is bootstrapped **exactly when its next level-consuming operation would take it below the minimum level**, and only if more level-consuming operations follow.
  - The minimum is 0 for a rescale or a mod_switch, and on HEonGPU; otherwise 1.
  - On Lattigo a product must leave a level: the bootstrapper needs an input above Q0.
- After a bootstrap the ciphertext is at the top level (`l_eff`), and the levels of the terms already processed are recomputed.

This is **lazy (as-late-as-possible) bootstrapping**. On a chain of operations where a bootstrap restores the top level at a fixed cost, it places the fewest bootstraps: it is the greedy rule of the refuelling problem, and moving any bootstrap earlier can only add one.

### 2.2 It is not Orion's placement

The code is named after Orion (Ebel et al., ASPLOS 2025), and the earlier texts say "Orion-style". That is inaccurate:

| | Orion | CHEHAB compiler |
|---|---|---|
| Model | level digraph: one node per (layer, level) | the same digraph is built (`LevelDAG::build`) |
| Placement | **shortest path** in the digraph: chooses the level of every layer, minimising latency including bootstraps | the shortest path is computed (`LevelDAG::shortest_path`) but **not used**: `get_bootstrap_locations` places the bootstraps lazily and overwrites its levels |
| Bootstrap cost | depends on the level it restores | constant: `3.41·e^(0.18·l_eff) + 4.81` |
| Operation latency | per-layer model: more primes cost more | placeholder `0.001·(l_eff − level)` |
| Fork / join (residuals) | handled explicitly | the digraph gives each term a level independently, so the two operands of a join can disagree, which is why its result is not used |

The lazy pass was already the placement in the first unified version (`0eb699dd`). The fixes of section 4 made it correct, not Orion's.

### 2.3 Which gives better performance

- **On a chain:** lazy is optimal in the number of bootstraps (2.1). Orion cannot place fewer.
- **Where Orion can do better:**
  1. **Residual joins.** At a join, lazy bootstraps every operand that is too low, which can be two bootstraps; Orion can place one bootstrap before the fork that serves both branches.
  2. **Latency of the operations.** Orion can shift a bootstrap so that expensive layers (convolutions: many rotations and plaintext products) run at low levels, where each operation carries fewer primes. Lazy ignores the cost of operations.
- **Expected difference:** a few bootstraps at the ResNets' joins and some latency in their convolutions. None on the benchmarks and the training programs, which are mostly too shallow to bootstrap. Not measured: an upper bound for (1) is the number of joins whose two operands are both bootstrapped, which the level checker could count.
- **Memory:** unaffected in method. The estimator reads the generated program, whichever placement produced it.

### 2.4 What the paper may state

> Bootstraps are placed lazily: a ciphertext is bootstrapped exactly when its next level-consuming operation would take it below the minimum level. On a chain of operations this places the fewest bootstraps. Orion's latency-aware placement [Ebel et al.] can save bootstraps at residual joins and is orthogonal to this work: the memory estimator reads whichever program the compiler generates.

Decision (2026-12-15): keep the lazy placement; any text stating that the compiler uses Orion's placement must be corrected.

## 3. Audit of every program's levels

`scripts/audit_programs.py` (job `scripts/audit_programs.sbatch`, `fad1e581`) compiles programs on both backends and replays their levels by the backend's rules (`unified_memory.term_levels`), without running them. It reports per program:
- **underflow:** a level below 0;
- **redundant:** a bootstrap of a ciphertext still at the top level;
- **wasted:** levels left unused at a bootstrap's input;
- **spare:** levels left unused at the end, without bootstrapping;
- **scale:** a Lattigo scale reaching Δ³;
- **boot_scale:** a Lattigo bootstrap of a ciphertext above Δ, which Lattigo refuses (added with item 40);
- **no_compile:** the compiler fails.

It ran on four sets:
- **old:** the programs measured for the estimator;
- **nets:** the networks, re-exported on both backends;
- **bench:** the 69 benchmarks + 20 random rewrites each;
- **train:** 200 training programs + 20 random rewrites each.

About 11,500 programs in all.

**Result on the current compiler (`7f419c21`):**
- **Correctness, on both backends:** no underflow, no compile error and no Δ³ scale.
- **Networks:**

  | | Bootstraps | Redundant | Wasted levels |
  |---|---|---|---|
  | HEonGPU | 66 | 0 | 0 |
  | Lattigo | 60 | 0 | 28 |

  The 28 wasted levels come from the Lattigo minimum of 1 (2.1): a product cannot take a ciphertext to level 0 there. It is an efficiency cost, not an error.
- **Programs without bootstrapping:** about 1.4 spare levels on average (1.3).

**Rerun after item 40 (`02a7379d`, job 19908718, about 12,300 programs):** no bootstrap above Δ on any set or backend, also among the programs already measured, so no bench or train measurement is affected by item 40; still no underflow and no compile error; the networks keep the same counts (66 and 60 bootstraps, 0 and 28 wasted levels). Two of the 196 Lattigo training programs already measured (train/58 and train/59) reach Δ³ before a rescale (the `scale` check). Lattigo v5.0.7's `Rescale` divides by exactly one prime (`LevelsConsumedPerRescaling` is 1 outside PREC128), as the replay assumes, so levels and memory are right; the result stays at about Δ², and `Add` brings the other operand to that scale by an integer multiplication. The program is correct while its values stay below Q_l / Δ² (2^15 at level 1, the headroom of Δ at level 0): not a bug.

## 4. Issues and fixes

Numbering continues `RL/PEAK_MEMORY_ESTIMATOR_FIXES.md`.

| # | Issue | How it was found | Fix | Commit |
|---|---|---|---|---|
| — | The placement ignored the program's rescales and mod_switches: ResNet-20 got 2 bootstraps instead of 5 | the previous estimator's report | rescales count as level-consuming in the depth and the placement | `015d20ae` |
| 33 | ResNet34 on HEonGPU aborted with "Ciphertext modulus can not be rescaled!": the placement charged a level for cipher × cipher products only, but the HEonGPU generator rescales every `multiply_plain` | `scripts/check_heongpu_levels.py`, which replays the HEonGPU levels without a GPU | `CKKSParams::plain_mul_consumes_level`, set on the HEonGPU path: each cipher × plain product costs a level | `9e90af6c` |
| 34 | `matmul` ends with a rescale of its sum of plaintext products: the placement charged it on top of the products, leaving 3 of every 10 levels unused | the checker's depth of each bootstrap input | under the flag a rescale costs no level, and a product may reach level 0 | `cadba67c` |
| 35 | 27 of ResNet20's 33 bootstraps took a ciphertext at the top level: after bootstrapping a rotation's operand, the IR replaces every use, but the placement kept the old levels of the rotations already placed and bootstrapped each of them again | the checker's history of the first bootstraps at the top level | levels recomputed after each bootstrap; a rotation's or negation's source at the same level is bootstrapped instead, so one bootstrap serves every baby step. ResNet20: 19 → 6 bootstraps; ResNet34: error → 11 | `acad95fc` |
| 36 | Only one operand that was too low was bootstrapped: an operation whose two operands were both too low left one below 0 (Lattigo train, 198 of 199 rewrites of one program at level −1) | the audit | every operand that is too low is bootstrapped (a loop) | `7f419c21` |
| 37 | The last level-consuming operation of a program could take a ciphertext below 0, since a bootstrap was placed only if more such operations followed | the audit | a bootstrap is also placed when the output would go below 0 | `7f419c21` |
| 38 | The HEonGPU depth (parameter choice) counted cipher × cipher products only, while its generator spends a level on each plaintext product: a program with several in a row could run out of levels | review of items 33–35 | the HEonGPU depth counts every product of a ciphertext | `7f419c21` |
| 39 | Items 35–37 were first fixed on HEonGPU only; Lattigo's placement had the same stale levels | review | the fixes apply to both backends; only the minimum level differs (2.1) | `7f419c21` |
| 40 | ResNet34 on Lattigo stopped with "cannot BootstrapMany: initial Q/Scale = 0.000000 < 0.5*Q[0]/MessageRatio": Lattigo leaves a cipher × plain product at scale Δ² until its explicit rescale; when that rescale had no level left, the placement bootstrapped its operand, a sum of such products still at Δ², which Lattigo's bootstrapping refuses. Item 39 brought the rotation walk and the recomputed levels to Lattigo, which exposed it; the audit did not check the scale of a bootstrap's input | the Lattigo remeasurement (job 19898054), resnet34_relu and resnet34_silu | the placement tracks each ciphertext's scale by the generator's levels, and a ciphertext above Δ is never bootstrapped: the bootstrap goes on the ciphertext its products read, at Δ. The audit counts bootstraps above Δ (`boot_scale`) | `02a7379d` |

## 5. Consequences for the measurements

Items 36–39 change the generated programs on both backends: bootstrap counts, levels and, through the HEonGPU depth, parameters. The measurements taken before `7f419c21` remain valid for the programs they measured, but they are not the programs the compiler generates now. Remeasured on the current compiler (`scripts/measure_unified_lattigo.sbatch` and `scripts/measure_unified_heongpu.sbatch`, submitted 2026-12-15):

| Set | Lattigo | HEonGPU |
|---|---|---|
| bench: 69 benchmarks at random-walk steps 0, 10, 20, 40 (276 programs) | rerun | rerun |
| train: 50 training programs at the same steps (200 programs) | rerun | rerun |
| networks | rerun (the networks of `RL/PEAK_MEMORY_ESTIMATOR.md` 7.3) | rerun (all except resnet50: predicted 188.8 GB, above the H200's 141 GB; alexnet: needs N = 2^17) |

Already measured on the current placement (HEonGPU): resnet20_relu −0.10%, resnet20_silu −0.11%, resnet34_relu −0.17% (`RL/PEAK_MEMORY_ESTIMATOR.md` section 7.3).

## 6. Open

1. **Lattigo's 28 wasted levels** (section 3): letting a product reach level 0 before a bootstrap would need the bootstrapper to accept such an input. To decide.
2. **Orion's placement** (section 2): not planned. It needs Orion's latency model and its handling of residual blocks; the current shortest path is not usable as it is.
