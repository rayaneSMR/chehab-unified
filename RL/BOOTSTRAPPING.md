# CKKS parameters and bootstrap placement in the CHEHAB compiler

State as of 2026-12-27 (branch `unified-ram-film`). How the compiler chooses the CKKS parameters, where it places bootstraps (three placements: lazy, Orion's, and the optimum for a fixed operation order, plus the joint placement of bootstraps and rescales), bootstraps on fewer slots, the trained networks of Orion's benchmarks, the audit of the generated programs, and the fixes. The memory estimator reads whichever program the compiler generates (`RL/PEAK_MEMORY_ESTIMATOR.md`), so none of this changes how memory is estimated; it changes the programs.

Contents: 1 parameters · 2 placements (2.5 bootstraps on fewer slots) · 3 comparison · 4 audit · 5 issues and fixes · 6 open · 7 trained networks

## 1. Parameter selection

Code: `src/fheco/dsl/compiler.cpp` (depth and choice), `src/fheco/ckks/ckks_params.cpp` (the selector).

1. **Depth:** the longest chain of level-consuming operations.
   - Lattigo: cipher × cipher products, squares and the program's rescales (Lattigo lets a cipher × plain product's scale grow; its bootstrapper scales the input down).
   - HEonGPU: every product of a ciphertext, plaintext products included, and squares (its generator rescales every product where it is computed).
2. **Levels:** depth + 1, at least 3. Depth above 12: 12 levels and bootstrapping at N = 2^16.
3. **Primes:** Q = one 55-bit prime + one 40-bit prime per level, scale 2^40; P = {45, 45}.
4. **Ring degree:** the smallest N whose 128-bit security bound holds Q + P.
5. **Bootstrapping:** N = 2^16, full slots, Hamming weight 192, P = max(4, ⌈√|Q|⌉) primes.

The network benchmarks (`benchmarks/dnn_tensor`) give their own parameters; only the ResNets bootstrap among them (LeNet and AlexNet have enough levels).

| Changed since the first unified version (`0eb699dd`) | Now |
|---|---|
| Lattigo depth | also counts the program's rescales (`015d20ae`) |
| HEonGPU parameters | the same selector as Lattigo (were hard-coded at N = 2^14, 8 primes) |
| HEonGPU depth | every product of a ciphertext (`7f419c21`) |
| HEonGPU bootstrapping | `regular_bootstrapping` with Lattigo's default layout (`9f0f9d23`) |
| ResNet P primes | 60 bits (HEonGPU's limit; 1,756 ≤ 1,761 bits at 2^16) |
| full_dnn, cryptonets first prime | 40 bits (outputs overflowed 33 bits) |
| small networks | secure N (2^13, 2^14), primes ≥ 30 bits |

Without bootstrapping the rule leaves one spare level (the audit measured about 1.4 unused levels per program); it is the rule's stated margin and costs one prime.

## 2. Bootstrap placement

Bootstraps are placed in `CKKSScaleManager::insert_bootstrap_operations`, after the rescales, by the placement `CKKSParams::bootstrap_placement` names (`--bootstrap-placement lazy|orion|optimal` in `dnn_tensor_benchmarks_runner_bin`).

| Placement | Where | Decides on | Objective | Applies to |
|---|---|---|---|---|
| lazy (default) | `src/fheco/ckks/level_dag.cpp` | ciphertext terms | none: bootstrap when forced | every program |
| Orion | `src/fheco/ckks/orion_placement.cpp` | layers | Orion's modelled latency | networks built with the DSL, no rewrites |
| optimal | `src/fheco/ckks/optimal_placement.cpp` (prototype `RL/fhe_rl/bootstrap_dp.py`) | ciphertext terms | number of bootstraps, exact for the operation order | every program |

### 2.1 Lazy

The program is simulated in topological order. An operation runs at the lowest level of its cipher operands and consumes its local depth (`LevelDAG::estimate_term_depth`, the levels the generator spends). When a level-consuming operation would leave its result below 0, or at level 0 while more level-consuming operations follow (on Lattigo a product must leave a level; a rescale, a mod_switch, and every HEonGPU product may reach 0), every operand too low is bootstrapped and is back at `l_eff`. The bootstrap goes on the ciphertext a rotation or negation came from, so one bootstrap serves all of a matmul's baby steps, and never on a ciphertext above scale Δ (Lattigo refuses it). After a bootstrap the levels of the terms already placed are recomputed, since the IR replaces every use of the bootstrapped term.

On a chain where a bootstrap restores the top level at a fixed cost, lazy places the fewest bootstraps (the greedy rule of the refuelling problem). It ignores the cost of operations and can bootstrap twice at a join.

Until `930132f1` the same file also built a per-term level digraph and a shortest path ("Orion-style"), which the placement ignored; that dead code is removed and lazy's bootstraps are unchanged.

### 2.2 Orion's placement

Orion (ASPLOS 2025, arXiv 2311.03470, Section 5; reference code `orion/core/level_dag.py`, `auto_bootstrap.py`, `network_dag.py`) assigns one level to every layer by a shortest path through a level digraph.

**Layers.** The DSL's layer functions open a layer while they insert their terms (`ir::Func::begin_layer`, `LayerScope` in `src/fheco/dsl/tensor.hpp`): `matmul` (dense, convolution, pooling) is a linear layer, `poly_activate` an activation, tensor `+`/`−` an add (Orion's `call_function`, the residual join). A DSL tensor is one ciphertext, so every layer reads and returns one ciphertext, as Orion's layer graph assumes. A term inserted later (a rescale) belongs to the layer of the product it completes; any other to its readers' layer. The IR merges equal terms, so two layers that compute the same thing on the same input share a term: a layer's output is its one ciphertext that no term of the layer reads, and its terms are those its output is computed from, up to other layers' outputs, so a shared term counts in every layer that uses it, as before the merge.

**Digraph.** Layer X consumes d_X levels (the most any path of its terms consumes), runs at an input level l ∈ [d_X, l_eff] and leaves l − d_X. An edge from a producer at l to a consumer at l' costs 0 if l' ≤ l − d (free drop), t_boot if l' > l − d and the producer can be bootstrapped with l − d ≥ 1, and ∞ otherwise. An add layer is never bootstrapped and keeps a level for its reader. Orion's published cost constants are used unchanged: a linear layer at level l costs 0.001 · (its diagonals) · l, others 0; t_boot = 3.41 · e^(0.18 · l_eff) + 4.81.

**Residual blocks.** Orion inserts a fork after a layer read by several layers (one bootstrap serves all readers) and collapses each fork-join region, innermost first, into an edge whose cost for each (fork level, join level) is the sum of its branches' shortest paths. Here each layer is split into an input node and an output node (Orion's fork, for every layer), and the graph is collapsed by series and parallel reductions on (l_eff + 1)² cost matrices: parallel = sum of branches, series = C(i, j) = min_k C1(i, k) + w(k) + C2(k, j). On a series-parallel layer graph (chains, nested residual blocks) this is exactly Orion's shortest path; on any other graph Orion's method is undefined and the placement stops with an error. The placement is then replayed on the program and fails if any operation would fall below level 0.

**Scope:** networks compiled without rewrites (`--optimizer none`); after RL rewrites the layers dissolve.

### 2.3 The optimum for a fixed operation order

The forward dynamic program of "Optimal Bootstrap Placement for CKKS Neural-Network Inference" (IACR ePrint 2026/3190, Section 4), run on CHEHAB's terms.

**Why terms.** On a series-parallel layer graph Orion's shortest path is already exact for its model (the paper finds Orion's count inside every residual block). At term level the optimum can also bootstrap inside a layer, and it applies to rewritten programs, where lazy is otherwise the only placement.

**Method.** Cipher terms are processed in program order; the state is the level of every live ciphertext. After each term the plan may bootstrap it (cost 1, back to l_eff); since a bootstrap replaces every use of its term, doing it later gives the same levels. Each state reached keeps its cheapest plan (the paper's Theorem 1). The rules are the compiler's own (2.1); replaying lazy under them reproduces the compiler's count. Two exact prunings:
- **Pareto dominance:** a state is dropped when another costs no more and has every live ciphertext at least as high (the rules only require levels to be high enough, so feasibility is monotone);
- **branch and bound:** a state costing more than the lazy plan is dropped (only when the lazy plan itself satisfies the rules).

**In the compiler.** `OptimalPlacement` (`src/fheco/ckks/optimal_placement.cpp`) is the same program on the IR: the cipher terms in topological order, `LevelDAG`'s depths and scales, the lazy placement as the bound, and per step only each state's parent and decision kept, so memory grows with the frontier rather than with the program. It prints `Optimal placement: B bootstraps, lazy L, max live V, max states S`, and checks its plan by replaying the levels.

**First results.** On the 490 local validation programs (7 s in total): the optimum never exceeds lazy; it needs 1 bootstrap instead of 2 on train/198 and train/199 (one earlier bootstrap serves two product chains); the largest frontier is 11 states, with up to 46 live ciphertexts. On AlexNet (179,216 terms, 259 live ciphertexts, no bootstrap needed) it solves in 18 s.

### 2.4 The joint placement of bootstraps and rescales

`RL/fhe_rl/joint_dp.py` (prototype) and `src/fheco/ckks/joint_placement.cpp` (in the compiler, same plans). The placements above take the rescales as fixed and count bootstraps; this one also chooses where to rescale and minimises the latency of the whole program, for a fixed operation order.

**Method.** The program is processed backwards. The state holds, for each term already read, the lowest level its readers need it at, at scale Δ and at scale Δ². Dropping a level is free and no operation is cheaper at a higher level, so each term runs at exactly the level its readers need: levels are not a decision. Two are left per term: the scale it is computed at (one rescale then serves all its readers at scale Δ) and whether it is bootstrapped. A state is dropped when another costs no more and needs no more; needing a term at scale Δ and level a counts as no more than needing it at Δ² and level a + 1 or above, plus one rescale. A beam limits the states.

**Bound.** Each reader of a term pays a share of it, the shares summing to 1, and may have it computed for itself alone, at the level and scale it needs. The least cost of a term under this relaxation is computed exactly by one forward pass over the program, for every need (a level at Δ, a level at Δ²). It never exceeds the true cost, since the one version that serves all the readers costs at least each reader's share of the version that reader needs, and it never decreases along a plan. It orders the beam, discards states that cannot beat the best known plan, and the least bound among the dropped states is a lower bound on every plan: the result states how far from the optimum it can be. The shares start equal; `--steps N` raises the bound by N subgradient steps on them (exponentiated, so they stay positive and sum to 1).

**Prior work on the bound.** Splitting a cost among the parts that use it to obtain a valid lower bound is known in AI planning as cost partitioning (Katz and Domshlak, 2008; saturated cost partitioning, Seipp, Keller and Helmert, JAIR 2020). What we add is its use for placing bootstraps and rescales together, as the guide of the search and as a certificate on its result. A web search found no such certificate in work on bootstrap placement; the search was not exhaustive.

**Prior work on the problem.** Placing bootstraps and rescales together to minimise the latency of every operation at its level is not new: Orbit (Zhou et al., USENIX Security 2026; ePrint 2026/213) solves it, and DaCapo (USENIX Security 2024) and ReSBM (ASPLOS 2025) manage scale and bootstraps together by heuristics. Orbit, read in full:

| | Orbit | joint |
|---|---|---|
| Decisions | level and scale of every operation and edge; a bootstrap per operation; any number of rescales per operation and per edge (a rescale may serve one reader only) | per term: Δ or Δ², bootstrap or not; one rescale serves all readers at Δ; levels follow from the readers |
| Scales | any scale between S_min and S_max (S_f ≠ S_min allowed) | Δ and Δ² only |
| Objective | Σ cost(op, input level) + bootstraps + rescales, profiled on Lattigo; mod-switch and upscale not charged (§4.4–4.5) | the same form, from the oplatency table; a level drop is free |
| Solver | integer linear program, Gurobi | backward search: dominance, beam, cost-partitioning bound |
| Scaling | compression (proved optimal, Thm 5.1); SISO partitions with complete tables (proved optimal when S_f = S_min, Thm 5.2); with S_f ≠ S_min an iterative scale choice with a penalty α = 0.2 chosen empirically (§5.3) | beam widened 16 → 256 |
| Guarantee | none on the whole network: the heuristics "do not guarantee global optimality" (§8); no bound or gap is reported | a lower bound on every plan, hence a stated gap (0.6% on ResNet34, 17.4% on ResNet50) |
| Topology | overlapping skip connections or multi-input/multi-output paths "may not be effectively compressed or cleanly partitioned" (§8) | any DAG; the cost grows with the beam |
| Networks | ResNet-20, SqueezeNet, AlexNet, MobileNet, VGG16, full size, ReLU as three composed Chebyshev polynomials, N = 2^17 (2^15 not secure), L_bts 16 or 12 | scaled-down ResNet20/34/50 (16×16, 8–64 channels, x²), N = 2^16 |
| Results | geo-mean speedup 19% over DaCapo, 73% over Orion, 52% over ReSBM (estimated cost for ReSBM); compile under 6 min | 22, 18, 17% below the best of lazy, Orion, optimal (modelled) |

What is ours, then, is narrower than the problem: the method (need-states with the Δ/Δ² exchange, beam search) and above all the bound, which gives a certificate on the whole program where Orbit's partitioned ILP gives none. Orbit's decision space is larger on two points (per-edge rescales, any scale), so on a program where those matter Orbit may find a cheaper plan than joint. Orbit reads MLIR from DaCapo's Python frontend and our programs come from the CHEHAB DSL, so the comparison runs on Orbit's side: `python -m fhe_rl.orbit_input <input.mlir> <cost.json> --orbit <orbit_output.mlir>` turns one of Orbit's benchmarks into the joint placement's trace, places it, and prices both plans with Orbit's latency table by the same rules (an operation at its input level, single or double by its plaintext operand, a rotation times its offset's NAF weight, the mean bootstrap; mod-switch and upscale apart). It holds at Orbit's sw51 setting (S_f = S_min = 2^51), where the scales are Delta and Delta^2. `scripts/compare_orbit.sbatch` runs it on the cluster.

First runs (one laptop, Orbit with 8 threads, Gurobi 14; ReLU and SiLU ResNet-20 of Orbit's artifact, N = 2^17, L_bts = 16):

| Benchmark | Orbit: bootstraps, rescales, cost | joint: bootstraps, rescales, cost | joint lower bound | Orbit compile | joint solve (Python) |
|---|---|---|---|---|---|
| ResNet-20 ReLU | 56, 914, 4402.85 s | 56, 914, 4402.69 s | 2456.1 s (not proved) | 130.6 s | 39.3 s |
| ResNet-20 SiLU | 38, 686, 3127.29 s | 38, 686, 3125.21 s | 1803.7 s (not proved) | 114.5 s | 48.7 s |

The two placers tie: the same counts and costs within 0.07%. The bound is weak on these programs (44% below the plan), so neither plan is certified. Orbit's own estimate of its plan is lower (4356.16 and 3082.71 s): every operation prices the same but the rotations (253.2 s against 300.8 s on ReLU), which its estimator counts lower after compression; the cause is not traced.

**Bootstrap inputs** may be at level 0. Lattigo documents a minimum of 1, but brings every input down to level 0 itself when q_0 / Δ is at least its message ratio 2^8 (here 2^15); measured at levels 0, 1 and 3, the error is the same (3e-8).

**In the compiler.** `dnn_tensor_benchmarks_runner_bin --joint-plan <latency.tsv | work> --export-program <x.json>` computes the plan on the program the compiler generates and writes it into the export as `joint_plan`:
- `bootstraps`, `rescales` (term → level), `level` and `degree` per term;
- `cost`, `lower`, `proved`, and `lazy_cost` (the generated program's own placement, as compiled).

The term ids are the export's: the plan is computed at export time, its bootstraps seen through, because inserting the bootstraps recreates their readers under new ids. The beam starts at 16 and widens by 4 up to 256 until the plan is proved. The plan is replayed and checked before it is written; an error is written instead of a plan, and does not stop the compilation. The generated program still follows `--bootstrap-placement`: the code generator rescales every product where it is computed and leaves the levels to Lattigo, so following the plan needs a generator change. Until then the plan is applied to the generated program by `joint_program.py`.

| ResNet20, latency table of job 19938238 | C++ | Python |
|---|---|---|
| ReLU: bootstraps, rescales, cost, lower bound | 4, 156, 250,015 ms, 235,719 ms | identical |
| ReLU: solve time | 10.9 s | 150 s |
| SiLU, textbook cost model (`work`) | 4, 181, 140,938,721 | identical, 216 s against 13 s |

On the larger networks (ReLU, the same latency table: they have ResNet20's parameters), compiler only:

| Network | Bootstraps | Rescales | Joint plan | As compiled (lazy) | Change | Lower bound | Solve |
|---|---|---|---|---|---|---|---|
| ResNet34 | 7 | 324 | 433.2 s | 594.3 s | −27.1% | 430.7 s (the plan is within 0.6% of the optimum) | 12 s |
| ResNet50 | 15 | 569 | 737.7 s | 994.8 s | −25.8% | 574.7 s (within 28%) | 65 s |

Modelled times, sums of the measured latencies; on ResNet20 the model overestimated both runs by about 20% but kept their ratio (2.4, Results). Measured since: ResNet34 −26.8%; ResNet50 −24.9% in one job and +6.8% in another (2.4, Real run).

Identical means the same bootstraps, rescales, level and degree of every term, and the same lower bound. The Python `check` replays the C++ plan to the same cost. The Go program `joint_program.py` writes from the compiler's plan is byte for byte the one it writes from its own.

**Running a plan.** `python -m fhe_rl.joint_program <export.json> <program.go> <latency.tsv> <out.go> [--plan export]` rewrites a generated Lattigo program so that it follows the joint plan: only the operations change. With `--plan export` it applies the compiler's plan; otherwise it solves itself. `PLACEMENTS="lazy joint" RUN=1` in `scripts/compare_bootstrap_placement.sbatch` runs it against lazy, with the compiler's plan.

**Shared rotations.** The generator decomposes a source once for all its rotations. Each of its k rotations is charged its own part and 1/k of the decomposition, which is exact when they run at one level and in a row.

**Costs.** `benchmarks/memory_costs/oplatency` measures each Lattigo operation at each level for a network's parameters (job 19938238, ResNet20, Xeon E5-2680 v4): a bootstrap takes 36 s at any input level, a rotation 28 ms at level 0 and 203 ms at level 10, a rescale 7 to 38 ms.

**Check.** `tests/test_joint_dp.py`: without a beam it equals an exhaustive forward search on 1,410 feasible random programs, and the bound never exceeds the optimum. `tests/test_joint_program.py`: on 18 random networks run on real ciphertexts (2 or 3 bootstraps each, insecure small parameters), the joint programs differ from the plaintext result by at most 5.1e-5.

**Results:** sums of the measured latencies, not runs (ReLU; the three networks have the same parameters, hence one latency table; beam widened to 256).

| Network | lazy | Orion | optimal (2.3) | joint | lower bound |
|---|---|---|---|---|---|
| ResNet20 | 324.7 s | 327.5 s | 318.7 s | **250.0 s** | 235.7 s |
| ResNet34 | 594.3 s | 570.4 s | 528.5 s | **433.2 s** | 430.7 s |
| ResNet50 | 994.8 s | 888.3 s | 1108.2 s | **737.7 s** | 628.3 s (35 steps; 574.7 s without) |
| bootstraps | 5 / 10 / 15 | 4 / 8 / 15 | 4 / 7 / 15 | 4 / 7 / 15 | |
| rescales | 42 / 71 / 104 | 42 / 71 / 104 | 42 / 71 / 104 | 156 / 324 / 569 | |

- The joint plan is 22, 18 and 17% below the best of the three others, with the fewest bootstraps.
- Counting bootstraps alone is not enough: on ResNet50 the three others place 15 each and differ by 25% in time, because the levels the rest of the program runs at differ.
- It is at most 6.1% above the optimum on ResNet20, 0.6% on ResNet34 and 17.4% on ResNet50.

**Lazy with products reaching level 0 (`--bootstrap-placement lazy0`).** Lazy keeps a Lattigo product's result at level 1 or more when more products follow (2.1), although a bootstrap accepts an input at level 0. `lazy0` drops that rule, to measure how much of the joint plan's gain it explains. It does the opposite: more bootstraps and a slower program (modelled with the same latency table, generated locally):

| Network | lazy | lazy0 | joint |
|---|---|---|---|
| ResNet20 | 5 bootstraps, 324.7 s | 6 bootstraps, 385.4 s (+18.7%) | 4 bootstraps, 250.0 s |
| ResNet34 | 10 bootstraps, 594.3 s | 11 bootstraps, 659.5 s (+11.0%) | 7 bootstraps, 433.2 s |

The joint plan is the same from either program, since it re-places every bootstrap and rescale. So the joint plan's gain does not come from reaching level 0. Using up every level before bootstrapping is the greedy rule of 2.1; it is optimal on a chain, but at a join it can leave both branches at the bottom, each then needing its own bootstrap (a likely cause, not traced). ResNet50 does not fit in the local machine's memory: it is to be generated on the cluster.

**Real run, ResNet20 (ReLU, Lattigo, job 19949960, one run each):**

| | lazy | joint |
|---|---|---|
| compute time | 260.5 s | **201.6 s** (−22.6%) |
| modelled | 324.7 s | 250.0 s (−23.0%) |
| bootstraps | 5 | 4 |
| level at the end | 3 | 0 |

The model overestimates both runs by about 20% (the latency table was measured on another node), but the ratio holds: measured 0.774, modelled 0.770. The output error is NaN in both programs, lazy included, so it does not come from the joint placement: the placeholder weights push values out of the range a bootstrap accepts. Correctness on real ciphertexts therefore still rests on the 18 random networks above, until the trained weights are available.

**Real run, ResNet34 (ReLU, Lattigo, job 19979125, node dn105, one run each, the compiler's plan):**

| | lazy | joint |
|---|---|---|
| compute time | 570.8 s | **417.7 s** (−26.8%) |
| modelled | 594.3 s | 433.2 s (−27.1%) |
| bootstraps | 10 | 7 |
| level at the end | 9 | 0 |

Measured ratio 0.732, modelled 0.729. The whole run (key generation and setup included) took 1037 s and 885 s: the setup, about 466 s, is the same in both.

**Real run, ResNet50 (ReLU, Lattigo, the compiler's plan, one run each per job):**

| | lazy | joint |
|---|---|---|
| compute time, job 19980673 (node cn245, joint first) | 799.7 s | **600.8 s** (−24.9%) |
| compute time, job 19979127 (node cn243, lazy first) | 582.6 s | 622.0 s (+6.8%) |
| modelled | 994.8 s | 737.7 s (−25.8%) |
| peak memory (job 19980673) | 170.1 GB | 167.9 GB |
| bootstraps | 15 | 15 |

The second job matches the model's ratio (measured 0.751, modelled 0.742). The first does not, and the gap is in its lazy run: the joint program took 622.0 s and 600.8 s in the two jobs, the lazy one 582.6 s and 799.7 s. The garbage collector takes 0% of the time in both programs, and the joint program uses slightly less memory, so neither memory nor collection explains the first job. One run per program is not enough on these nodes: the paper's numbers need repeated runs.

### 2.5 Bootstraps on fewer slots

**What it is.** A ciphertext holds n = 2^15 slots; a layer of a network often fills only the first few. Lattigo can bootstrap on 2^s slots (`LogSlots` of the bootstrapping parameters): it first folds the ciphertext, slot i of the result being the sum of slots i + j·2^s, and returns the folded values repeated in every block of 2^s slots. The result is exact when no two slots that can be non-zero are congruent modulo 2^s.

**Measured (job 20066102, ResNet20 parameters, `benchmarks/memory_costs/btpprecision`, 5 runs each).** The input is encoded on all slots, zero-padded, as the programs leave it, and bootstrapped with `Evaluate` (`Bootstrap` packs a sparse ciphertext and relabels it to all slots, which gave wrong values); Lattigo's own rule raises the message ratio by one bit per halving of the slots.

| slots | time | precision, worst / mean |
|---|---|---|
| 2^15 (all) | 30.9 s | 24.9 / 27.4 bits |
| 2^14 | 23.5 s | 23.5 / 25.8 |
| 2^13 | 23.1 s | 22.5 / 24.9 |
| 2^12 | 21.4 s | 21.8 / 23.9 |
| 2^11 | 21.5 s | 20.8 / 22.9 |
| 2^9 | 21.2 s | 19.1 / 21.0 |

The time saved stops near 31%: the part of a bootstrap that does not depend on the slot count remains. Each halving costs about one bit, because the fold multiplies the value by the number of blocks and Lattigo shrinks the message by that factor beforehand. Other settings of the bootstrap (job 20065774) give no gain: `angle2` 4.4 bits, `scale50` 17.5 bits, `deg62` and `angle4` slower for the same precision, `ratio6`/`ratio10` 1–2 bits less; `meta2` failed.

**Slot analysis (`RL/fhe_rl/slot_support.py`).** The export records each constant's non-zero slots (`support`, `src/fheco/code_gen/program_export.cpp`). The slots that can be non-zero are propagated over the program: an input fills every slot, add/sub take the union, mul the intersection, a rotation shifts them, other operations keep them. The slot need of a term is the least s at which its slots do not collide. The fold's copies are propagated too (`ghosts`): through a product a copy survives only where the other operand can be non-zero. `sparse_needs` recomputes, in program order, each bootstrap's need once the earlier ones are folded, and the output check verifies that no copy reaches the slots an output is read from (up to its last slot that can be non-zero).

**Placement on prices by slot need (`RL/fhe_rl/joint_dp.py --sparse <tsv> [--floor bits]`).** Each term's bootstrap is priced at the fastest measured slot count that covers its need and whose worst measured precision is at least the floor (all slots are always allowed). After a plan is found, any bootstrap whose need with the copies costs more than its price is repriced and the search repeated, with the previous plan (or lazy, if cheaper) as the bound; prices only rise, so the loop ends. The row `joint-then-sparse` places at the all-slot price and folds afterwards; `checked` is a plan's cost with every bootstrap at the slots it then needs, `bits` its least bootstrap precision.

**Results (modelled, the latency table of 2.4; ms).**

| Program | lazy folded (checked) | fewest folded (checked) | place, then fold (checked) | placed on slot prices |
|---|---|---|---|---|
| reduced ResNet20, no floor | 268,993 | 274,281 (285,333) | – | 207,113 (19.1 bits) |
| reduced ResNet20, floor 20.83 | 269,449 | 274,509 (285,561) | – | 207,341 (21.8 bits) |
| reduced ResNet20, floor 23.50 | 281,680 | 284,294 (292,899) | 213,978 (222,583) | running |
| trained ResNet20 (7.2), no floor | 4,261,400 (4,623,820) | 2,596,310 | 1,360,130 | 1,360,130, proved |

On the reduced networks (16×16 images, 8–32 channels) each slot need equals the layer's size (2^11, 2^10, 2^9). On ResNet20 at the CIFAR-10 shapes (placeholder weights, export 409 s and 36 GB) the five lazy bootstraps need 2^14, 2^13, 2^13, 2^12, 2^12, again the layer sizes, and folding them all changes no need. On the trained ResNet20 (140 lazy bootstraps) about one bootstrap in three goes back to all slots once the earlier ones are folded: lazy bootstraps inside the activations, where the copies are multiplied by other ciphertexts that carry copies too; no output is changed.

**Conclusion.** Orion already bootstraps every layer output on the next power of two of its size (`orion/core/auto_bootstrap.py`, `get_bootstrap_slots`) after placing at one price for all bootstraps. On the trained ResNet20 placing on prices by slot need gives exactly the plan placed at one price and folded afterwards (38 bootstraps, 591 rescales, 1,360 s, against 1,722 s on all slots): the saving is the fold's, which Orion has. Pricing by slot need is not a contribution; the fold with the copy check stays as a feature (a slot count from the analysis, checked against the copies, where a layer-size rule would fold a bootstrap inside an activation wrongly).

## 3. Comparison

`scripts/compare_bootstrap_placement.sbatch` (job 19928690) generates each network once per placement, counts the bootstraps of the Lattigo program, and with `RUN=1` builds and runs it (`RL/fhe_rl/datasets/bootstrap_placement/summary.tsv`); `python -m fhe_rl.bootstrap_dp` gave the optimum below on the lazy exports, and the compiler's `optimal` placement (job 19935329) generates programs with the same counts. Orion's column is job 19937971: 51, 87 and 120 layers, modelled latency 167.433, 302.546 and 475.482.

| Network | lazy | Orion | optimal |
|---|---|---|---|
| lenet, alexnet | 0 (no bootstrapping) | 0 | 0 |
| ResNet20 (ReLU, SiLU) | 5 | **4** | **4** |
| ResNet34 (ReLU, SiLU) | 10 | 8 | **7** |
| ResNet50 (ReLU, SiLU) | 15 | 15 | 15 |

The optimum is exact for the lazy program's operation order (Lattigo levels, l_eff = 10): 25,630 to 73,925 terms, up to 187 live ciphertexts (308 in ResNet50), at most 8 states kept after a step, solved in 1.8 to 7.9 s by the prototype; in the compiler, generating a network with the optimal placement takes as long as with lazy (34, 107 and 146 s). It removes 1 of ResNet20's 5 bootstraps and 3 of ResNet34's 10; ResNet50's 15 are already optimal. Activation (ReLU or SiLU) changes neither count.

Planned measures: bootstrap count, Orion's modelled latency, run time on both libraries, peak memory, output error. The joint placement (2.4) joins the comparison once it is in the compiler.

## 4. Audit of every program's levels

`scripts/audit_programs.py` (`scripts/audit_programs.sbatch`) compiles programs on both backends and replays their levels by the backend's rules without running them. It reports underflow (a level below 0), redundant bootstraps (input still at the top), wasted levels at a bootstrap's input, spare levels at the end, a Lattigo scale reaching Δ³, a bootstrap above Δ (`boot_scale`), and compile failures. Sets: the measured programs, the networks, the 69 benchmarks + 20 rewrites each, 200 training programs + 20 rewrites each (about 12,300 programs).

**Result (`02a7379d`, job 19908718):** no underflow, compile error or bootstrap above Δ on either backend. Networks: HEonGPU 66 bootstraps, 0 redundant, 0 wasted levels; Lattigo 60 bootstraps, 0 redundant, 28 wasted levels (a Lattigo product cannot reach level 0: an efficiency cost, not an error). Two Lattigo training programs (train/58, train/59) reach Δ³ before a rescale; Lattigo's `Rescale` divides by one prime, so levels and memory are right and the program is correct while its values stay below Q_l / Δ².

## 5. Issues and fixes

Items 1–32 concern the memory estimator (`RL/PEAK_MEMORY_ESTIMATOR.md` section 11).

| # | Issue | Found by | Fix | Commit |
|---|---|---|---|---|
| — | the placement ignored the program's rescales: ResNet20 got 2 bootstraps instead of 5 | the previous estimator's work | rescales count in the depth and the placement | `015d20ae` |
| 33 | ResNet34 on HEonGPU aborted ("Ciphertext modulus can not be rescaled!"): a level was charged for cipher × cipher products only, but the HEonGPU generator rescales every `multiply_plain` | `scripts/check_heongpu_levels.py` (replays HEonGPU levels without a GPU) | `CKKSParams::plain_mul_consumes_level` on the HEonGPU path | `9e90af6c` |
| 34 | `matmul`'s final rescale was charged on top of its products: 3 of every 10 levels unused | the checker's bootstrap input depths | under the flag a rescale costs nothing and a product may reach 0 | `cadba67c` |
| 35 | 27 of ResNet20's 33 bootstraps took a ciphertext at the top level: after bootstrapping a rotation's operand, the stale levels of its other rotations were bootstrapped again | the checker's history | levels recomputed after each bootstrap; the rotation's source bootstrapped instead. ResNet20 19 → 6, ResNet34 error → 11 | `acad95fc` |
| 36 | only one of two too-low operands was bootstrapped | the audit | every too-low operand (a loop) | `7f419c21` |
| 37 | the last level-consuming operation could go below 0 | the audit | a bootstrap also when the output would go below 0 | `7f419c21` |
| 38 | the HEonGPU depth counted cipher × cipher products only | review | every product of a ciphertext | `7f419c21` |
| 39 | items 35–37 applied to HEonGPU only | review | both backends | `7f419c21` |
| 40 | ResNet34 on Lattigo: "cannot BootstrapMany: initial Q/Scale" — a sum of plaintext products at scale Δ² was bootstrapped | the Lattigo remeasurement | scales tracked; a ciphertext above Δ is never bootstrapped; the audit checks it | `02a7379d` |
| 41 | the "Orion-style" level digraph was computed and ignored; its operands' levels could disagree at a join | reading the code | removed; Orion implemented on the layer graph (2.2) | `930132f1` |
| 42 | Orion aborted on every ResNet (`unordered_map::at`): a term's parents still list dead terms, which the topological order (the outputs' ancestors only) never gave a layer | job 19928690 | a reader outside the order is dead, by the rule that already marks terms no output depends on | `d8220803` |
| 43 | Orion then stopped on every ResNet ("layer 17 is read through two ciphertexts"; layer 2 in ResNet50): the IR merges equal terms, so a downsampling block's convolution and its shortcut share the rotations of their common input, tagged to the first | job 19935236 | a rotation or negation of a ciphertext from another layer is a view of it (it keeps its level and scale, the rule lazy uses for a rotation's source): its readers read the source's layer, and it is no layer output | `3ac37edd` |
| 44 | Orion then stopped on ResNet50 ("layer 2 is read through two ciphertexts", a product and a sum): a convolution and its shortcut also share a plaintext product where their diagonals are equal, which fix 43 does not cover | job 19935744 | the rule of 2.2 for shared terms, which replaces fix 43's view | `0559e12f` |
| 45 | Lattigo's bootstrap returns garbage without an error when its input's scale is slightly above Δ, which holds for every bootstrap of the six ResNet programs checked (ResNet20 with the three placements, ResNet34 lazy and Orion, ResNet50 Orion): rescaling leaves an input scale up to 5e-4 above Δ, and Lattigo cuts the ratio of its target scale to it down to an integer. With an input scale 1e-7 above Δ the error is 5e3, against 1e-7 when it is 1e-7 below | running joint plans on real ciphertexts; the ResNets' scales were simulated with their primes | the generated `bootstrap` helper declares the input at Δ, which costs a relative error equal to the deviation, and stops if the scale is not Δ to the nearest power of two | `3863ff81` |
| 46 | with common-subexpression elimination, two constants were one term when their packed integer values were equal, whatever their real values: every CKKS weight vector rounding alike (weights in (−0.5, 0.5) pack to ±1) was replaced by the first one; the reduced networks hid it (every convolution weight 0.05) | a trained convolution compiled and evaluated in plain arithmetic (7.3) differed by 0.78 on values up to 3.2 | equal constants must also have equal real values (`Expr::insert_const`, an `unordered_multimap`) | `6ddf276f` |
| 47 | the trained MLP and LoLa were built for 4,096 slots and run on ciphertexts of 8,192: a rotation by 4,080, meant as −16, moved values elsewhere. Evaluated on 8,192 slots the MLP gives class 8 instead of 7 (error 10.0) and LoLa an error of 6.8 | the plain check simulated the program's own slot count, so it passed; found before the first encrypted run | a program read from a network file has exactly the slots of its ciphertexts (`get_default_slots`). The reduced `mlp` and `lola` still have 4,096 | `e78d2079` |
| 48 | the trained ResNet20 could not run: 82,174 weight plaintexts of 5.8 MB, 474 GB; four stride-2 layers held 71,788 of them, because row-major packing moves each pixel of a halved image by a different distance | counting the distinct diagonals of each layer | multiplexed packing (7.2): 15,012 plaintexts, 87 GB | `e78d2079` |
| 49 | a network file written on Windows gave another program (71 rotations instead of 79 on the MLP): the carriage return after the output's name hid which layer is the last | the same network compiled from two files | the reader ignores it, the exporter writes the same file on every system, and a line that cannot be read stops the compiler | `e78d2079` |

## 6. Open

1. Run the programs of the three placements (section 3): only their bootstrap counts are known so far.
2. Lattigo's 28 wasted levels: letting a product reach level 0 before a bootstrap is possible, since bootstrapping an input at level 0 works (2.4). In lazy it costs more than it saves (`lazy0`, 2.4: one more bootstrap on ResNet20 and ResNet34); Orion and optimal do not use it yet.
3. The joint placement (2.4): ported into the compiler's solver; the code generator must still follow its plan (rescales it did not place itself, levels fixed per term) instead of `joint_program.py`; repeated runs of the three networks (one run each so far; ResNet50's lazy program took 583 s and 800 s in two jobs); check the output error with trained weights; a tighter bound on ResNet50.
4. The reduced ResNets compute invalid values (placeholder weights); the trained MNIST networks run on ciphertexts (7.5); the trained ResNet20 is compiled and checked in plain arithmetic, its encrypted run is `scripts/run_real_networks.sbatch`.
5. The other trained networks of Orion's benchmarks (section 7.6), and on HEonGPU: its generated program still encrypts a synthetic input instead of the test image, and its reduced `mlp` and `lola` have the slot mismatch of item 47.
6. Prior work found on the parameter side: a parameter sizer that ranks candidate parameter sets and places bootstraps for each (ePrint 2026/3190, Section 7.3); a configuration agent that tunes the parameter set, scales, bootstrap plan and packing together (FHE-Agent, arXiv 2511.18653). Choosing parameters together with the placement is therefore not open.

## 7. Trained networks (Orion's benchmarks)

### 7.1 Source

The FHE-DNN-Bench repository gives the 13 networks of Orion's Table 2 with trained weights (`data/weights/*.pt`, and `data/models/<id>-<hash>.npz` with one test input and its outputs), Orion's ReLU coefficients (`utils/models/orion_sign_coeffs.json`: three Chebyshev series of degrees 15, 15, 27 on [−1, 1], minimax) and a translator per compiler; there is none for CHEHAB. The networks are full size (ResNet20: 0.27 M weights, none zero), not the reduced ones of `build_resnet`. Orion's published figures for ResNet20 ReLU: 37 bootstraps, 618.2 s, output precision 4.84 bits, accuracy 93.21% clear and 93.4% encrypted; SiLU: 19 bootstraps, 301.4 s.

### 7.2 From weights to a compiled program

1. `benchmarks/dnn_tensor/real_nets/orion_export.py <model.npz> <out.txt> [--sign <orion_sign_coeffs.json>] [--silu]` recognises the network from its weight names (ResNet20, MLP, LeNet-5, LoLa; more in 7.6) and:
   - folds each BatchNorm into the convolution or linear layer before it: w·s and β + s·(b − μ), s = g/√(v+ε), b the layer's own bias, ε = 1e-5;
   - runs the network on the stored input with the exact activation and checks the stored outputs (largest difference: ResNet20 ReLU 3.7e-6, ResNet20 SiLU 3.4e-6, MLP 3.0e-6, LoLa 1.1e-6, LeNet-5 6.9e-7);
   - fits each activation on the range seen in that run, as Orion does. ReLU: the scale P = ⌈2·max|x|⌉ (`ReLU.fit`, margin 2 of `configs/resnet.yml`; P from 3 to 14). SiLU: one Chebyshev series of degree 127 interpolating SiLU at the 128 Chebyshev nodes of the range widened by the margin 2 (`Chebyshev.fit`), after x·prescale + constant maps it onto [−1, 1]. x² needs no fit;
   - writes the network as text: one line per tensor (`input`, `conv`, `linear`, `relu`, `chebyshev`, `quad`, `add`, `avgpool`) with its numbers, the input, and the outputs expected with the fitted activations (0.026 from the exact ones for ResNet20 ReLU, 0.0062 for SiLU, the same class).
2. `dnn_tensor_benchmarks_runner_bin --benchmark <mlp|lola|lenet|resnet20>_orion --network <file>` builds it with the DSL, on the parameters of `<name>`. DSL functions (`src/fheco/dsl/matmul.hpp`), whose constants are non-zero only on the tensor's slots:
   - `add_bias`: one bias per channel or per value;
   - `scale`: a plaintext product and a rescale (one level);
   - `chebyshev`: p = q·T_n + r on the largest power of two n ≤ degree (2T_nT_m = T_{n+m} + T_{|n−m|}), down to linear combinations of T_i below a baby-step bound (Paterson and Stockmeyer, 1973). The bound is the power of two with the fewest levels, then the fewest ciphertext products, then the fewest plaintext products; splitting down to degree 1 always reaches ⌈log2(degree+1)⌉ levels. Orion's polynomials take 4, 4, 5 levels (5, 5, 5 with the bound 2^⌈log2(d+1)/2⌉ used first);
   - `orion_relu`: x·step(x/P), step the three series in turn, the product by the integer P an addition chain (no level). With the 1/P product and x·step, 15 levels (Orion: 14).
3. Packing. Convolutions and pooling use **multiplexed packing** (Lee et al., ICML 2022, which Orion uses): with gap g, neighbouring pixels of a channel are g slots apart and g² channels fill the slots between them; a layer of stride s multiplies the gap by s (`multiplexed_slot`, `from_conv2d_multiplexed`, `from_pool_multiplexed`). A layer's cost is its number of distinct diagonals (one plaintext product each), and a strided layer then has few:

| products | row-major | multiplexed |
|---|---|---|
| LoLa | at least 1,168 | 252 |
| LeNet-5 | at least 11,307 | 2,973 |
| ResNet20, weight plaintexts only | 82,174 (474 GB) | 15,012 (87 GB) |

   The row-major counts of LoLa and LeNet-5 were taken before item 49's fix, with the last layer folded, which lowers them; ResNet20's are computed from the layer shapes. In networks that do not bootstrap, every layer but the last is folded onto the power of two above its output size (Orion's hybrid embedding). Networks that bootstrap are not folded, so that empty slots stay zero (2.5).
4. The generated Lattigo program reads its weights from `he/<function>_constants.bin` (the format of the HEonGPU programs), and the test image and expected outputs from the network file. It encrypts the image and prints, on the decrypted outputs, the largest error, its precision −log2(error) and the class (`NETWORK_CHECK`).

### 7.3 Check in plain arithmetic

`--export-values` writes the constants' non-zero values (float32) to `<export>.values`. `python -m fhe_rl.program_eval <export.json> --network <file>` evaluates the exported program slot by slot (rotation dest[i] = arg[i+k]; rescale, relin, mod-switch and bootstrap keep the values; a bootstrap may be folded on 2^s slots) and compares the outputs with the network file's. A tiny ReLU network (2×8×8, two convolutions, a stride-2 block with a 1×1 shortcut, two ReLUs, pooling, a linear layer) matches to 4.4e-8, a tiny SiLU one (two convolutions, one of stride 2, two series of degree 127) to 5.5e-8, and each stage alone (convolution, each series, the ReLU) to 1e-7; the evaluator is also the simulator for a precision search (errors added at the bootstraps).

### 7.4 ResNet20 (ReLU), trained

**These figures are those of the row-major program, which cannot run (item 48). They are to be computed again on the multiplexed one**, whose layers have about 5 times fewer products: the bootstraps should weigh more in the total.

Compiled on the cluster (export 212 s, 66.7 GB), outputs checked: 2.9e-6 (deeper ReLU) and 1.2e-6 (the current one), class 3 as the network.

Placements on the program with the current ReLU, all slots, modelled with the latency table of 2.4 (job 20095789):

| | bootstraps | rescales | modelled time |
|---|---|---|---|
| lazy | 111 | 1,353 | 4,571 s |
| fewest bootstraps (2.3) | 38 | 1,353 | 1,984 s |
| Orion (2.2), as compiled | 38 | 1,353 | 1,974 s |
| joint (2.4) | **37** | **705** | **1,621 s**, proved optimal |

With the deeper ReLU (5, 5, 5 levels; job 20091888): lazy 140 bootstraps, 5,599 s; fewest 56, 3,129 s; joint 38, 1,722 s, proved. The joint plan is 18% below Orion's placement on the same program, almost all of it from the rescales (705 against 1,353), which is what Orbit (2.4) also places; its 37 bootstraps equal Orion's published count. Orion's 618 s is measured on its own machine and cannot be compared with these modelled times (a bootstrap there takes under 17 s, here 31–36 s).

### 7.5 MLP, LeNet-5 and LoLa (MNIST), trained, on ciphertexts

One encrypted run each on the stored test image, on a laptop (WSL, 8 cores, Lattigo, `scripts/run_real_networks.sbatch`). All three give the network's class (7).

| | levels used | rotations (Orion) | largest output error | precision | circuit | peak RAM |
|---|---|---|---|---|---|---|
| MLP | 5 | 79 (70) | 0.0156 (outputs up to 13.9) | 6.0 bits | 1.25 s | 582 MB |
| LoLa | 5 | 59 (73) | 0.0118 (up to 9.6) | 6.4 bits | 0.89 s | 472 MB |
| LeNet-5 | 7 | 279 (282) | 0.00013 (up to 8.7) | 12.9 bits | 7.29 s | 5,102 MB |

The levels equal the depths Orion publishes (5, 5, 7). The precision here is that of the largest error on one image; Orion publishes mean precisions (4.6, 4.81 and 10.4 bits) with other parameters (26-bit scales for MLP and LoLa, 30 here), so the two do not compare directly. Its latencies (0.29, 0.23 and 2.93 s) are on another machine. Accuracy on the whole test set is not measured.

### 7.6 Layers over several ciphertexts

A tensor with more multiplexed slots than a ciphertext has S takes several: value slot i is slot i mod S of ciphertext ⌊i/S⌋ (`Tensor::ciphertexts`). At S = 32,768, AlexNet and VGG-16 need 2 for their largest layers, MobileNet and ResNet18 (64×64 images) 8.

- A linear layer is one matrix per pair (output ciphertext, input ciphertext), `PlaintextMatrix::blocks`. The baby-step rotations of an input ciphertext serve every output ciphertext, and the products of all input ciphertexts are added before an output ciphertext's giant-step rotation, so the rotations are (inputs × baby steps) + (outputs × giant steps), not one set per pair. The baby-step size is the power of two with the fewest of them, which for one ciphertext is the fewest rotation keys, as before.
- Activations, biases and sums work ciphertext by ciphertext. Grouped convolutions (MobileNet's depthwise ones) read the channels of their group only; pooling takes a kernel size.
- Orion's placement (2.2) counts one bootstrap per ciphertext of a layer's result, as Orion does (`get_num_output_cts`). The other placements work on operations and needed no change.
- Networks read: AlexNet, VGG-16 (CIFAR-10), MobileNet, ResNet18 (Tiny ImageNet), besides those of 7.2. The first and third reproduce their stored outputs (2.1e-5 and 3.2e-6). VGG-16 and ResNet18 are stored without an input (`.pt` files): they run on the image stored with ResNet20 and with MobileNet, and give the same class as those. The ImageNet networks (25 ciphertexts, 490,000 weight plaintexts and more) are left out.

A fix this needed: the compiler took a constant whose rounded values are all equal for one repeated number, and used its first value everywhere. Weights below 1/2 that fill every slot with one sign were affected; the networks of 7.2 leave slots empty and were not.

Check: `python tests/test_multi_ciphertext.py` (random networks on 2 and 4 ciphertexts, grouped and strided convolutions, sums, pooling, both activations, three placements) matches the networks to 5e-8 in plain arithmetic. Encrypted, the network on 2 ciphertexts gives an error of 9e-6 and the one on 4 an error of 2e-6. The first half of AlexNet with its trained weights (two convolutions, two series of degree 127, two poolings) matches to 3e-7; Orion's placement gives it 3 bootstraps, the joint one 1, proved optimal under its cost model.

### 7.7 Weights under a RAM budget

The compiler encodes every weight before the circuit, at the top level, and keeps them all: 87 GB for ResNet20. `python -m fhe_rl.weight_plan <export.json> <program.go> <latency.tsv> <out.go> [--budget 32GB]` rewrites the program in two ways.

1. **Each weight at the level it is used at.** A plaintext multiplied by a ciphertext of level l is read on l + 1 primes only; encoded there, it holds the same numbers on fewer primes. The results are the same and nothing is slower.
2. **Within a budget, some weights stay encoded and the others are encoded just before each use**, into one reused buffer. Keeping weight k takes (l_k + 1)·N words and saves its encoding time e_k. With the peak of everything else given by the memory model (`unified_memory`), choosing the kept weights is a 0/1 knapsack, solved exactly by dynamic programming (Bellman, 1957). The budget is compared with the peak of the memory model, with no margin; the runs with a budget below were planned with a 1% reserve, since removed.

Measured, encrypted, on a laptop (same machine as 7.5):

| | budget | weights kept | peak RAM | circuit |
|---|---|---|---|---|
| LoLa | none, as compiled | 253 | 472 MB | 0.65 s |
| | none, own levels | 253 | 384 MB | 0.65 s |
| | 340 MB | 138 | 325 MB | 1.26 s |
| MLP | none, as compiled | 396 | 582 MB | 1.04 s |
| | none, own levels | 396 | 479 MB | 1.00 s |
| | 340 MB | 152 | 325 MB | 2.29 s |
| random network, 4 ciphertexts | 3,072 MB (as compiled: 11,069 MB, predicted) | 2,584 of 9,001 | 3,067 MB | 43 s |

The encoding times come from `benchmarks/memory_costs/oplatency` (rows `encode`). On these small programs encoding costs up to twice as much in the circuit as in that table: Lattigo allocates one object per coefficient, and a collection comes every few megabytes of garbage. The 1% is of the memory in use, so collections should be much rarer on a large network; this is not measured yet.

**Together with the joint placement.** The kept weights depend on the levels, and the best levels on what the weights cost there. `joint_program --budget 32GB --encode <latency.tsv>` relaxes the budget with a price per polynomial of RAM (Lagrangian relaxation): each product by a weight also pays the cheaper of encoding it and of the room to keep it, the joint placement is solved with that cost, the knapsack gives the price the budget has at that placement, and so on until a price comes back. Every placement met is judged by its circuit plus the encoding its best plan leaves in it, and the best is kept, so it is never modelled slower than the joint placement followed by the knapsack. On the small networks tried so far the two are equal.

### 7.8 Next runs

`scripts/run_real_networks.sbatch` takes the new networks and `BUDGETS`, and the placement `together` for the last paragraph. To run on the cluster: ResNet20 at several budgets, then AlexNet, VGG-16, MobileNet and ResNet18. Compiling them is expected to take about 18 to 55 GB for their constants (16 bytes per slot).
