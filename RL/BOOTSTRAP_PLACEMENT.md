# Bootstrap placement: lazy and Orion

CHEHAB places bootstraps in `CKKSScaleManager::insert_bootstrap_operations`, after the rescales,
with one of two placements chosen by `CKKSParams::bootstrap_placement` (`--bootstrap-placement
lazy|orion` in `dnn_tensor_benchmarks_runner_bin`).

| Placement | File | Decides on | Objective |
|---|---|---|---|
| lazy (default) | `src/fheco/ckks/level_dag.cpp` | every ciphertext term | none: bootstrap when forced |
| orion | `src/fheco/ckks/orion_placement.cpp` | the network's layers | Orion's modelled latency |

## 1. Lazy placement

The program is simulated in topological order. An operation runs at the lowest level of its
ciphertext operands and consumes its local depth (`LevelDAG::estimate_term_depth`, the levels the
code generator spends). When a level-consuming operation would leave its result below level 0, or
at level 0 while more level-consuming operations follow, its lowest operand is bootstrapped and is
back at `l_eff`. The bootstrap goes on the ciphertext the operand was rotated or negated from, so
that one bootstrap serves all of its rotations, and never on a ciphertext above scale Delta.

Before this change the same file also built a per-term level digraph and ran a shortest path on it
("Orion-style"), but the placement ignored that path: the bootstraps always came from the lazy
simulation. That dead code is removed; the bootstraps of the lazy placement are unchanged.

## 2. Orion's placement

Orion (ASPLOS 2025, arXiv 2311.03470, Section 5; reference code `orion/core/level_dag.py`,
`auto_bootstrap.py`, `network_dag.py`) assigns one level to every layer of a network by a shortest
path through a level digraph.

**Layers.** The DSL's layer functions open a layer of the function while they insert their terms
(`ir::Func::begin_layer`, `LayerScope` in `src/fheco/dsl/tensor.hpp`):

| DSL function | Layer kind | Orion counterpart |
|---|---|---|
| `matmul` (dense, convolution, pooling) | linear | `LinearTransform` module |
| `poly_activate` | activation | activation module |
| tensor `+`, `-` | add | `call_function` add (residual join) |

A tensor of the DSL is one ciphertext, so every layer reads and returns one ciphertext, which is
what Orion's layer graph assumes. Terms the compiler inserts later have no tag: a rescale or
relinearization belongs to the layer of the product it completes, any other term to the layer of
its readers.

**Nodes and edges.** A layer X consumes d_X levels: the most levels any path of its terms consumes,
from its input to its output. X runs at an input level l with d_X <= l <= l_eff and leaves its
result at l - d_X. An edge from a producer at level l to a consumer at level l' costs:

| Condition | Cost |
|---|---|
| l' <= l - d (the consumer drops levels) | 0 |
| l' > l - d, the producer can be bootstrapped, l - d >= 1 | t_boot |
| otherwise | infinite |

An add layer is never bootstrapped, and its result keeps at least one level when another layer
reads it (Orion's rule for `call_function` nodes). A ciphertext above scale Delta is not
bootstrapped either, as in the lazy placement.

**Cost model.** These are Orion's published constants, used unchanged:
- a linear layer at input level l costs 0.001 · (its diagonals) · l, and other layers cost 0;
- a bootstrap costs t_boot = 3.41 · exp(0.18 · l_eff) + 4.81.

**Forks and residual blocks.** Orion inserts a fork node after a layer read by several layers, so
one bootstrap of its result serves all of them. It then collapses every fork-join region, innermost
first, into one edge whose cost for each (fork level, join level) pair is the sum of its branches'
shortest paths.

Here every layer is split into an input node (level l) and an output node (the level its readers
get), which is Orion's fork for every layer. The graph is then collapsed by series and parallel
reductions on (l_eff + 1) × (l_eff + 1) cost matrices:
- a parallel reduction adds two branches, as Orion's aggregation does;
- a series reduction is the shortest path through a node: C(i, j) = min_k C1(i, k) + w(k) + C2(k, j).

On a series-parallel layer graph (chains and nested residual blocks: LeNet, AlexNet, the ResNets)
this is exactly Orion's shortest path. On any other graph Orion's method is undefined, and the
placement stops with an error instead of falling back to a heuristic.

The input is encrypted at l_eff. After the shortest path, the placement replays the program with
its bootstraps, as the lazy placement does, and fails if any operation would fall below level 0.

**Scope.** The layer tags exist only for the networks built with the DSL's layer functions and
compiled without rewrites (`--optimizer none`). After a rewrite the layers dissolve: Orion's
placement then reports the term it cannot place, while the lazy placement works on any program.

## 3. Comparison

`scripts/compare_bootstrap_placement.sbatch` generates each network once per placement, counts the
bootstraps of the generated Lattigo program, and with `RUN=1` builds and runs it. Results are in
`RL/fhe_rl/datasets/bootstrap_placement/summary.tsv`.

## 4. The optimum for a fixed operation order

`RL/fhe_rl/bootstrap_dp.py` computes a least-cost placement (cost = number of bootstraps) for the
program's own operation order. The method is the forward dynamic program of "Optimal Bootstrap
Placement for CKKS Neural-Network Inference" (IACR ePrint 2026/3190, Section 4). It runs on CHEHAB's
terms, not on layers.

**Why terms and not layers.** On a series-parallel layer graph, Orion's shortest path is already
exact for its own model; the paper itself finds the same bootstrap count as Orion inside every
residual block. At term level the optimum can also:
- bootstrap inside a layer;
- place bootstraps on rewritten programs, where layers no longer exist and lazy is the only other
  placement.

**State.** The cipher terms are processed in program order. The state after a step is the level
of every live ciphertext (computed, with a reader still to come). Right after a term is computed,
the plan may bootstrap it: this costs 1 and puts the term back at l_eff. A bootstrap in the IR
replaces every use of its term, so bootstrapping later, before one of its readers, gives the same
levels. For each state map reached, only the cheapest plan is kept (the paper's Theorem 1).

**Rules.** The levels follow the compiler's own rules, the ones the lazy placement applies:
- a term runs at its lowest operand's level and consumes its local depth;
- nothing goes below level 0;
- a product may not end at level 0 while level-consuming terms remain;
- a ciphertext above scale Delta is not bootstrapped.

Replaying the lazy placement under these rules reproduces the compiler's count, which validates
the model.

**Two exact prunings** keep the frontier small:
- *Pareto dominance.* A state map is dropped when another costs no more and leaves every live
  ciphertext at least as high. The rules only ever require a level to be high enough, so any plan
  that finishes from the dropped state also finishes from the other at no greater cost.
- *Branch and bound.* A state that already costs more than the lazy placement (a plan known to run)
  is dropped.

**First results** (490 validation programs, 7 s in total):
- the optimum never exceeds lazy;
- it needs 1 bootstrap instead of lazy's 2 on two training programs (train/198 and train/199);
- the largest frontier is 11 state maps, with up to 46 ciphertexts live at once.

The exported files of those two programs show 1 bootstrap: they predate later fixes to the lazy
rule, and the current rule replays to 2.

The networks are the next test:

    cd RL && python -m fhe_rl.bootstrap_dp ../build/placement_work/*/lazy/*.json
