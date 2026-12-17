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

## 4. Next: the optimum for a fixed operation order

The scheduler of "Optimal Bootstrap Placement for CKKS Neural-Network Inference" (IACR ePrint
2026/3190) is a forward dynamic program over the joint level state of all ciphertexts live at each
step of a fixed operation trace. It returns a placement of least total cost over all eligible
refresh sites, needs no region decomposition, and accepts any non-negative additive per-refresh
cost. Its running time is O(n · (L + 1)^K), with K the number of ciphertext groups live at once.
On CHEHAB's layer graphs K is at most 2 (one skip connection), so it is the exact reference
against which lazy and Orion can be measured.
