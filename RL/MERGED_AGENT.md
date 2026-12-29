# One agent for arithmetic programs and network layers

Code: `fhe_rl/merged_agent.py` (agent, training, test), `fhe_rl/layer_env.cpp` and `fhe_rl/rotation_env.cpp`
(fast networks), `fhe_rl/network_ram.py` (what a network needs besides its linear layers), `pytrs/rotation_sharing.py` (the rewrites as rules), `tests/test_merged_agent.py`.

## 1. Words used here

- **Network**: a whole neural network, e.g. ResNet-20. It is a chain of layers.
- **Linear layer**: one step of a network: a convolution, a fully connected layer or a pooling. All are the product of a
  matrix by the encrypted vector x. ResNet-20 has 23.
- **Pooling**: replaces each small square of an image by its average. It is a linear layer too: a matrix whose weights are fixed.
  Max pooling is not linear and is not used in encrypted networks here.
- **Depthwise convolution**: a convolution where each channel is filtered alone. MobileNet uses it, followed by a 1 x 1 convolution.
- **Shortcut**: a ciphertext kept aside during some layers and added to their result (ResNet).
- **Bootstrapping**: refreshes a ciphertext so that the computation can go on. It needs its own keys and matrices in RAM.
- **Activation**: the non-linear step between linear layers, here a polynomial. It is an arithmetic program.
- **Slots**: the positions of the vector that one ciphertext holds (8,192 or 32,768 in our networks).
- **Rotation by d**: moves every slot by d positions. It is the slowest operation of a linear layer.
- **Rotation key**: a large object that must be in RAM to rotate by one given distance. One key per distance.
- **Decomposition**: the first and longest part of a rotation. Several rotations of the *same* ciphertext can share
  one decomposition (known as hoisting).
- **Diagonal d of a matrix**: its entries at (row i, column i + d).

A linear layer is computed from the diagonals of its matrix. Its **plain form** has one rotation and one product by
a weight for each non-zero diagonal:

    result = rot(x, d1) * w1 + rot(x, d2) * w2 + ...

This is the simplest correct form. No grouping is decided in advance: the agent starts from it.

## 2. The layers' actions

The examples use a matrix with the 16 diagonals 0, 1, ..., 15. Its plain form has 15 rotations (distance 0 needs none).
Times are in modular multiplications per coefficient (section 5), for 8,192 slots, 6 primes and 2 special primes, at the top level.

### 2.1 share(b): fewer rotations

Rotating by a + b is the same as rotating by a, then by b. If several terms need the same last rotation by b, they are
added first and rotated once. `share(b)` does it for every term whose distance d has d - b among the distances left.

| form | rotations of x | rotations of sums | total | decompositions | time | peak RAM (MB) |
|---|---|---|---|---|---|---|
| plain | 1 ... 15 | none | 15 | 1 | 3,484 | 162 |
| after share(4) | 1, 2, 3, 8, 9, 10, 11 | 4 | 8 | 2 | 2,370 | 130 |
| after share(8) | 1, 2, 3 | 4, 8, 12 | 6 | 4 | 2,494 | 113 |

The form with the fewest rotations is not the fastest here: the rotations of x share one decomposition, those of sums each
need their own. This is why the agent is rewarded for time and not for the number of rotations.

The weights are plaintexts: rotating them is done when compiling and costs nothing at run time. After these two actions
the form is the baby-step giant-step form that libraries apply as a fixed block. Here it is a result of the agent's
actions, and other orders give other forms.

`share(b)` is made of three elementary rules, each true for all values:

    take_out   rot(x, a + b) * w      ->  rot(rot(x, a) * rot(w, -b), b)
    merge      rot(A, b) + rot(B, b)  ->  rot(A + B, b)
    compose    rot(rot(A, a), b)      ->  rot(A, a + b)

One take_out alone saves nothing, which is why the action applies it to all the terms concerned at once.
Offered: the distances of the layer with the most pairs of terms b apart, 80 at most.

### 2.2 fold(block): use the empty slots

When the layer's output fills only the first slots, the other slots are free. If the output has 4 values, the 16
diagonals are cut into 4 blocks of 4; each block is computed in its own part of the slots by the same rotations, and
the parts are then added up by 2 rotations.

| form | rotations of x | rotations that add up the parts | total | products by weights | time | peak RAM (MB) |
|---|---|---|---|---|---|---|
| plain | 1 ... 15 | none | 15 | 16 | 3,484 | 162 |
| after fold(4) | 1, 2, 3 | 4, 8 | 5 | 4 | 1,896 | 92 |

This is the hybrid method of Juvekar et al. (Gazelle, USENIX Security 2018). Its condition: it leaves partial sums in
the unused slots. A network that bootstraps needs zeros there, so folding is allowed only in its last layer.
Offered: on the plain form only, the smallest block that holds the outputs and each larger power of two, 16 at most.

### 2.3 key(s): fewer keys, less RAM

At first each distance has its own key, shared by all the layers that rotate by it. `key(s)` creates the key of s and computes
with it, in every layer of the network, the rotations whose distance is s away from another distance of their layer. For example
rot(x, 3) = rot(rot(x, 2), 1) needs only the key of 1. If another layer still needs the key of 3, that key exists, and every
layer uses it directly.
For one layer, on the form that ends section 2.1:

| form | keys | rotations | decompositions | time | peak RAM (MB) |
|---|---|---|---|---|---|
| a key per distance | 1, 2, 3, 4, 8, 12 | 6 | 4 | 2,494 | 113 |
| after key(1) | 1, 4, 8, 12 | 6 | 6 | 3,010 | 95 |
| after key(4) | 1, 4 | 6 | 6 | 3,010 | 84 |

The number of rotations does not change. With a key per distance, the rotations of x by 1, 2 and 3 share one
decomposition; computed one from another, they do not. So this action saves RAM and can cost time. It is the
action that makes the RAM budget a real choice for a layer.
Offered: the distances of the current layer and the gaps between neighbours, those with the most pairs first, 24 at most, and
only those that lower the number of keys of the network.

### 2.4 END

On an arithmetic program, the program is final. On a network, END goes to the next layer, and after the last one back to the
first. The network is final once the agent has gone through all its layers in a row without changing any, or after 40 actions
per layer. The agent can thus come back to an early layer once it knows what the others need.

### 2.5 The arithmetic programs' actions

They keep the rewrite rules of the main agent (`rules.txt`, `rotations_rules.txt`), each at one of 16 positions.

## 3. The random networks

There are too few real networks to learn from: LoLa, MLP, LeNet-5 and ResNet-20 have 33 linear layers, of which 20 are
different. Training on them would also make the test meaningless. The training networks are therefore drawn at random (5,000 by
default), and any network with one of the 20 real layers is discarded: they serve for the test only.

A layer is described by the distances of its non-zero diagonals, the number of output slots, and the number of slots. The
values of the weights are not needed: neither the time nor the RAM depends on them.

### 3.1 How a network is drawn

Half of the networks bootstrap: they have 32,768 slots, as the compiler's parameters for bootstrapping. The others have 4,096,
8,192, 16,384 or 32,768 slots, each equally likely. The number of linear layers is between 1 and 24 (ResNet-20 has 23),
log-uniform: halving and doubling it are equally likely. The pooling of the last step can add one. A layer that cannot exist, does
not fit in one ciphertext, or does not have between 2 and 2,000 diagonals is drawn again.

**A quarter are fully connected**: full matrices, each with as many columns as the one before has rows. Sizes are log-uniform
between 4 and 1,024. The diagonals of a matrix are all those from 1 - rows to columns - 1.

**The others are convolutional**, each layer taking the output of the one before. A third of these are plain, a third have
shortcuts, a third have depthwise convolutions:

1. The input image has a side among 4, 7, 8, 14, 16, 28, 32, 56, 64 and 1 or 3 channels.
2. After a convolution that keeps the image and the number of channels, the same convolution is repeated with probability 1/2,
   as the blocks of ResNets do.
3. Otherwise, with probability 0.15 (not for the first layer), an average pooling, by squares of 2 x 2 or of the whole image.
4. Otherwise a new convolution, drawn uniformly from these lists (a repeated value is more likely):

   | parameter | values |
   |---|---|
   | kernel side | 1, 3, 3, 3, 5, 5, 7 |
   | stride | 1, 1, 2 |
   | output channels | 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64 |

   The padding is half the kernel.
   - With shortcuts, a convolution that changes the image or the number of channels becomes the block of ResNets: this
     convolution, a second one that keeps the size, and a 1 x 1 convolution that reads the same input as the first.
   - With depthwise convolutions, it becomes the block of MobileNet: a depthwise convolution (kernel of 3 at least), then a 1 x 1.

   Both need enough layers left, and are not used for the first layer.
5. A network of several layers ends with a full matrix, after a pooling of the whole image if it would have more than 1,000
   inputs. Its number of outputs is log-uniform between 2 and 1,024.

The channels are placed in the slots as the compiler places them: after a stride of 2, the channels are interleaved with a gap
of 2 (the multiplexed packing of Lee et al., ICML 2022, `multiplexed_slot`). The diagonals follow: one for each different offset
between an input slot and an output slot. `tests/test_merged_agent.py` checks that these formulas give the layers of ResNet-20 that
the compiler wrote, for its three sizes of convolution and its pooling.

A depthwise convolution was also compared with the compiler's layers, on two layers of a small network.

Activations are not among the layers that the agent rewrites: they are arithmetic programs, and the other half of the
training is made of those. The RAM they need is counted (section 3.2).

### 3.2 What each network comes with

- **Folding**: in every layer for the networks that do not bootstrap, in the last layer only for the others.
- **Encryption parameters**, by the compiler's rule: a first prime of 55 bits, one of 40 bits per level, and 2 or 3 special
  primes of at most 60 bits. The number of primes is uniform between 2 and the most that 128-bit security allows for that ring.
  A network that bootstraps has the compiler's parameters for ResNets (11 primes and 3 special ones).
  Each layer runs at a level of its own, uniform between 1 and the top.
- **What it needs besides its linear layers**: a bias per layer, one ciphertext kept during the layers if it has shortcuts, and an
  activation after each layer but the last, the poolings and the shortcuts. Without bootstrapping it is a square, as in LoLa, MLP and
  LeNet-5. With it, Orion's SiLU or ReLU, equally likely, with the plaintexts and ciphertexts they take in the compiled ResNet-20,
  and the bootstrapping itself.
- **Budget**, one for the whole program, drawn anew at each episode: none with probability 0.25, otherwise log-uniform between
  the peak RAM of two simple methods on this same network. On every layer both apply, as long as one exists, the action that
  removes the most rotations. The first then keeps a key per distance; the second goes through the layers again and chooses,
  as long as one exists, the key that saves the network the most keys.

### 3.3 What came out (seed 1)

| | |
|---|---|
| networks | 5,000: 2,480 bootstrap; 1,081 have full matrices only; 564 have shortcuts; 761 have depthwise convolutions |
| linear layers | 35,348: 20,192 convolutions (57%), 11,105 full matrices (31%), 2,030 poolings (6%), 2,021 depthwise convolutions (6%) |
| layers per network | 1 to 25; median 5; mean 7.1; 870 networks have one layer, 1,438 have 10 or more |
| slots | 4,096: 656; 8,192: 625; 16,384: 627; 32,768: 3,092 |
| diagonals per layer | 2 to 2,000; median 79; 10% below 9; 10% above 768 |

On the first 200 of these networks (10th percentile, median, 90th percentile):

| | 10% | median | 90% |
|---|---|---|---|
| keys of the network, first simple method | 15 | 73 | 277 |
| keys of the network, second simple method | 5 | 14 | 29 |
| RAM of the first / RAM of the second | 1.08 | 1.26 | 1.77 |
| time of the second / time of the first | 1.12 | 1.25 | 1.58 |

These two methods are what makes the budget a real choice: the second needs less RAM and takes longer.

### 3.4 What is a choice of ours

The lists and probabilities of section 3.1, the shares 1/2, 1/3 and 0.25, the limits of 2 and 2,000 diagonals and of 24 layers, and the
largest numbers of choices offered (80, 16, 24) are design choices. None was tuned on the real networks. One layer of
LeNet-5 has 3,647 diagonals, more than any training layer.

### 3.5 The earlier rotation agent

`rotation_agent.py` was trained on 20,000 isolated random layers, not networks: 14,775 convolutions and 5,225 full matrices of 8 to
2,000 diagonals (median 230), without pooling. Its reward was the number of rotations, without RAM.

## 4. What the agent sees and how it decides

- **Arithmetic program**: a graph network turns the expression into 256 numbers, as in the main agent.
- **Network**: the agent looks at one layer at a time. Each available choice is described by 21 numbers (for
  `share`: the rotations it removes, the pairs it uses, the size of its distance; for `key`: the change of the network's time, RAM and number of keys;
  for both, whether the network already has the key). 20 more numbers describe the network and the layer: RAM relative to
  the budget, RAM already decided by the layers visited, layers left, time relative to the start, the parts of the RAM taken by
  keys, ciphertexts and weights, the share of the layer's keys that no other layer uses, and the part of the RAM outside the linear layers.
- **Decision**: first the rule, among the rewrite rules, share, fold, key and END; then where to apply it. The rule and the
  estimate of the future reward come from the same networks for both kinds of program.

The list of choices replaces a reading of the whole layer: a layer of 1,575 diagonals gives the agent at most 120 choices, so
its size is not a limit. The number of layers is not one either: they are visited one after another.

## 5. Time, RAM and reward

**Time**: modular multiplications, the same count for both kinds of program (`exec_cost.py`). For a layer: decompositions,
the rest of the rotations, products by weights, one rescale.

**Peak RAM**: that of the compiled program under the estimator (`PEAK_MEMORY_ESTIMATOR.md`). For a network:

    fixed objects + bootstrapping keys and matrices + keys x size of a key + weights + constants of the activations
    + ciphertext buffers + the buffer of shared decompositions + what a bootstrap adds while it runs

(or the peak while the bootstrapping is prepared, if it is higher). A key used by several layers counts once and the weights of
all the layers count. `network_ram.py` reads what lies outside the linear layers from the compiled program, once per network: it does
not depend on the rotations. Two layers that read the same ciphertext (a shortcut that changes the size) compute their common
rotations once, and these stay in RAM until the second layer: they are counted. The compiled program creates a ciphertext
buffer only when none is free, so their number is the most in use at once. Each keeps the largest size written into it, and
any free one can be taken, so all are counted at the largest level of the layers: an upper bound, exact for one layer. On 240
random networks of 1 to 17 layers after random actions, compared with the estimator applied to the program written out operation by
operation, the operations and the keys are equal, and the peak is never below: equal in the median case and at most 22% above. For
two compiled LoLa plans, the first layer's operations are the compiler's.

On whole programs that the compiler generated with a plan of the second simple method:

| network | the agent's count (MB) | the estimator (MB) | above by |
|---|---|---|---|
| MLP | 462 | 458 | 0.8% |
| LoLa | 283 | 276 | 2.5% |
| LeNet-5 | 3,502 | 3,388 | 3.4% |
| ResNet-20 (SiLU) with 1 x 1 kernels | 51,985 | 46,747 | 11.2% |

ResNet-20 was compiled with 1 x 1 kernels, because the whole one does not fit on the machine used. Most of its difference (3.8 GB of 5.2)
is its pooling, which uses the same weights several times: the compiler stores them once, the agent counts each use.

**Reward**: 100 times the change of this score at each action:

    within the budget    ln(1 + time at the start / time now)
    over the budget      - ln(peak RAM / budget)

The first is positive and the second negative, so a form within the budget always ranks above one over it (the feasibility
rules of Deb, 2000), and forms within it rank by speed. No penalty weight is needed. The logarithms keep the rewards of
networks, whose start is far from a good form, on the scale of those of the arithmetic programs.

**Training**: PPO. At each step 8 arithmetic programs and 56 networks advance by one action; one update uses both.
1,500,000 actions on programs come with 10,500,000 on networks. Discount 0.99, learning rate 1e-4, 15 passes over each rollout
of 2,048 steps, batches of 2,048, clipping 0.1, entropy 0.01.

## 6. From the agent to an encrypted run

    ROTATIONS=merged MERGED=RL/merged_agent_<job>.zip RAM_BUDGET=<MB> sbatch scripts/run_real_networks.sbatch

`merged_agent plan` writes the agent's forms and keys in the plan file that the compiler already reads (`--rotation-plan`): for
each layer, how each rotation is made and which rotations compute each diagonal. `MERGED=simple` writes the plan of the second simple method.
For another network, `python -m fhe_rl.network_ram <name>=<program.json>` adds what it needs besides its linear layers.

## 7. Limits today

1. **All the weights stay encoded in RAM.** The agent does not decide which weights to encode only when they are used.
2. **Activations** of a network are counted in the budget but not rewritten by the agent: they keep their fixed form. The time that
   the agent reduces is that of the linear layers; activations and bootstrapping take a fixed time on top.
3. **All the layers of a real network are taken at the top level** in the test and in the plan, while the compiled program runs
   some of them lower. This changes the time of a layer, not the size of the keys.
4. **One ciphertext**: layers whose input or output needs several ciphertexts are not covered (AlexNet, VGG-16, ResNet-18, MobileNet).
