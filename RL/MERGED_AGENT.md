# One agent for arithmetic programs and network layers

Code: `fhe_rl/merged_agent.py` (agent, training, test), `fhe_rl/layer_env.cpp` and `fhe_rl/rotation_env.cpp`
(fast layers), `pytrs/rotation_sharing.py` (the rewrites as rules), `tests/test_merged_agent.py`.

## 1. Words used here

- **Network**: a whole neural network, e.g. ResNet-20. It is a chain of layers.
- **Linear layer**: one step of a network, a convolution or a fully connected layer. Both are the product of a
  matrix by the encrypted vector x. ResNet-20 has 23 linear layers.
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

At first each distance has its own key. `key(s)` creates the key of s and computes with it every rotation whose distance
is s away from another distance of the layer. For example rot(x, 3) = rot(rot(x, 2), 1) needs only the key of 1.
On the form that ends section 2.1:

| form | keys | rotations | decompositions | time | peak RAM (MB) |
|---|---|---|---|---|---|
| a key per distance | 1, 2, 3, 4, 8, 12 | 6 | 4 | 2,494 | 113 |
| after key(1) | 1, 4, 8, 12 | 6 | 6 | 3,010 | 95 |
| after key(4) | 1, 4 | 6 | 6 | 3,010 | 84 |

The number of rotations does not change. With a key per distance, the rotations of x by 1, 2 and 3 share one
decomposition; computed one from another, they do not. So this action saves RAM and can cost time. It is the
action that makes the RAM budget a real choice for a layer.
Offered: the distances of the layer and the gaps between neighbours, those with the most pairs first, 24 at most, and only
those that lower the number of keys.

### 2.4 END

The agent decides that the form is final. An episode on a layer has at most 40 actions.

### 2.5 The arithmetic programs' actions

They keep the rewrite rules of the main agent (`rules.txt`, `rotations_rules.txt`), each at one of 16 positions.

## 3. The 20,000 random layers

There are too few real layers to learn from: LoLa, MLP, LeNet-5 and ResNet-20 have 33 linear layers, of which 20 are
different. Training on them would also make the test meaningless. The training layers are therefore drawn at random, and
the 20 real ones are removed: they serve for the test only.

A layer is described by the distances of its non-zero diagonals, the number of output slots, and the number of slots. The
values of the weights are not needed: neither the time nor the RAM depends on them.

### 3.1 How one layer is drawn

With probability 0.15 a full matrix, otherwise a convolution. The number of slots is 4,096, 8,192, 16,384 or 32,768,
each equally likely.

**Full matrix** (fully connected layer): rows and columns each drawn log-uniformly between 4 and 2,048 (halving and doubling
are equally likely). Its diagonals are all those from 1 - rows to columns - 1. Rejected if rows + columns exceeds the slots.

**Convolution**: each value drawn uniformly from its list (a repeated value is more likely).

| parameter | values |
|---|---|
| image side | 4, 7, 8, 14, 16, 28, 32, 56, 64 |
| input channels, output channels | 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64 |
| kernel side | 1, 2, 3, 3, 3, 5, 5, 7 |
| stride | 1, 1, 2 |
| gap of the input | 1, 1, 2, 4 |
| padding | 0 or half the kernel |

The gap is the spacing of a channel's pixels in the slots: after a stride of 2, the channels are interleaved with a gap of
2 (the multiplexed packing of Lee et al., ICML 2022). The channels are placed in the slots as the compiler places them
(`multiplexed_slot`), and the diagonals follow: one for each different offset between an input slot and an output slot.
Rejected if the stride does not divide the image side, if the image is smaller than the kernel, or if the input or the
output does not fit in one ciphertext.

A layer is kept if it has between 8 and 2,000 diagonals, is not one of the real layers, and was not drawn before.

### 3.2 What each layer comes with

- **Folding**: allowed for half of the layers, at random, because real networks allow it in some layers only.
- **Encryption parameters**, by the compiler's rule: a first prime of 55 bits, one of 40 bits per level, two special primes of
  50 bits. The number of primes is uniform between 2 and the most that 128-bit security allows for that ring; the
  level the layer runs at is uniform between 1 and the top.
- **Budget**, drawn anew at each episode: none with probability 0.25. Otherwise log-uniform between the peak RAM of two
  simple methods on this same layer. Both first apply, as long as one exists, the action that removes the most
  rotations. The first then keeps a key per distance; the second chooses, as long as one exists, the key that saves the
  most keys.

### 3.3 What came out (seed 1)

| | |
|---|---|
| draws | 37,005, of which 20,000 kept |
| kept | 14,775 convolutions (74%), 5,225 full matrices (26%) |
| rejected | 14,395 convolutions that cannot exist or do not fit; 1,086 with too few or too many diagonals; 1,521 repeated; 3 real |
| slots | 4,096: 4,067; 8,192: 4,530; 16,384: 5,413; 32,768: 5,990 |
| diagonals | 8 to 2,000; median 230; 10% below 35; 10% above 1,103 |

Matrices are 26% of the layers kept although 15% are drawn, because many convolutions are rejected.

On 1,500 of these layers (10th percentile, median, 90th percentile):

| | 10% | median | 90% |
|---|---|---|---|
| RAM of the plain form / RAM of the first simple method | 1.70 | 3.58 | 9.52 |
| keys, first simple method | 10 | 31 | 81 |
| keys, second simple method | 3 | 5 | 8 |
| RAM of the first / RAM of the second | 1.16 | 1.53 | 2.58 |
| time of the second / time of the first | 1.10 | 1.26 | 1.68 |

### 3.4 What is a choice of ours

The lists of section 3.1, the shares 0.15, 0.5 and 0.25, the limits of 8 and 2,000 diagonals, and the largest numbers of
choices offered (80, 16, 24) are design choices. None was tuned on the real networks. One layer of LeNet-5 has 3,647
diagonals, more than any training layer.

## 4. What the agent sees and how it decides

- **Arithmetic program**: a graph network turns the expression into 256 numbers, as in the main agent.
- **Layer**: each available choice is described by 20 numbers (for `share`: the rotations it removes, the pairs it uses,
  the size of its distance; for `key`: the change of time, RAM and number of keys). 12 more numbers describe the layer:
  RAM relative to the budget, time relative to the start, the parts of the RAM taken by keys, ciphertexts and weights.
- **Decision**: first the rule, among the rewrite rules, share, fold, key and END; then where to apply it. The rule and the
  estimate of the future reward come from the same networks for both kinds of program.

The list of choices replaces a reading of the whole layer: a layer of 1,575 diagonals gives the agent at most 120 choices, so
its size is not a limit.

## 5. Time, RAM and reward

**Time**: modular multiplications, the same count for both kinds of program (`exec_cost.py`). For a layer: decompositions,
the rest of the rotations, products by weights, one rescale.

**Peak RAM**: that of the compiled program under the estimator (`PEAK_MEMORY_ESTIMATOR.md`). `layer_env.cpp` replays the
operations in the order of the generated code. On 600 random forms it equals the estimator applied to the
program written out operation by operation, and on two compiled LoLa plans the first layer's operations are the compiler's.

**Reward**: 100 times the change of this score at each action:

    within the budget    ln(1 + time at the start / time now)
    over the budget      - ln(peak RAM / budget)

The first is positive and the second negative, so a form within the budget always ranks above one over it (the feasibility
rules of Deb, 2000), and forms within it rank by speed. No penalty weight is needed. The logarithms keep the rewards of
layers, whose start is far from a good form, on the scale of those of the arithmetic programs.

**Training**: PPO. At each step 8 arithmetic programs and 56 layers advance by one action; one update uses both.
1,500,000 actions on programs come with 10,500,000 on layers. Discount 0.99, learning rate 1e-4, 15 passes over each rollout
of 2,048 steps, batches of 2,048, clipping 0.1, entropy 0.01.

## 6. Limits today

1. **Each layer is alone.** In training a layer has its own budget and its own keys. In a network, all the layers share one
   RAM, and a key created for one layer serves the others for free.
2. **No plan for the compiler.** The agent's result on a network cannot yet be written as the plan file that the compiler reads,
   so it cannot be run encrypted. The earlier rotation agent (`rotation_agent.py plan`) can.
3. **Activations** of a network are not given to the agent: they keep their fixed form.
4. **Bootstrapping parameters** are not in the random layers: a network that bootstraps has more special primes, so
   larger keys.
5. **One ciphertext**: layers whose input or output needs several ciphertexts are not covered.
