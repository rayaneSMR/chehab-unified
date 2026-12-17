# How the peak-memory estimator decides the peak, step by step

This document explains, operation by operation, how `RL/fhe_rl/unified_memory.py` computes the peak memory of a compiled CHEHAB program. The reference for every formula and its library source is `RL/PEAK_MEMORY_ESTIMATOR.md`; this document is about the algorithm.

**In one sentence:** the estimator runs a liveness analysis on the compiled program, which is straight-line code, to get the live interval of every ciphertext buffer. It then sweeps the program once in execution order, adding at each operation the memory of everything live (keys, plaintexts, live buffers, the library's work buffers written so far, and the operation's own temporaries). The peak is the maximum of that sum over all operations, plus three moments outside the circuit.

Contents:
1. [The pipeline](#1-the-pipeline)
2. [What the estimator reads](#2-what-the-estimator-reads)
3. [Step 1: levels (forward analysis)](#3-step-1-levels-forward-analysis)
4. [Step 2: live intervals (liveness analysis)](#4-step-2-live-intervals-liveness-analysis)
5. [Step 3: the sweep (peak of the live sizes)](#5-step-3-the-sweep-peak-of-the-live-sizes)
6. [What is alive at a step](#6-what-is-alive-at-a-step)
7. [Moments outside the circuit](#7-moments-outside-the-circuit)
8. [Worked example](#8-worked-example)
9. [Answers to the usual questions](#9-answers-to-the-usual-questions)

---

## 1. The pipeline

```mermaid
flowchart LR
    E["RL state<br/>(expression)"] --> C["CHEHAB compiler<br/>CSE, folding, parameters,<br/>rescaling, rotation keys,<br/>buffer reuse"]
    C --> X["program export<br/>chehab-program/1"]
    X --> L["Step 1<br/>levels<br/>(forward)"]
    X --> V["Step 2<br/>live intervals<br/>(liveness)"]
    L --> S["Step 3<br/>sweep in<br/>program order"]
    V --> S
    P["library profile<br/>Lattigo | HEonGPU<br/>sizes, temporaries,<br/>setup objects"] --> S
    S --> R["peak (bytes)<br/>+ components<br/>+ the operation<br/>where it happens"]
```

- **What is analysed:** the estimator analyses the program the compiler emits, never the source expression. CSE, constant folding, parameter selection, rescale placement and buffer reuse change memory, so the analysis must see their result.
- **Shared and library parts:** the three steps are the same for every library. A library enters only through its *profile*: how big each object is, what each operation allocates while it runs, and when memory starts to count.
- **No execution:** no Go or CUDA code is built or run, and the analysis is one pass over the program.

---

## 2. What the estimator reads

The export (`compiled_memory.CompiledMemoryEstimator` gets it from `veclang_runner --serve`) holds:

| Field | Meaning |
|---|---|
| `params` | ring degree N = 2^`log_n`, the Q primes (`log_q`), the P primes (`log_p`), `bootstrap`, `ring_type` |
| `rotation_steps` | the rotation (Galois) keys the program generates |
| `terms` | every input, constant and operation, **in the order the generated code runs them** |

Each term has:
- `id`, `role` (input, const, op) and `type` (cipher, plain);
- `op` and `operands` (ids of earlier terms);
- **`object`**: the ciphertext variable (the buffer) the generated code writes the result into;
- `output`, and `hoisted` for rotations that share one decomposition.

**`object` is what makes the analysis possible.** The compiler has already assigned values to buffers, and several terms written into the same variable share one buffer. The estimator does not choose this assignment. It measures the memory of the one the compiler made, like a register-pressure analysis run after register allocation.

---

## 3. Step 1: levels (forward analysis)

The size of a ciphertext depends on its level l: it holds l + 1 primes, so a 2-polynomial ciphertext is 2 · (l + 1) · N words. `term_levels` assigns each term its level in one forward pass over the terms in order:

```
level(input)     = top level (Q − 1)
level(bootstrap) = top level
level(op)        = min(level of its cipher operands) − drop(op)
```

`drop(op)` is the profile's `level_drop`, which encodes where the generated code rescales:

| Library | Operations that consume a level |
|---|---|
| Lattigo | cipher × cipher product and square (MulRelin + Rescale), explicit `rescale` and `mod_switch` |
| HEonGPU | relinearisation, square, cipher × plain product, `mod_switch`, and an explicit `rescale` only on an operand holding a product not yet rescaled |

The program is a DAG in topological order, so one pass suffices: each operand's level is known before it is used.

---

## 4. Step 2: live intervals (liveness analysis)

**Yes, this is a liveness analysis.** Specifically, it is live-variable analysis (Aho, Lam, Sethi & Ullman, *Compilers*, §9.2.5) on one basic block, which is what the compiled program is: straight-line code, no branches or loops.

**What reduces to what.** On a single basic block, the backward dataflow equations

```
LIVE_in(i) = USE(i) ∪ (LIVE_out(i) − DEF(i)),     LIVE_out(i) = LIVE_in(i + 1)
```

reduce to one question per buffer: when is it last accessed? So the analysis computes, for every buffer b, its **live interval**

```
[ first write of b ,  last access of b ]
```

This is the live-interval construction of linear-scan register allocation (Poletto & Sarkar, *Linear Scan Register Allocation*, TOPLAS 1999), with buffers in place of registers.

**How the code builds the intervals** (`peak_memory`, lines 683–698), in one pass over the operations:

```python
last_use = {}
for i, op in enumerate(ops):
    last_use[op.object] = i                   # a write is an access
    for operand in op.operands:               # so is every read
        if operand is a ciphertext:
            last_use[operand.object] = i
dies_after = {i: [buffers whose last access is operation i]}   # pinned buffers excluded
```

The interval starts when the sweep (step 3) first writes the buffer, and it ends **after** the operation of its last access. During that operation, the operand being read and the result being written are both alive.

**How it differs from textbook liveness**, each difference coming from the libraries:

| Difference | Why |
|---|---|
| The unit is a buffer (`object`), not a value | several values share one buffer (the compiler's reuse); memory is held by the buffer |
| A write extends the interval like a read does | the buffer must exist to be written into |
| **Pinned buffers** never die: inputs (owned by the caller) and outputs (returned) | the generated `main` keeps them |
| **HEonGPU pins every buffer**: no buffer dies before the circuit returns | the generated code declares each ciphertext as a C++ local of the circuit function, and C++ frees locals only when the function returns (`frees_after_last_use = False`) |
| A buffer's size changes over its interval | Lattigo's `Resize` keeps the rows of the highest level ever written: the size is the high-water mark of the writes (section 5) |

---

## 5. Step 3: the sweep (peak of the live sizes)

With the levels and the intervals known, the estimator walks the operations once, in the order the generated code runs them. For each operation i, it computes the memory alive **while the operation runs**, M(i), and keeps the largest.

```python
best = memory before the circuit                      # section 7
for i, op in enumerate(ops):
    # (a) residency: library work buffers this operation writes start to count (section 6)
    for each setup object the operation writes: count it (largest write per region so far)
    # (b) the operation itself, from the profile
    size, transient = profile.operation(op, level, held[op.object], ...)
    # (c) memory while it runs: the result's buffer still holds its old content
    M(i) = fixed + inputs + Σ held[b] for live b + transient + baseline
    best = max(best, M(i))                            # also remembers op.id
    # (d) after it runs
    held[op.object] = size                           # the buffer now holds the result
    for b in dies_after[i]: del held[b]              # end of b's live interval
```

`profile.operation` returns two numbers:
- **`size`:** the words the result's buffer holds after the operation. In Lattigo this is `max(ciphertext(level), old size)`, because `Resize` never shrinks. It becomes the buffer's new size in `held`.
- **`transient`:** everything the operation adds on top while it runs: the growth of its buffer (or the whole buffer, at its first write), a new output the library allocates, and the library's temporaries. Examples: a temporary ciphertext for `negate` and `SumVec` in Lattigo; HEonGPU's key-switching temporaries during a rotation; the whole bootstrapping pipeline during a bootstrap.

**This is a sweep-line maximum.** The memory at each step is a sum over the intervals that contain that step, weighted by their sizes. The peak is the maximum over all steps of that weighted overlap: the memory analogue of MaxLive, the maximum register pressure. The weights depend on time, because buffers grow and setup objects become resident, so the sweep evaluates them in program order rather than sorting interval endpoints.

**Cost:** one pass to build the intervals, plus one sweep that sums the live buffers at each step. That is O(T · B) for T operations and B live buffers.

---

## 6. What is alive at a step

At operation i the total is a sum of six components. These are the names `Peak.components` reports:

| Component | Lives | Size |
|---|---|---|
| **setup objects:** secret/public key, relinearisation key, Galois keys, automorphism tables, bootstrapping keys and matrices | the whole run | the profile's `setup`, formulas in N, Q, P and the key count |
| **library work buffers** (Lattigo's evaluator buffers, hoisting buffer, bootstrapper buffers) | from the first operation that writes them to the end | the parts written so far, each at its largest write |
| **plaintexts:** constants and plaintext inputs | the whole run | one plaintext at the top level each |
| **input ciphertexts** | the whole run (pinned) | the input's buffer |
| **ciphertext buffers** | their live interval (step 2) | their current size (high-water of the writes) |
| **operation transient** | operation i only | `transient` from step 3 |
| **baseline** | the whole run | Lattigo: the Go runtime (10.14 MB, the one measured constant) + the encoders, encryptors, decryptor and ring tables; HEonGPU: 0 (its pool counts only its own allocations) |

**Residency: when allocated memory counts.** This is the one place where the two libraries' measured peaks differ in kind.
- **HEonGPU** reports the peak of its device memory pool, which counts a buffer as soon as it is allocated. Every object counts from its creation.
- **Lattigo** is measured as the process's RSS. Go takes zeroed pages from the OS, and a page enters RSS only when it is first written, so a buffer allocated but never written costs nothing. The evaluator's work buffers are allocated at setup but written only by certain operations:
  - a rescale, or a product by a plaintext, writes only `buffQ[0]` (one Q polynomial);
  - the first key switch (cipher product, square, rotation, SumVec) writes most of the rest;
  - only a full decomposition writes `BuffDecompQP[1:]`, and the circuits run one only inside a bootstrap.

  The estimator therefore keeps, for each such object, the largest write per region so far (`written_by`, `regions`). That is a monotone forward analysis: memory, once resident, stays resident.

---

## 7. Moments outside the circuit

The peak can also happen before the first operation or after the last. The sweep starts from, and compares against, these candidates:

| Candidate | When | Profile |
|---|---|---|
| before the circuit | setup objects, plaintexts and inputs exist; no operation yet | both |
| `setup_transient` | while the setup builds its objects, before any input exists. Lattigo's bootstrapper generates the DFT matrices' values in big-number form, then frees them. HEonGPU's bootstrapping generates the Vandermonde matrices before its keys | both, with bootstrapping |
| `input_encryption` | while the last input is encrypted: the encryption's temporaries on top of the setup and the other inputs | HEonGPU |
| `outputs_copied` | after the circuit: the outputs are copied into the result map | HEonGPU |

---

## 8. Worked example

**Program:** benchmark program 37 of the validation set (`RL/fhe_rl/datasets/memory_validation/unified/lattigo/bench/37/`), compiled for Lattigo. It has four input ciphertexts, nine operations, one rotation key, and no bootstrapping.

**Parameters:** N = 2¹⁴, Q = 4 primes (55, 40, 40, 40 bits), P = 2 primes. Sizes, at 8 bytes per word:

| Object | Words | MB |
|---|---|---|
| one polynomial over 1 prime | N | 0.125 |
| ciphertext at the top level, level 3 (4 primes) | 2 · 4 · N | 1.0 |
| ciphertext at level 2 | 2 · 3 · N | 0.75 |
| switching key, d = ⌈Q/P⌉ = 2 digits | 2 · 2 · 6 · N | 3.0 |

### 8.1 The program, its levels and its buffers

| Step | Term | Operation | Writes buffer | Level |
|---|---|---|---|---|
| – | 3, 4, 2, 1 | inputs c1, c0, c3, c4 | 3, 4, 2, 1 | 3 |
| 1 | 6 | sub(3, 4) | 3 | 3 |
| 2 | 7 | mul(6, 6), cipher × cipher: MulRelin + Rescale | 3 | **2** (drop 1) |
| 3 | 8 | sub(2, 1) | 4 | 3 |
| 4 | 9 | mul(2, 8) | 2 | 2 |
| 5 | 10 | mul(1, 8) | 1 | 2 |
| 6 | 11 | sub(9, 10) | 4 | 2 |
| 7 | 12 | add(7, 11) | 4 | 2 |
| 8 | 13 | rotate(12) by 1 | **13** (a new buffer) | 2 |
| 9 | 14 | add(12, 13), output | 4 | 2 |

The compiler reuses the four input buffers for every intermediate value, except the rotation's result, which gets buffer 13.

### 8.2 Live intervals

```
step:          0   1   2   3   4   5   6   7   8   9
buffer 1  (in) ████████████████████████████████████████   pinned: input
buffer 2  (in) ████████████████████████████████████████   pinned: input
buffer 3  (in) ████████████████████████████████████████   pinned: input
buffer 4  (in) ████████████████████████████████████████   pinned: input and output
buffer 13                                      ████████   first write step 8, last use step 9
```

Here liveness frees nothing before the end: four of the five buffers are pinned, and buffer 13 dies at the last step. In larger programs, intermediate buffers die in the middle, and the sum the sweep takes over the live buffers is what keeps the prediction from counting every buffer ever written.

### 8.3 The sweep

Constant through the run (MB):

| Component | MB | Formula |
|---|---|---|
| secret + public key | 2.25 | 3 · (Q + P) · N |
| relinearisation key | 3.0 | 2 · d · (Q + P) · N |
| Galois key (1 step) | 3.0 | same |
| automorphism table | 0.125 | N per Galois key |
| input ciphertexts | 4.0 | 4 × 1.0 |
| baseline | 21.89 | Go runtime 10.14 + encoders, encryptors, decryptor, ring tables 11.75 |
| **subtotal** | **34.27** | |

Step by step (the curve `peak_memory(..., curve=[])` returns):

| Step | Operation | What changes | M(i), MB |
|---|---|---|---|
| before | | setup and inputs | 34.27 |
| 1 | sub → buffer 3 | buffer 3 already holds 1.0 MB (the input); the result fits | 34.27 |
| 2 | mul (key switch) | **first key switch: the evaluator's work buffers become resident**, 9.625 MB: all of them (11.875) minus `BuffDecompQP[1:]` (2.25), which only a full decomposition writes. Buffer 3 now holds a level-2 result, but `Resize` keeps its 1.0 MB | **43.89** |
| 3–7 | sub, mul, mul, sub, add | the work buffers are already resident at their largest; every result fits its buffer | 43.89 |
| 8 | rotate → buffer 13 | **a new buffer:** a level-2 ciphertext, 0.75 MB, counted as the operation's transient while the rotation runs | **44.64** ← peak |
| 9 | add(12, 13) | buffer 13 is still alive (last use), now counted as a ciphertext buffer | 44.64 |
| after | | buffer 13 dies | |

**Result:** 44.64 MB at term 13, the rotation.

| | MB |
|---|---|
| predicted | **44.64** |
| measured (3 runs, peak RSS printed by the program) | 39.25, 41.12, 43.54 |

The prediction is above every run, by 2.5% to 13.7%, as the design intends. The work buffers are counted whole from the first key switch, an upper bound on what the writes bring into RSS (`PEAK_MEMORY_ESTIMATOR.md`, rule 5).

### 8.4 The same program on a GPU

With HEonGPU's profile, three things differ:
- every buffer is pinned (no frees until the circuit returns);
- a product allocates a new 3-polynomial output, and a rotation allocates the key-switching temporaries;
- memory counts from allocation, so there are no lazy work buffers.

The algorithm is unchanged; only the profile's answers are.

---

## 9. Answers to the usual questions

**Is it a liveness analysis?**
Yes: live-variable analysis, on the single basic block the compiled program is. On straight-line code it reduces to last-access analysis, which gives each buffer one live interval (section 4).

**Which algorithm decides the peak?**
A sweep in program order over the live intervals. At each operation it sums the sizes of everything live plus the operation's temporaries, and it keeps the maximum: the memory analogue of maximum register pressure (MaxLive), with sizes as weights (section 5).

**How is "the peak at each step" defined?**
As the memory alive while operation i runs: everything live before it, including the old content of the buffer it writes, plus what it allocates for itself. The result replaces the buffer's content only after the operation (section 5, steps c and d).

**Why buffers and not values?**
Memory is held by the variables of the generated code, and the compiler maps several values to one variable. The export records that map (`object`), so the analysis counts what the generated program actually allocates.

**Why not simulate the allocator or the garbage collector?**
- **Lattigo:** the generated programs force Go's collector (`debug.SetGCPercent(1)`), so freed memory is returned promptly, and counting live objects is enough.
- **HEonGPU:** the pool's peak is exactly the sum of what is allocated.

No allocator behaviour is modelled or fitted (`PEAK_MEMORY_ESTIMATOR.md`, rules 2 and 4).

**Where does the peak usually happen?**
- In small programs, at the first key switch or at a new buffer, as in the example.
- In programs with bootstrapping, inside a bootstrap: the bootstrapping keys, the DFT matrices and the pipeline's ciphertexts are all alive there. ResNet20 on HEonGPU peaks at a bootstrap (`PEAK_MEMORY_ESTIMATOR.md`, section 6.1).

**What does the profile decide, and what does the shared core decide?**
- **Shared core:** the levels, the live intervals, the sweep, the candidates outside the circuit, and the RNS-CKKS sizes.
- **Profile:**
  - the key-switching digits;
  - where levels drop;
  - each operation's buffer size and temporaries;
  - the setup objects;
  - when memory counts (allocated or written);
  - whether buffers are freed after their last use;
  - the baseline.

The profile is a data file of formulas (`RL/fhe_rl/profiles/<library>.yaml`, `PEAK_MEMORY_ESTIMATOR.md` section 4.5).

**Where in the code:**

| Step | Function |
|---|---|
| sizes | `Ring` |
| levels | `term_levels` |
| live intervals | `peak_memory`, `last_use` / `dies_after` |
| sweep and candidates | `peak_memory` |
| the profile interpreter | `DeclarativeProfile` |
| Lattigo | `profiles/lattigo.yaml`; its bootstrap in `lattigo_bootstrap.py` |
| HEonGPU | `profiles/heongpu.yaml`; its bootstrap in `heongpu_bootstrap.Simulator` |
