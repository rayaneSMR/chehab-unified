# Peak-memory estimator for CHEHAB programs

State as of 2026-12-18 (branch `unified-ram-film`). Code: `RL/fhe_rl/unified_memory.py` (the model), `RL/fhe_rl/profiles/*.yaml` (the libraries), `RL/fhe_rl/compiled_memory.py` (how training and evaluation call it). How the compiler chooses parameters and places bootstraps is in `RL/BOOTSTRAPPING.md`; how the agent uses the estimate as a budget is in `RL/MEMORY_BUDGETS.md`.

Contents: 1 what it predicts · 2 design rules · 3 input · 4 how the peak is decided · 5 profiles · 6 Lattigo · 7 HEonGPU · 8 validation · 9 backend independence · 10 known limits · 11 history of fixes · 12 open items · 13 files

## 1. What it predicts

Given a program CHEHAB compiles for an FHE library, the estimator predicts its peak memory before the program is built or run. The RL agent uses it as the memory cost of a state.

| Library | Device | Peak memory | Measured as |
|---|---|---|---|
| Lattigo v5.0.7 | CPU (Go) | peak RSS of the process | `peak_ram_memory_(MB)` printed by the program, and `/usr/bin/time` max RSS |
| HEonGPU 1.1.4 | GPU (CUDA) | peak of HEonGPU's device memory pool (RMM) | exact pool peak read in the program (`exact_peak_gpu_MB`) |

## 2. Design rules

1. **One estimator for both libraries.** A shared core does the RNS-CKKS arithmetic and the walk over the program; each library is a data file of formulas (section 5).
2. **No fitting.** Every term is a formula derived from the library's source; each cites its function. No constant is tuned to the measurements.
3. **One stated platform constant:** the Go runtime's own RSS (10.14 MB), read from the probes, not fitted to the peaks.
4. **Nothing models Go's garbage collector or memory manager.** The generated Lattigo programs force the collector (`debug.SetGCPercent(1)`), so the model counts live objects only.
5. **Where the OS or Go decide what is resident, take the upper bound** (Lattigo's work buffers count whole once written).
6. **Fast:** one pass over the program, nothing compiled.

## 3. Input: the program CHEHAB actually generates

The estimator reads the program the compiler emits after CSE, constant folding, parameter selection, rescaling, rotation-key selection and buffer reuse: a `chehab-program/1` JSON export (`--export-program`, or `veclang_runner`).

- `params`: `log_n`, `log_q`, `log_p`, `log_p_boot`, `ring_type`, `log_slots`, `bootstrap`;
- `rotation_steps`: the Galois keys generated;
- `terms`, in the order the generated code runs them: `id`, `role`, `type`, `op`, `operands`, `output`, `hoisted`, and **`object`**, the ciphertext variable the result is written into. Several terms sharing an object is the compiler's buffer reuse.

```python
from RL.fhe_rl.compiled_memory import CompiledMemoryEstimator
CompiledMemoryEstimator().estimate("(Vec (+ a b) (* c d))")                     # Lattigo, MB
CompiledMemoryEstimator(backend="heongpu").estimate("(Vec (+ a b) (* c d))")    # HEonGPU, MB
```
```bash
python3 RL/fhe_rl/unified_memory.py program.json   # components, total, and the term at the peak
```

`CompiledMemoryEstimator` runs the compiler as a server (`veclang_runner --serve`), compiles each RL state as a fresh process would, and caches the result per expression. It is the only memory estimator on this branch: the earlier calibrated model (`memory.py`, `ckks_memory_estimator.py`, log-log fits) was removed, and the GC simulation is kept on branch `GOGC-Simulator`.

## 4. How the peak is decided

**In one sentence:** a liveness analysis of the compiled program (straight-line code) gives every ciphertext buffer a live interval; one sweep in program order then adds, at each operation, the memory of everything live plus the operation's temporaries, and keeps the maximum.

```mermaid
flowchart LR
    E["RL state"] --> C["CHEHAB compiler"]
    C --> X["program export"]
    X --> L["1. levels (forward)"]
    X --> V["2. live intervals (liveness)"]
    L --> S["3. sweep in program order"]
    V --> S
    P["library profile"] --> S
    S --> R["peak + components + the operation where it happens"]
```

The three steps are the same for every library; a library enters only through its profile (sizes, temporaries, when memory counts).

### 4.1 Sizes

In 64-bit words, ring degree N, Q ciphertext primes, P key-switching primes; a ciphertext at level l has l + 1 primes.

| Object | Words |
|---|---|
| polynomial over k primes | k · N |
| ciphertext of c polynomials at level l | c · (l + 1) · N |
| plaintext at level l | (l + 1) · N |
| key-switching key with d digits | 2 · d · (Q + P) · N |

### 4.2 Step 1: at which level is each ciphertext?

**Why.** A ciphertext at level l holds l + 1 primes, so its size depends on its level. The export does not give the levels: they are computed first.

**How** (`term_levels`). Go through the operations once, in the order they run:

| Term | Its level |
|---|---|
| input | the top level, Q − 1 |
| bootstrap | back to the top level |
| any other operation | the lowest level among its ciphertext operands, minus 1 if the operation consumes a level |

**Which operations consume a level.** A product takes the scale from Δ to Δ². A rescale brings it back to Δ by dividing by one prime, and that prime is gone: it is the rescale that consumes the level, not the product. A mod_switch also drops a prime, without dividing. The scheme is the same on both libraries; what differs is where the generated code rescales, and the profile says it (`level_drop`):

| Operation of the program | Lattigo code | Levels | HEonGPU code | Levels |
|---|---|---|---|---|
| cipher × cipher | `MulRelin`, then `Rescale` | 1 | multiply only | 0 |
| relinearisation | done by `MulRelin` | 0 | relinearise, then rescale | 1 |
| square | `MulRelin`, then `Rescale` | 1 | multiply, relinearise, rescale | 1 |
| cipher × plaintext | multiply only, stays at Δ² | 0 | multiply, then rescale | 1 |
| rescale | `Rescale` | 1 | rescale, only if the operand is not rescaled yet | 1 or 0 |
| mod_switch | drops a prime | 1 | drops a prime | 1 |

The compiler puts one rescale after a sum of products. On HEonGPU each plaintext product is already rescaled, and the library refuses to rescale twice ("Ciphertexts can not be rescaled!"), so the generator skips it. For a·p + b·q, with p and q plaintexts, from level 3:

| Operation | Level on Lattigo | Level on HEonGPU |
|---|---|---|
| a·p | 3 | 2 (rescaled) |
| b·q | 3 | 2 (rescaled) |
| add | 3 | 2 |
| rescale | 2 | 2 (skipped) |

Both end at level 2, but the ciphertexts in between are larger on Lattigo: this is why the peak needs each library's rule.

**So `level_drop` describes our generator as much as the library.** For each operation, its value is the number of rescale and mod_switch calls the generator writes for it. If a generator changes where it rescales, the profile's `level_drop` must change with it, even with the same library version. For example, if the Lattigo generator rescaled after each plaintext product, `lattigo.yaml` would need `mul_cp: 1`, and `rescale: 1 if operand_unrescaled else 0` so that the skipped rescale is not counted twice. Forgetting it gives wrong levels, so wrong sizes, without any error.

**The example used in 4.2 to 4.5:** y = (x + rotate(x))², with x = a · b, on Lattigo, at N = 2¹⁴, Q = 4 primes, P = 2. The top level is 3, and a ciphertext at levels 3, 2, 1 takes 1.0, 0.75, 0.5 MB.

| # | Operation | Written into buffer | Level | Why |
|---|---|---|---|---|
| – | inputs a, b | A, B | 3 | top level |
| 1 | x = a · b | C | 2 | operands at 3, a product consumes 1 |
| 2 | r = rotate(x) | D | 2 | a rotation consumes none |
| 3 | s = x + r | C (reused) | 2 | an addition consumes none |
| 4 | y = s² (output) | C (reused) | 1 | operand at 2, a square consumes 1 |

A **buffer** is the ciphertext variable of the generated program (`object` in the export). The compiler reuses buffers: here x, s and y are three values stored one after the other in C.

**HEonGPU with bootstrapping needs two prime counts.** A bootstrap is a long computation that consumes 15 levels, so it needs 15 primes of its own above those of the circuit. Lattigo gives it separate parameters; HEonGPU puts all the primes in one context and sizes its keys and temporaries for all of them, even when the ciphertext is smaller. The code keeps both numbers (ResNet20, where one polynomial over one prime takes 0.5 MB):

| Number | ResNet20 | Gives | Example |
|---|---|---|---|
| `Ring.levels`, primes of the circuit | 11 | the top level (10), hence the ciphertext sizes | a top-level ciphertext: 11 MB |
| `Ring.q`, primes of the whole context | 11 + 15 = 26 | the keys and the temporaries | the temporaries of a rotation: 235 MB; the relinearisation key: 136 MB |

One exception: an input is encrypted over the 26 primes, then lowered without giving memory back, so its buffer stays at 26 MB (measured: 26.0). Without bootstrapping the two numbers are equal.

### 4.3 Step 2: from when to when does each buffer exist?

**Why.** Only the buffers that exist at the same moment add up. For each buffer we need the operation that creates it and the one after which it can be freed.

**How.** A buffer's **live interval** goes from its first write to its last use, read or write. In the example:

```text
operation      1: x=a·b   2: rotate   3: add   4: square
buffer A       ########## ########## ######## ##########   input: kept to the end
buffer B       ########## ########## ######## ##########   input: kept to the end
buffer C       ########## ########## ######## ##########   first write at 1, holds the output: kept
buffer D                  ########## ########              first write at 2, last read at 3: freed
```

D is freed after operation 3, because nothing uses it later.

Two rules are added to "first write to last use":

- **Inputs and outputs are never freed:** the generated `main` still holds them.
- **On HEonGPU no buffer is freed before the end:** its ciphertexts are local variables of the circuit function, which C++ destroys when the function returns. D would stay to the end.

**A buffer's size can change.** On Lattigo it holds its largest content so far: in C, y needs only 0.5 MB, but C keeps the 0.75 MB of x, because `Resize` to a lower level does not give memory back.

**In the literature** this is liveness analysis (Aho, Lam, Sethi & Ullman, *Compilers*, §9.2.5), with the live intervals of linear-scan register allocation (Poletto & Sarkar, TOPLAS 1999) and buffers in place of registers. The program has no branch or loop, so one pass is enough.

### 4.4 Step 3: add up what exists, operation by operation

**How.** Go through the operations again. At each one, add everything that exists at that moment; the peak is the largest of these sums:

> memory during operation i = what exists for the whole run (setup, plaintexts, inputs, baseline) + the buffers alive at i + what operation i needs only while it runs

The last part is the **transient**: the room for a new result, and the library's temporaries. After the operation, its result becomes the content of its buffer, and the buffers whose interval ends there are freed.

In the example, before the circuit, 32.27 MB already exist: keys 8.38, inputs A and B 2.0, baseline 21.89.

| # | Operation | Before the circuit | Lattigo work buffers | Buffers alive | Transient | **Total, MB** |
|---|---|---|---|---|---|---|
| 1 | x = a · b | 32.27 | 9.62 | none yet | 0.75 (C is created) | 42.64 |
| 2 | rotate | 32.27 | 9.62 | C 0.75 | 0.75 (D is created) | **43.39** |
| 3 | add | 32.27 | 9.62 | C 0.75 + D 0.75 | 0 (written into C) | **43.39** |
| 4 | square | 32.27 | 9.62 | C 0.75 (D is freed) | 0 (written into C) | 42.64 |

**Predicted peak: 43.39 MB**, first reached at the rotation, when x and its rotation both exist. The column "Lattigo work buffers" is explained in 4.5.

**The same thing as code** (`peak_memory`):

```python
peak = memory before the circuit
for i, op in enumerate(operations):
    size, transient = profile.operation(op, ...)   # the library's rule for this operation
    total = whole_run + sum(held.values()) + transient
    peak = max(peak, total)
    held[op.buffer] = size                         # the result is now in its buffer
    for b in dies_after[i]:                        # buffers last used by this operation
        del held[b]
```

**The peak can also be outside the circuit**, so these moments are compared too:

- just before the first operation;
- while the setup builds its objects (Lattigo's bootstrapping matrices, HEonGPU's matrix generation);
- while the last input is encrypted (HEonGPU);
- while the outputs are copied (HEonGPU).

**Cost.** One step per operation, each adding up the live buffers. In compiler terms this is the maximum register pressure (MaxLive), counted in bytes instead of registers.

### 4.5 What is counted, and from when

| What | Exists | In the example |
|---|---|---|
| keys and other setup objects | the whole run | 8.38 MB |
| baseline: the language runtime and small objects (Lattigo: Go runtime 10.14 MB, encoders, encryptors, decryptor, ring tables; HEonGPU: 0) | the whole run | 21.89 MB |
| input ciphertexts | the whole run | 2.0 MB |
| plaintexts (constants, plaintext inputs) | the whole run | none |
| the library's work buffers | from their first write to the end | 9.62 MB |
| ciphertext buffers | their live interval (4.3) | C, D |
| transient | one operation | 0.75 MB at operations 1 and 2 |

**Work buffers** are the library's scratch memory: room for intermediate results inside an operation, never one of the program's ciphertexts. A rotation, for instance, splits its ciphertext into digits, multiplies them by the key and adds the results there. Lattigo allocates them once, with the evaluator, and reuses them at every operation; HEonGPU instead allocates temporaries in each operation and frees them at its end (they are part of the transient).

**Why "from their first write"?** We measure the same thing for both libraries, the peak memory the program occupies, but a CPU process and a GPU pool do not start counting a buffer at the same moment:

- **HEonGPU** has its own GPU memory pool. A buffer counts as soon as it is **allocated**.
- **Lattigo** is measured by the memory the operating system has really given to the process (RSS). When Go allocates a buffer, the system gives its pages only when something is **written** into them. A buffer allocated and not yet written costs nothing.

So for Lattigo the model must know which operation writes into which work buffer:

| Operation | Work buffers it writes |
|---|---|
| addition, subtraction | none |
| rescale, plaintext product | one polynomial, `buffQ[0]` (0.5 MB in the example) |
| rotation, square, cipher × cipher product (key switching) | all except a part of the decomposition buffer, `BuffDecompQP[1:]` (9.62 MB) |
| bootstrap | the bootstrapper's own buffers as well |

Once written, the memory stays counted to the end. This is why the 9.62 MB appear at operation 1, the first that needs a key switch, and never go away. With only additions, they would never be counted.

### 4.6 Worked example on a measured program

Benchmark program 37 (`datasets/memory_validation/unified/lattigo/bench/37/`), Lattigo, N = 2¹⁴, Q = 4 primes, P = 2, four inputs, nine operations, one rotation key. A top-level ciphertext is 1.0 MB, one at level 2 is 0.75 MB, a switching key 3.0 MB.

| Step | Operation | Writes | Level | M(i), MB |
|---|---|---|---|---|
| before | setup (keys 8.4, inputs 4.0, baseline 21.89) | | 3 | 34.27 |
| 1 | sub(3, 4) | 3 | 3 | 34.27 |
| 2 | mul(6, 6), first key switch: the work buffers become resident, 9.625 MB (all but `BuffDecompQP[1:]`) | 3 | 2 | 43.89 |
| 3–7 | sub, mul, mul, sub, add: every result fits its buffer | 4, 2, 1, 4, 4 | 2–3 | 43.89 |
| 8 | rotate: a new buffer 13 (0.75 MB) as transient | 13 | 2 | **44.64** (peak) |
| 9 | add(12, 13), output | 4 | 2 | 44.64 |

Predicted 44.64 MB at the rotation; measured 39.25, 41.12, 43.54 MB. The prediction is above every run (+2.5 to +13.7%), as rule 5 intends. With HEonGPU's profile, every buffer is pinned, products allocate new outputs and rotations their key-switching temporaries; the algorithm is unchanged.

## 5. Profiles as data files

A library is `RL/fhe_rl/profiles/<library>.yaml`, read by `DeclarativeProfile`; the core does not change between libraries.

| Entry | States | Lattigo | HEonGPU |
|---|---|---|---|
| `residency` | when memory counts | `written` | `allocated` |
| `frees_after_last_use` | freed after last use | yes | no |
| `key_switching.digits` | digits | ⌈Q/P⌉ | Q if P = 1, else ⌈Q/P⌉ |
| `level_drop` | levels each operation consumes | 4.2 | 4.2 |
| `setup` | objects alive for the whole run | keys, automorphism tables, evaluator buffers | context tables, encoder, keys |
| `lazy`, `writes` | objects counted once written, and who writes which part | evaluator, hoisting, bootstrapper buffers | none |
| `operations` | per operation: buffer size after, words added while running | `Resize` keeps the largest | new outputs, key-switching temporaries |
| `align` | copies to bring operands to one level | none | `at_same_level` |
| `input_words`, `input_encryption`, `outputs_copied`, `baseline` | inputs, encryption, result copies, runtime | Go runtime, encoders, encryptors | none |
| `bootstrapping` | the bootstrap model, its context and objects | `lattigo_v5` | `heongpu_regular` |

Every entry is a formula in N, Q, P, the level, the key count and names the file defines, with `ceil`, `max`, `min`, `int`, `ct(l)` and `pt(l)`; formulas are parsed and checked at load, and anything else (attributes, indexing, other calls) is rejected. Bootstrapping is a routine, so the file names a model in code: `lattigo_bootstrap.py` (section 6.4) or `heongpu_bootstrap.py` (7.1).

**The conversion changed no prediction:** before the Python classes were replaced, both versions gave the same components, peak operation and per-step memory on all 609 validation programs (466 Lattigo, 143 HEonGPU) and on the 24 network exports (`scripts/compare_estimator_versions.py`).

## 6. Lattigo profile (v5.0.7)

### 6.1 Setup

| Object | Words | Source |
|---|---|---|
| secret + public key | 3 (Q + P) N | `GenSecretKeyNew`, `GenPublicKeyNew` |
| relinearisation key, each Galois key | 2 d (Q + P) N, d = ⌈Q/P⌉ | `NewGadgetCiphertext` |
| automorphism tables | N per Galois key | `rlwe.NewEvaluator` |
| ring tables | 2N per prime of Q and P (4N conjugate-invariant) | `ring.NewSubRing` |
| two encryptors | each 2Q + 3P + 2(Q+P) polynomials | `newEncryptorBuffers`, `NewBasisExtender` |
| two encoders (main's and `ckks.NewEvaluator`'s) | FFT roots 2(NthRoot + 1) + NthRoot/4 each, plus main's buffers | `ckks.NewEncoder` |
| decryptor; encryption leftovers | Q N; 3Q N | `rlwe.NewDecryptor`; generated main |
| **Go runtime** | **10.14 MB, the only measured constant** | start probe 5.62 MB + the prime search's residue 4.5 MB (median of 466 programs) |

### 6.2 Evaluator work buffers (ceiling rule)

`rlwe.NewEvaluatorBuffers` and the hefloat buffers: BuffCt 3 Q polynomials; BuffQP 6 QP; BuffInvNTT 1 Q; **BuffDecompQP: Q polynomials of QP** (Lattigo sizes it with `levelP = 0`); BuffBitDecomp N words; buffQ 3 Q; the basis extender one Q and one P. None counts until written (4.5). A key switch counts them whole as an upper bound, except `BuffDecompQP[1:]`. Hoisted rotations use a separate Q · QP decomposition buffer (`hoisting_buffer`).

### 6.3 Operations

The output buffer grows to the level written (`Resize` keeps the largest); `SumVec` and `negate` add one temporary ciphertext.

### 6.4 Bootstrapping

`benchmarks/memory_costs/btpcounts` asks Lattigo for the bootstrapping parameters without generating keys: modulus, key count, vectors and baby steps of each DFT matrix and their start levels, EvalMod's degree and level, and the memory of the matrix generation. Cached in `RL/fhe_rl/bootstrap_counts/`.

| Object | Formula |
|---|---|
| bootstrapping keys | (Galois + relin + ring-switch + 2 full-size encapsulation keys) × 2 d (Q+P) N |
| DFT matrices | one QP plaintext per vector at its matrix's level |
| bootstrapper's evaluator buffers | all (ModUp writes every BuffDecompQP polynomial) |
| bootstrapper's rings, tables, encoders | as in 6.1, on the bootstrapping parameters |
| inside one Bootstrap | the largest phase: CoeffsToSlots (ModUp output and copy, ctReal, ctImag, one QP ciphertext per baby step); EvalMod (power basis from Lattigo's `OptimalSplit`/`SplitDegree`, 14 ciphertexts at degree 30); SlotsToCoeffs |
| DFT generation values | measured by `btpcounts`; counted only at the setup peak (freed; Go reuses the pages) |

## 7. HEonGPU profile (1.1.4)

| Part | Formula | Source |
|---|---|---|
| context | NTT + INTT tables, 2N per prime of Q and P | `HEContext::generate` |
| encoder, encryptor, decryptor | FFT tables 2.25N + device copies of pk (2 QP) and sk (1 QP) | `HEEncoder`, `HEEncryptor`, `HEDecryptor` |
| keys | relin 2 d Q' N; one Galois key per step + conjugation | `evaluationkey.cu`, `keygenerator.cu` |
| key-switching digits | 1 P prime: Q digits (method I); more: ⌈Q/P⌉ (method II) | `context.cu` |
| lifetime | every ciphertext freed when the circuit function returns | generated locals |
| product of ciphertexts | new 3-polynomial output | `multiply_ckks` |
| relinearise / square | temp N Q Q' + 2N Q', then rescale 4N Q' | `relinearize`, `rescale_inplace` |
| program rescale | a level and 4N Q' only on an unrescaled product | `rescale_inplace` |
| rotation | output + 5NQ + 2N d Q' + 2N Q' | `apply_galois` method II |
| add/sub/multiply_plain | new output (add_plain/sub_plain in place, keeping the operand) + copies at the same level | `memory_set`, `at_same_level` |
| input encryption | NQ + 2 ciphertexts + 5N(Q+P) for the last input | `encrypt_ckks` |

No runtime constant: the pool counts only HEonGPU's allocations.

### 7.1 Bootstrapping

**What a bootstrap does.** A ciphertext that has used its levels gets them back. The generated code calls HEonGPU's `regular_bootstrapping`, which works in four stages:

| Stage | What it does | Primes it uses |
|---|---|---|
| 1. Raise | puts the level 0 ciphertext back on all the primes; each coefficient gains an unwanted multiple of the first prime | 0 |
| 2. CoeffsToSlots | moves the coefficients into the slots, where they can be computed on | 4 |
| 3. EvalMod | removes the unwanted multiples with a cosine polynomial (on the real and imaginary parts, so twice) | 8 |
| 4. SlotsToCoeffs | moves the values back | 3 |

Hence the 15 primes above the circuit's, all in one context (ResNet20: 11 + 15 = 26).

**Matrices.** Stages 2 and 4 multiply by a large matrix, split into smaller ones ("pieces": 4 for CoeffsToSlots, 3 for SlotsToCoeffs). Each piece is stored as its diagonals, one plaintext per diagonal. Multiplying by a matrix normally takes one rotation per diagonal; the baby-step giant-step method (BSGS) does a few small rotations (baby steps) and combines them with a few large ones (giant steps): 8 of each can cover 64 diagonals. At N = 2^16:

| | Diagonals per piece | Baby steps per piece |
|---|---|---|
| CoeffsToSlots | 31, 31, 31, 8 | 8, 8, 8, 4 |
| SlotsToCoeffs | 32, 63, 63 | 8, 8, 8 |

Each distinct rotation needs its own key: 48 rotation keys, plus 1 for conjugation.

**Why this matters for memory.** The keys (ResNet20: 49 × 136 MB = 6.7 GB) and the 259 plaintexts of the matrices stay in GPU memory for the whole run. During a bootstrap, the results of all the baby steps of a piece are held at once: this is where a bootstrap peaks.

**Where the buffers end up.** An input ciphertext is encrypted over all the primes, then dropped to its level *in place*: it keeps its large buffer (26 MB on ResNet20, for 11 MB of data). A plaintext is dropped *out of place*, into a new, smaller buffer. A bootstrap drops its operand to level 0 in place, and its output is at the circuit's top level in a buffer sized for all the primes.

The settings, all taken from Lattigo v5.0.7's defaults:

| Setting | Value | What it is |
|---|---|---|
| primes per stage | SlotsToCoeffs 3 × 39 bits, EvalMod 8 × 60, CoeffsToSlots 4 × 56; P = `log_p_boot` | the 15 primes above |
| EvalMod | K 16, cosine degree 30, 3 double angles | range of multiples removed; degree of the polynomial; times the angle is doubled after it |
| BSGS | ratio 2 | aims at about twice as many baby steps as giant steps |
| secret keys | Hamming weight 192, sparse key 32 | non-zero coefficients; the temporary sparse key keeps the unwanted multiples small |

`heongpu_bootstrap.py` computes the counts above by porting HEonGPU's own index logic (its `Vandermonde` class) to Python, and replays a bootstrap with `Simulator`. With Q' = Q + P of the context:

| Object | Formula | Source |
|---|---|---|
| encoded matrices | piece m of k from level L: one plaintext per diagonal over (L + 2 − k + m) Q primes and P | `encode_V_matrixs`, `encode_V_inv_matrixs` |
| bootstrapping Galois keys | (keys + 1) × 2 d Q' N | `bootstrapping_key_indexs` |
| switching keys | 2 × 2 d Q' N + the sparse secret key Q' N | `generate_switch_key` |
| matrix generation (setup only) | 2N per diagonal + Q' N | `generate_bootstrapping_params` |
| inside one bootstrap | `Simulator` replays `regular_bootstrapping` call by call: drop to Q0, `scale_up`, `mod_up_from_q0`, `coeff_to_slot` (4 pieces), `eval_mod` twice, `slot_to_coeff` (3 pieces), tracking scales in log2 | `regular_bootstrapping` |

ResNet20 (q_c = 11, 26 Q and 8 P primes): one bootstrap peaks in CoeffsToSlots at 868 MB; predicted peak 67.6 GB at a bootstrap (plaintexts 33,132 MB, circuit Galois keys 22,304, bootstrapping Galois keys 6,664, matrices 3,298.5, the bootstrap 868, buffers 784, switching keys 289, relin key 136).

## 8. Validation

### 8.1 Data and method

| Set | What | Lattigo | HEonGPU |
|---|---|---|---|
| bench | CHEHAB benchmarks at several rewriting states | 270 | 269 |
| train | RL training expressions | 196 | 193 |
| probes | memory before every operation | all states | 24 programs, every setup step and operation |
| networks | `dnn_tensor` benchmarks | 12 | 10 |

Each Lattigo program runs 3 times; the highest is compared (run-to-run spread: median 1.0%, max 14%). All parameters are 128-bit secure. Jobs: `scripts/measure_unified_lattigo.sbatch`, `scripts/measure_unified_heongpu.sbatch`, `scripts/measure_lattigo_memory.sbatch`; comparison: `scripts/compare_unified_memory.py <sets> --repredict`, `scripts/compare_network_memory.py`.

**Which compiler.** The bootstrap placement and the HEonGPU depth changed on 2026-12-14/15 (`RL/BOOTSTRAPPING.md`, items 33–40). The programs measured before remain valid measurements of those programs; the HEonGPU sets are remeasured on the current compiler (jobs 19899341 to 19899343), the Lattigo ones are not all yet (section 12). A program whose export is unchanged is not run again and keeps the prediction written at the time, hence `--repredict` in the comparison.

### 8.2 Programs

Error = predicted / measured − 1 (positive = over-prediction).

| Set | n | median | p5 | p95 | worst under | worst over |
|---|---|---|---|---|---|---|
| Lattigo bench | 270 | +0.8% | −2.7% | +6.5% | −9.7% | +15.9% |
| Lattigo train | 196 | +0.1% | −2.2% | +4.9% | −6.4% | +11.6% |
| HEonGPU bench | 269 | −0.0% | −1.2% | −0.0% | −2.8% | +2.7% |
| HEonGPU train | 193 | −0.0% | −0.9% | −0.0% | −1.9% | +2.1% |

Lattigo by parameter set (bench, median): N 2^14 −0.5 to +4.9%; N 2^15 +1.1 to +4.6%; N 2^16 with bootstrapping −0.4% (−61 MB on 16.7 GB). The largest Lattigo misses are small programs (30–60 MB) where a 2 MB page weighs most. HEonGPU's setup and encryption match the pool probes to the byte; its remaining misses are products of ciphertexts at different levels. At N 2^15 (135 programs of both sets, 236 to 1,617 MB) it is within 0.4% on every program.

### 8.3 Networks

| Network | Lattigo predicted / measured (MB) | error | HEonGPU predicted / measured (MB) | error |
|---|---|---|---|---|
| conv2d (N 2^13) | 23.1 / 19.2–21.5 | +7 to +20% (2–4 MB) | 8.5 / 8.6 | −1.5% |
| cryptonets (N 2^14) | 436.9 / 433.0–434.9 | +0.5 to +0.9% | 414.5 / 415.3 | −0.2% |
| full_dnn (N 2^14) | 476.0 / 469.2–472.8 | +0.7 to +1.4% | 450.5 / 450.8 | −0.1% |
| lola | 431.0 / 425.4–425.5 | +1.3% | 402.4 / 402.7 | −0.1% |
| mlp | 510.6 / 505.6–509.7 | +0.2 to +1.0% | 481.8 / 482.3 | −0.1% |
| lenet | 13,995.8 / 14,153.7–14,156.4 | −1.1% | 13,394.3 / 13,941.5 | −3.9% |
| resnet20_relu (bootstrapping) | 55,210.1 / 55,762.5–55,935.5 | −1.3 to −1.0% | 68,183.6 / 68,254.8 | −0.10% |
| resnet20_silu | 55,194.1 / 55,926.7–55,974.5 | −1.4 to −1.3% | 68,141.6 / 68,219.3 | −0.11% |
| resnet34_relu | 65,057.6 / 65,903.6–66,022.3 | −1.5 to −1.3% | 77,867.1 / 77,998.3 | −0.17% |
| resnet34_silu | 65,055.6 / 65,955.2–65,995.4 | −1.4% | 77,900.1 / 78,052.3 | −0.2% |
| resnet50_relu | 163,521.1 / 165,964.5–166,361.1 | −1.7 to −1.5% | 188,805 / above the H200's 141 GB | |
| resnet50_silu | 163,473.1 / 166,112.4–166,234.6 | −1.7 to −1.6% | 188,793 / above 141 GB | |

Lattigo: job 19898054, for ResNet34 19909696, for ResNet50 19960325 and 19960326 (260–300 GB requested: with the default `--mem=0` a smaller node killed resnet50 at 104.6 GB), 3 runs each. HEonGPU: jobs 19879179 (small networks), 19883407 (ResNet20, resnet34_relu) and 19899343 (resnet34_silu), the ResNets on the current placement (6 and 11 bootstraps), exact pool peaks, no spread. HEonGPU peaks at a rotation on the small networks and at a bootstrap on the ResNets; every setup step matches the probes within 0.1 MB, including the three bootstrapping steps (matrices 3,298.5 MB, keys 6,664.0, switching keys 289.0, measured exactly as derived from the source).

**The ResNets' −1.2% on Lattigo.** A probe run of resnet20_silu (25,653 probes) matches every object within 0.5% (Galois keys 9,143 measured / 9,128 model; bootstrapper 11,489 / 11,667; plaintexts 32,966 / 33,132 MB). The gap is the bootstrapper's freed DFT-generation values: Go keeps about 990 MB of their pages and does not reuse them for the plaintexts. That is Go's memory manager, which rule 4 does not model.

**Not testable:** HEonGPU resnet50 (188.8 GB; the cluster's largest GPU is the H200, 141 GB); alexnet (about 1.1 TB on both; on Lattigo a 2 TB node holds it, but the Go compiler cannot compile its circuit, section 11.6).

## 9. Backend independence

**Shared:** sizes (4.1), levels (4.2), liveness and sweep (4.3–4.5): valid for any RNS-CKKS library. **Per library:** a profile, because peak memory depends on implementation choices the scheme does not fix: freeing policy (Go GC vs C++ locals in a pool), key switching (Lattigo's gadget decomposition vs HEonGPU method I/II), bootstrapping algorithm. The claim is one model in which a library is described by a profile read from its source, with no fitting.

**Done:** the profiles are declarations (section 5), interpreted by one core, with every prediction unchanged. **Not done:** a held-out library (e.g. OpenFHE) profiled from its source and measured without adjustment; it needs a CHEHAB code generator for that library.

## 10. Known limits

- Lattigo ceiling on work buffers: up to +16% (+8 MB) on small programs, +2–9% at N = 2^15.
- Lattigo with bootstrapping: −0.4% on small programs, −1.2 to −1.7% on the ResNets (Go keeping freed setup pages).
- lenet: −1.1% (Lattigo), −3.9% (547 MB, HEonGPU, at a rotation), not traced yet.
- Small programs: a few MB of Go page placement cannot come from the source (worst −9.7% bench, −6.4% train).
- Version dependence: formulas cite Lattigo v5.0.7 and HEonGPU 1.1.4; a new version needs its profile checked against its source, not refitted.

## 11. History of fixes

Commits on `unified-ram-film`. Compiler items 33–40 (bootstrap placement, HEonGPU depth) are in `RL/BOOTSTRAPPING.md`.

### 11.1 HEonGPU model

Before: bench median −5.0%, worst −31.6%; train worst −44.7%. After: medians 0.0%; worst −2.8% (bench) and −1.9% (train).

| # | Problem | Found by | Fix | Commit |
|---|---|---|---|---|
| 1 | buffers freed after last use, but they are locals freed at return | reading `gen_func_heongpu` | `frees_after_last_use = False` | `3692c5ca` |
| 2 | context tables, encoder, encryptor, decryptor missing | pool probes per setup step | added from the source | `b67f3ef0`, `0ecd229f` |
| 3 | wrong operation temporaries | pool probes around each operation | `negate` new output; in-place add/sub_plain; `at_same_level`; relinearise and rescale temporaries | `b67f3ef0` |
| 4 | the peak of small programs is during input encryption | probes | `input_encryption` | `0ecd229f` |
| 4b | no HEonGPU bootstrapping | no branch generated it | derived from the source and simulated; ResNet20 setup exact, peak −0.2% | `0a648d7a` |
| 4c | in-place add/sub_plain emptied the buffer until its next write | writing the data-file profile | the buffer keeps the operand (`size: src`); worst under −8.7% → −2.8% | `2edac252` |

### 11.2 Lattigo model

Before: two fitted terms (setup overhead, written buffers), medians −3.3% / −4.2%. After: +0.8% / +0.1%.

| # | Problem | Found by | Fix | Commit |
|---|---|---|---|---|
| 5 | fitted written buffers | no-fitting rule | buffers from the source; ceiling once a key switch writes them | `a8955f93` |
| 6 | ceiling also for plaintext products and rescales (+28%) | per-term probes | only `buffQ[0]` | `a8955f93` |
| 7 | fitted setup overhead | no-fitting rule | sum of source objects + the 10.14 MB runtime | `a8955f93` |
| 8 | `BuffDecompQP` sized ⌈Q/P⌉ instead of Q | Go probe, 150.2 MB exact | Q QP polynomials | `52b8eea0` |
| 9 | encapsulation keys sized as small keys | probe of every key | full-size keys | `52b8eea0` |
| 10 | bootstrapper objects and in-bootstrap memory missing | reading `bootstrapping.NewEvaluator` | added, with the largest phase | `52b8eea0` |
| 11 | freed DFT values counted at the circuit peak | probes | only at the setup peak | `52b8eea0` |
| 12 | old counts files lacked fields | `KeyError` | regenerated | `e693db80` |

### 11.3 Tried and rejected

| Idea | Why |
|---|---|
| fitted setup and buffer constants | overfit one library version |
| a GC simulator for Lattigo | replaced by forcing the GC (GOGC=1) |
| counting only the rows a key switch writes | −5 to −6 MB on small programs |
| rounding writes to 2 MB huge pages | depends on Go's address layout |
| Go GC headroom (live × 1.01) | models Go's runtime, not the library |
| freed DFT pages at the circuit peak | ResNets +0.9 to +1.3%, small bootstrap programs +8% |
| conformal safety margin | MB-level errors are acceptable |

### 11.4 Network parameters and HEonGPU generator

| # | Issue | Fix |
|---|---|---|
| 13–15 | small networks at N = 2^9 (insecure, below HEonGPU's minimum), primes under 30 bits, P raised to 50 bits failing the security check | secure N (2^13, 2^14), primes ≥ 30 bits, the same parameters on both libraries (`6bc1d5d5`, `3ce2b591`) |
| 15b | ResNets could not run on HEonGPU: no bootstrapping, 61-bit P primes | `regular_bootstrapping` generated; P 60 bits on both (`9f0f9d23`) |
| 15c | constants encoded over 26 primes and dropped in place: 82 GB of plaintexts | dropped out of place (`d8f54d49`) |
| 15d | expressions with bootstrapping stopped on HEonGPU ("invalid modulus bit size": benchmarks_32_s40 and three training programs): 61-bit bootstrap primes | 60 bits, as for the ResNets (`582d1789`); job 19949961: all four run, +0.09 to +0.18% |
| 16 | SiLU ResNets reached the bootstrap with an invalid scale | SiLU from ciphertext operations only (`e958de94`) |
| 25 | full_dnn's outputs overflowed a 33-bit first prime | 40-bit first prime (`32a44e96`) |
| 26 | ResNet20's HEonGPU program took hours to compile | values in tables, constants in a binary file, one helper per operation kind (`5cda1701`, `dc767dd7`, `02f5241c`) |
| 27 | "Ciphertexts can not be rescaled!": rescale of a rescaled value | rescale only unrescaled values (`562bc9ff`) |
| 28 | constants rounded to integers | `float_val_` (`32a44e96`) |
| 29–31 | jobs killed for memory; RMM's pinned host pool grew to 40% of the node; V100 nodes unsupported | `--mem=128G`; `max_host_bytes` = 16 GB (`b48892b4`, `dfc30bae`); H100/H200 only |

### 11.5 Infrastructure

| # | Issue | Fix |
|---|---|---|
| 19 | concurrent builds corrupted `libfheco.a` | a `mkdir` lock across nodes (`d0ec4050`) |
| 20 | per-expression work files tracked in git | untracked (`4539a0ac`, `077d7034`); data recovered from `59d902ab` |
| 21–24 | probe tag parsing; Python 3.12 f-string; Go not on PATH; old git | fixed in the scripts |
| 32 | jobs waited days for whole nodes | `-p condo -q c2 --mem=<size>` |

### 11.6 Issues found by the previous estimator's work

| Issue | Status |
|---|---|
| the placement ignored rescales (ResNet20: 2 bootstraps instead of 5) | fixed (`015d20ae`) |
| inputs of a vectorized expression registered twice | fixed (`98339f95`) |
| a state that does not compile got the previous state's memory | fixed (`RL/MEMORY_BUDGETS.md` section 6) |
| the budgets never bound | fixed: budgets relative to each program's peak (`RL/MEMORY_BUDGETS.md`) |
| **the ResNets compute invalid values** (x² as ReLU, constant weights, no normalisation) | open: trained weights will be supplied; memory is not affected |
| AlexNet: Go compiler crash, about 1.1 TB | set aside (below) |

**Why AlexNet cannot be measured on Lattigo.** Job 19960380 ran it on cn270 (`condo`, 2 TB): the export took 11 minutes, then `go build` stopped with "internal compiler error: panic: assertion failed" (`RL/fhe_rl/datasets/memory_validation/alexnet/build.log`). Memory was not the cause (134 GB used, node of 2 TB). The generator writes the circuit as **one Go function** of several million statements, which the Go compiler cannot handle; the constants and the reference computation are already split into functions of 4,000 lines (`gen_func_lattigo.cpp`), the circuit is not. Splitting it is possible: the live ciphertexts in a structure shared by the pieces, each set to `nil` after its last use so that Go frees it as now. It was not done because it changes the code of every Lattigo program measured so far, which would then need measuring again if the moment Go frees a ciphertext moved. AlexNet keeps its prediction (1.1 TB); the four ResNets validate the estimator at large scale (55 to 166 GB, −1.3 to −1.7%).

## 12. Open items

1. **Remeasurement on the current compiler** (bench, train, networks): HEonGPU done (the four programs of fix 15d ran in job 19949961); Lattigo to finish; resnet50 measured (8.3); alexnet does not compile in Go (11.6).
2. HEonGPU lenet −3.9% at a rotation: trace with per-operation probes.
3. A held-out library (section 9).

## 13. Files

| File | Role |
|---|---|
| `RL/fhe_rl/unified_memory.py` | core, sweep, `DeclarativeProfile` |
| `RL/fhe_rl/profiles/lattigo.yaml`, `heongpu.yaml` | the libraries |
| `RL/fhe_rl/lattigo_bootstrap.py`, `heongpu_bootstrap.py` | the two bootstrap models |
| `RL/fhe_rl/compiled_memory.py` | compiles RL states and calls the model; `details`, `extra_metrics` |
| `RL/fhe_rl/bootstrap_counts/`, `benchmarks/memory_costs/btpcounts/` | Lattigo's bootstrap counts |
| `scripts/measure_unified_{lattigo,heongpu}.sbatch`, `scripts/measure_lattigo_memory.sbatch` | measurements |
| `scripts/compare_unified_memory.py`, `scripts/compare_network_memory.py` | prediction vs measurement |
| `scripts/compare_estimator_versions.py` | the estimator at a git revision vs now |
| `scripts/add_lattigo_probes.py`, `scripts/add_gpu_probes.py`, `scripts/analyze_gpu_probes.py` | per-step probes |
| `RL/fhe_rl/datasets/memory_validation/` | measurements and probes |
