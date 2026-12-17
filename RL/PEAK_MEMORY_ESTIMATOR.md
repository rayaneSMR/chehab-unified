# Peak-memory estimator for CHEHAB programs

State as of 2026-12-15 (branch `unified-ram-film`).
Code: `RL/fhe_rl/unified_memory.py` (the model) and `RL/fhe_rl/compiled_memory.py` (how training and evaluation call it).
How the peak is decided step by step (the liveness analysis and the sweep, with a worked example) is in `RL/PEAK_MEMORY_ESTIMATOR_EXPLAINED.md`. The fixes and issues met while building it are in `RL/PEAK_MEMORY_ESTIMATOR_FIXES.md`. How the compiler chooses the parameters and places the bootstraps, and how that changed, is in `RL/COMPILER_LEVELS_AND_PARAMETERS.md`.

## 1. What it predicts

Given a program that CHEHAB compiles for an FHE library, the estimator predicts its peak memory before the program is built or run.

| Library | Device | What "peak memory" means | How it is measured |
|---|---|---|---|
| Lattigo v5.0.7 | CPU (Go) | peak RSS of the process | `peak_ram_memory_(MB)` printed by the program, and `/usr/bin/time` max RSS |
| HEonGPU 1.1.4 | GPU (CUDA) | peak usage of HEonGPU's device memory pool (RMM) | exact pool peak read in the program (`exact_peak_gpu_MB`) |

The RL agent uses it as the memory cost of a state. A device's RAM is given in MB, and the agent must keep the program below it.

## 2. Design rules

1. **One estimator for both libraries.** A shared core does the RNS-CKKS arithmetic and the walk over the program. Each library has a small profile for what only it decides, written as a data file of formulas (section 4.5).
2. **No fitting.** Every term is a formula derived from the library's source code: constructors, buffers, and the temporaries of each operation. Each formula cites the function it comes from. No constant is tuned to make the predictions match the measurements.
3. **One stated platform constant.** The Go runtime's own RSS (10.14 MB for Lattigo) is read from the probes, not fitted to the peaks.
4. **Nothing models Go's garbage collector or memory manager.** The generated Lattigo programs force the collector (`debug.SetGCPercent(1)`), so freed memory is collected promptly and the model counts live objects only.
5. **Where the OS or Go decide what is resident, take the upper bound.** One example is Lattigo's work buffers, which Go allocates but which count in RSS only once written: the model counts them whole as soon as they are written.
6. **Fast:** one pass over the program, with no compilation of Go or CUDA.

## 3. Input: the program CHEHAB actually generates

The estimator does not read the source expression. It reads the program the compiler emits after its passes: CSE, constant folding, parameter selection, rescaling, rotation-key selection and buffer reuse. That program is a `chehab-program/1` JSON export, written by `--export-program` or by `veclang_runner`.

- `params`: `log_n`, `log_q` (Q primes), `log_p` (P primes), `log_p_boot`, `ring_type`, `log_slots`, `bootstrap`.
- `rotation_steps`: the Galois keys generated.
- `terms`: every input, constant and operation, with its operands, and its `object`: the ciphertext variable it is written into. Buffer reuse shows here as several terms sharing an object. The export also records `output` and `hoisted`.

`compiled_memory.CompiledMemoryEstimator` runs the compiler as a server (`veclang_runner --serve`) and compiles each RL state as a fresh process would. It then calls `peak_memory` on the export and caches the result per expression.

```python
from RL.fhe_rl.compiled_memory import CompiledMemoryEstimator
CompiledMemoryEstimator().estimate("(Vec (+ a b) (* c d))")                     # Lattigo, MB
CompiledMemoryEstimator(backend="heongpu").estimate("(Vec (+ a b) (* c d))")    # HEonGPU, MB
```

It is the only memory estimator on this branch. The previous ones (the calibrated model `memory.py` and `pytrs/ckks_memory_estimator.py`, the GC simulation `program_memory.py` with its cost tables and profiler, and the calibration pipeline) were removed; the GC simulation is kept on branch `GOGC-Simulator`.

From the command line, on an export:

```bash
python3 RL/fhe_rl/unified_memory.py program.json   # components in MB, total, and the term at the peak
```

## 4. The shared core

### 4.1 RNS-CKKS sizes

Sizes are in 64-bit words, with ring degree N, Q ciphertext primes and P key-switching primes. A ciphertext at level l has l + 1 primes.

| Object | Words |
|---|---|
| polynomial over k primes | k · N |
| ciphertext of c polynomials at level l | c · (l + 1) · N |
| plaintext at level l | (l + 1) · N |
| key-switching key with d digits | 2 · d · (Q + P) · N |

### 4.2 Levels

`term_levels` gives each term its level. Inputs start at the top level (Q − 1). An operation takes the lowest level of its ciphertext operands, minus what the profile says it consumes (`level_drop`, for example one level for a product followed by a rescale). A bootstrap returns to the top.

The profile can build the library's context on a larger ring than the circuit uses (`Profile.ring`). `Ring.q` is then the context's Q, which sizes temporaries and new ciphertexts, and `Ring.levels` the circuit's primes, which set its top level. Only HEonGPU with bootstrapping does this (section 6.1).

### 4.3 The sweep (`peak_memory`)

The core walks the operations in program order and keeps the memory alive at each step:

- **Setup objects**, alive for the whole run: keys, evaluator buffers, context tables, the bootstrapper. They come from the profile's `setup`. Some count only once an operation writes them (see residency below).
- **Encoded plaintexts**: constants and plaintext inputs.
- **Ciphertext buffers**: one per object. A buffer is created at its first write, takes the size of what is written into it, and is freed after its last use. Inputs and outputs are kept to the end, and so is everything if the library frees only when the function returns (HEonGPU).
- **The operation's own memory** while it runs: a new output, and the library's temporaries (`operation`).
- **Baseline**: runtime and setup objects that are not keys (`baseline`).

The peak is the largest total over all steps. Two candidates outside the circuit are also checked:
- while the last input is encrypted (`input_encryption`, HEonGPU);
- while the setup builds its objects, before any input exists (`setup_transient`, Lattigo's bootstrapper).

The result is a `Peak` with its components and the term at which it happens.

### 4.4 Residency: when memory counts

- **"allocated" (HEonGPU):** the pool counts a buffer from its allocation.
- **"written" (Lattigo):** Go gets zeroed pages from the OS, so a page counts in RSS only once written. The lazy setup objects start at zero. `written_by` names the parts of them each operation writes, and each part keeps its largest size so far.

### 4.5 Profiles as data files

A library's profile is a data file, `RL/fhe_rl/profiles/<library>.yaml`, which `DeclarativeProfile` reads. The core does not change from one library to another. The file holds:

| Entry | What it states | Lattigo | HEonGPU |
|---|---|---|---|
| `residency` | when memory counts | `written` (RSS) | `allocated` (pool) |
| `frees_after_last_use` | whether a buffer is freed after its last use | yes | no (C++ locals) |
| `key_switching.digits` | key-switching digits | ⌈Q/P⌉ | Q if P = 1, else ⌈Q/P⌉ |
| `level_drop` | levels each kind of operation consumes | cipher products, squares, rescales | relinearisations, squares, plaintext products, rescales of an unrescaled operand |
| `setup` | objects alive for the whole run | keys, automorphism tables, evaluator buffers | context tables, encoder, keys |
| `lazy`, `writes` | setup objects counted once written, and which operations write which part | evaluator, hoisting and bootstrapper buffers | none |
| `operations` | per kind of operation: the buffer's size afterwards, and the words added while it runs | `Resize` keeps the largest | new outputs, key-switching temporaries |
| `align` | copies made to bring operands to the same level | none | `at_same_level` |
| `input_words`, `input_encryption`, `outputs_copied`, `baseline` | inputs, the encryption peak, the result copies, the runtime | Go runtime + encoders, encryptors | none |
| `bootstrapping` | the model replaying the library's bootstrap, the context it uses and the objects it adds | `lattigo_v5` | `heongpu_regular` |

**What a formula may contain.** Every entry is a formula: arithmetic in N, Q, P, the level, the key count and the names the file defines, with `ceil`, `max`, `min`, `int` and `ct(l)` / `pt(l)` (the words of a ciphertext or plaintext at level l). Each formula is parsed and checked when the file is loaded. Anything else is rejected: attribute access, indexing, other calls. The comments next to each entry name the library function it comes from.

**Bootstrapping stays code.** It is a routine, not a formula, so the file names a model:
- `lattigo_v5`, in `lattigo_bootstrap.py`, sizes the bootstrapper from the counts Lattigo itself reports (section 5.4);
- `heongpu_regular`, in `heongpu_bootstrap.py`, replays `regular_bootstrapping` call by call (section 6.1).

The model gives the formulas their counts and the bootstrap's output and work.

**The conversion changed no prediction.** Before replacing the Python classes, both versions ran on the 609 programs of `datasets/memory_validation`: 466 Lattigo and 143 HEonGPU, 9 of them with bootstrapping. They gave the same components, the same peak operation and the same memory at every step, for every program. `scripts/compare_estimator_versions.py` repeated the test on the 24 network exports of both libraries, ResNet50 included: identical too.

**Supporting another RNS-CKKS library** means writing its file from the library's source, and a bootstrapping model if it bootstraps, without changing the estimator.

## 5. Lattigo profile (v5.0.7)

Every number below comes from the Lattigo v5.0.7 source, and the comments of `profiles/lattigo.yaml` name the function.

### 5.1 Setup

| Object | Words | Source |
|---|---|---|
| secret + public key | 3 (Q + P) N | `GenSecretKeyNew`, `GenPublicKeyNew` |
| relinearisation key, each Galois key | 2 d (Q + P) N, d = ⌈Q/P⌉ | `NewGadgetCiphertext` |
| automorphism tables | N per Galois key | `rlwe.NewEvaluator` |
| ring tables | 2N per prime of Q and P (4N for the conjugate-invariant ring) | `ring.NewSubRing` (`RootsForward`, `RootsBackward`) |
| two encryptors (key generator's and main's) | each 2Q + 3P + (Q+P) + (Q+P) polynomials of N | `newEncryptorBuffers`, `NewBasisExtender` |
| two encoders (main's and the one inside `ckks.NewEvaluator`) | FFT roots 2(NthRoot + 1) + rotGroup NthRoot/4 each, plus main's buffCmplx and buff | `ckks.NewEncoder` |
| decryptor | Q N | `rlwe.NewDecryptor` |
| encryption leftovers | a plaintext + a ciphertext, 3Q N | the generated main's encryption blocks |
| **Go runtime** | **10.14 MB, the only measured constant** | start probe 5.62 MB + what the parameter step's prime search leaves resident, 4.5 MB (median of 466 programs) |

### 5.2 Evaluator work buffers (ceiling rule)

`rlwe.NewEvaluatorBuffers` and the hefloat buffers allocate:
- BuffCt: 3 Q polynomials;
- BuffQP: 6 QP polynomials;
- BuffInvNTT: 1 Q polynomial;
- **BuffDecompQP: Q polynomials of QP**, one per Q prime, because Lattigo sizes it with `levelP = 0`;
- BuffBitDecomp: N words;
- buffQ: 3 Q polynomials;
- the basis extender: one Q and one P polynomial.

None of it counts until written:

- **A rescale or a product by a plaintext** writes only `buffQ[0]`: one Q polynomial.
- **A key switch** (product, square, rotation, SumVec) writes into most buffers. The model counts them whole, as an upper bound, except `BuffDecompQP[1:]`, which only a full decomposition writes. How much RSS the writes really bring in depends on Linux transparent huge pages and on Go's page reuse.
- **Hoisted rotations** use a separate decomposition buffer of Q QP polynomials (`hoisting_buffer`), written whole by `DecomposeNTT`.

### 5.3 Operations

- The output buffer grows to the level written (`ring.Poly.Resize` keeps the largest).
- `SumVec` and `negate` add one temporary ciphertext (`RotateNew` / `MulNew`).

### 5.4 Bootstrapping

The counts come from Lattigo itself: `benchmarks/memory_costs/btpcounts` builds the bootstrapping parameters without generating keys and reports:
- the bootstrapping modulus;
- the number of keys;
- the vectors and baby steps of each DFT matrix, and the start levels of CoeffsToSlots and SlotsToCoeffs;
- EvalMod's degree and start level;
- the memory of the matrix generation.

They are cached in `RL/fhe_rl/bootstrap_counts/` and regenerated if a file lacks a field. The sizes are the RNS-CKKS formulas:

| Object | Formula |
|---|---|
| bootstrapping keys | (Galois + relin + ring-switch + **2 encapsulation keys, full size**) × 2 d (Q+P) N |
| DFT matrices | one QP plaintext per vector at its matrix's level |
| bootstrapper's evaluator buffers | all of them (ModUp's sparse-to-dense key switch writes every BuffDecompQP polynomial) |
| bootstrapper's rings, automorphism tables, encoders | as in 5.1, on the bootstrapping parameters |
| inside one Bootstrap | the largest of three phases (below) |
| DFT generation values | measured by `btpcounts`; counted **only at the setup peak** (freed afterwards; Go reuses the pages) |

The three phases inside one `Bootstrap`:
- **CoeffsToSlots:** ModUp's output and its copy, ctReal and ctImag, and one QP ciphertext per baby step of a matrix.
- **EvalMod:** the two parts plus the power basis of the polynomial. Its size comes from Lattigo's own `OptimalSplit` and `SplitDegree` rules: 14 ciphertexts for degree 30.
- **SlotsToCoeffs:** EvalMod's results plus a matrix's baby steps.

## 6. HEonGPU profile (1.1.4)

| Part | Formula | Source |
|---|---|---|
| context | NTT + INTT tables, 2N per prime of Q and P | `HEContext::generate` |
| encoder, encryptor, decryptor | FFT tables 2.25N + device copies of pk (2 QP) and sk (1 QP) | `HEEncoder`, `HEEncryptor`, `HEDecryptor` |
| keys | relin 2 d Q' N; Galois keys one per step + conjugation | `evaluationkey.cu`, `keygenerator.cu` |
| key-switching digits | 1 P prime: Q digits (method I); more: ⌈Q/P⌉ (method II) | `context.cu` |
| lifetime | every ciphertext freed only when the circuit function returns | generated code declares them as locals |
| product of ciphertexts | new 3-polynomial output | `multiply_ckks` |
| relinearise / square | temp N Q Q' + 2N Q', then rescale 4N Q' (the larger) | `relinearize`, `rescale_inplace` |
| program rescale | a level and 4N Q' only on a product not rescaled yet (a cipher × cipher product, or a sum of one); otherwise skipped, as in the generated code | `rescale_inplace` throws on a rescaled ciphertext; `level_drop`, `term_levels` |
| rotation | output + 5NQ + 2N d Q' + 2N Q' | `apply_galois` method II |
| add/sub/multiply_plain | new output (add_plain/sub_plain in place) + operand copies at the same level | `memory_set`, `at_same_level` |
| input encryption | NQ + 2 ciphertexts + 5N(Q+P) for the last input | `encrypt_ckks` (`gpu_space`) |
| outputs | copied into the result map | generated main |

There is no runtime constant: the pool counts only HEonGPU's own allocations.

### 6.1 Bootstrapping

`gen_func_heongpu` generates bootstrapping with `regular_bootstrapping` and Lattigo v5.0.7's default layout, so both libraries run the same scheme:
- one context: the circuit's Q primes, then SlotsToCoeffs (3 × 39 bits), EvalMod (8 × 60) and CoeffsToSlots (4 × 56), and P = `log_p_boot`;
- `EvalModConfig`'s defaults (K 16, cosine of degree 30, 3 double angles) and `EncodingMatrixConfig`'s (BSGS ratio 2; 4 pieces for CoeffsToSlots, 3 for SlotsToCoeffs);
- a secret key of Hamming weight 192 and an ephemeral sparse key of weight 32;
- inputs, plaintext inputs and constants are encrypted or encoded over all of Q, then dropped to the circuit's top level. Ciphertexts are dropped in place and keep their full buffer. Plaintexts are dropped out of place into a new plaintext, so the full one is freed;
- a bootstrap drops its operand to level 0 in place and calls `regular_bootstrapping`. Its output is at the circuit's top level, in a buffer of the full context.

Nothing is measured or fitted. `RL/fhe_rl/heongpu_bootstrap.py` ports the index logic of HEonGPU's `Vandermonde` class (`generate_E_diagonals_index`, `split_E`, `split_E_inv`, `bsgs_index`, `find_best_bsgs_split`, `generate_key_indexs`). At N = 2^16 it gives:
- SlotsToCoeffs: 32, 63, 63 diagonals, 8 baby steps each;
- CoeffsToSlots: 31, 31, 31, 8 diagonals, with 8, 8, 8, 4 baby steps;
- 48 rotation keys, plus the conjugation key.

With Q' = Q + P of the context, d the key-switching digits and q_c the circuit's primes:

| Object | Formula | Source |
|---|---|---|
| encoded matrices | piece m of a matrix starting at level L, out of k pieces: one plaintext per diagonal over (L + 2 − k + m) Q primes and P. L = q_c + 2 for SlotsToCoeffs, q_c + 14 for CoeffsToSlots | `encode_V_matrixs`, `encode_V_inv_matrixs` |
| bootstrapping Galois keys | (keys + 1) × 2 d Q' N | `bootstrapping_key_indexs`, `Galoiskey` |
| switching keys | dense-to-sparse and sparse-to-dense, 2 × 2 d Q' N, plus the sparse secret key Q' N | `generate_switch_key`, `Secretkey` |
| matrix generation (setup only) | 2 N per diagonal (the V matrices and their rotated copies) + Q' N (`temp_full`), while the bootstrapping keys do not exist yet | `generate_bootstrapping_params` |
| inside one bootstrap | simulated call by call (below) | `regular_bootstrapping` |

The `Simulator` replays `regular_bootstrapping` and allocates and frees what each HEonGPU function does on the pool:
- the in-place drop to level 0 (temporary NQ);
- `scale_up`, then `mod_up_from_q0`: dense-to-sparse key switch, INTT, raise, sparse-to-dense key switch;
- `coeff_to_slot`: `multiply_matrix` over the 4 pieces, then conjugate, add and sub. Each piece holds its hoisted decomposition, baby-step results and giant-step buffers until its ModDown and rescale;
- `eval_mod` twice: `gen_power`, `evaluate_poly_recurse` on the split degrees, then the double angles;
- `slot_to_coeff`: add, then `multiply_matrix` over the 3 pieces.

It uses the operation formulas of the table above. Scales are tracked in log2, because `evaluate_poly_recurse` chooses its splits from them. The model adds the bootstrap's peak on top of the memory alive before it, plus the copy of the operand when the generated code makes one (`cX = cY`).

ResNet20 (N = 2^16, q_c = 11, 26 Q primes and 8 P primes), peak of one bootstrap in N words: CoeffsToSlots 1,736 (868 MB, the largest), EvalMod 1,642, SlotsToCoeffs 1,230, ModRaise 580. Predicted peak: 67.6 GB, at a bootstrap:

| Component | MB |
|---|---|
| plaintexts | 33,132 |
| circuit Galois keys | 22,304 |
| bootstrapping Galois keys | 6,664 |
| bootstrapping matrices | 3,298.5 |
| inside the bootstrap | 868 |
| ciphertext buffers | 784 |
| switching keys | 289 |
| relinearisation key | 136 |

## 7. Validation

### 7.1 Data

| Set | What it is | Lattigo | HEonGPU |
|---|---|---|---|
| bench | CHEHAB benchmark programs at several RL rewriting states | 270 measured | 269 measured |
| train | expressions of the RL training set | 196 measured | 193 measured |
| probes | per-step memory inside a program | RSS before every operation, all states | GPU pool after every setup step and operation, 24 programs |
| networks | `dnn_tensor` benchmarks | 12 networks (7.3) | 9 networks (7.3); resnet50 does not fit the GPU (7.4) |

**Which compiler these were measured on.** The bootstrap placement and the HEonGPU depth changed on 2026-12-14/15 (`RL/COMPILER_LEVELS_AND_PARAMETERS.md`, items 33–39). Every measurement of this section was taken before, except the HEonGPU ResNets marked "new placement" in 7.3. The older measurements remain valid for the programs they measured (the model is the same; only the generated programs changed), but for one consistent set every program is being remeasured on the current compiler: bench, train (both with their rewrites) and the networks, on both libraries (submitted 2026-12-15). The tables below will be replaced by those results.

Each Lattigo program was run 3 times; the comparison uses the highest. Run-to-run spread: median 1.0%, maximum 14%. All parameters are 128-bit secure; ring degrees are N = 2^14 and 2^15, plus N = 2^16 with bootstrapping.

The measurement jobs are:
- `scripts/measure_unified_lattigo.sbatch`;
- `scripts/measure_unified_heongpu.sbatch`;
- for the networks, `scripts/measure_lattigo_memory.sbatch`.

The comparison is `scripts/compare_unified_memory.py <sets> --repredict` for the programs and `scripts/compare_network_memory.py` for the networks (both libraries, latest job per network, setup steps of the HEonGPU probes).

### 7.2 Results on the programs

Error = predicted / measured − 1. A positive error means an over-prediction.

| Set | n | median | p5 | p95 | worst under | worst over |
|---|---|---|---|---|---|---|
| Lattigo bench | 270 | +0.8% | −2.7% | +6.5% | −9.7% | +15.9% |
| Lattigo train | 196 | +0.1% | −2.2% | +4.9% | −6.4% | +11.6% |
| HEonGPU bench (current compiler, 102 of 276 measured so far) | 102 | −0.0% | −1.3% | −0.0% | −2.8% | +2.7% |
| HEonGPU train | 193 | −0.0% | −0.9% | −0.0% | −1.9% | +2.1% |

The HEonGPU rows are the current model's predictions (after fix 4c of `RL/PEAK_MEMORY_ESTIMATOR_FIXES.md`, `2edac252`) for the programs kept by the measurement jobs (`compare_unified_memory.py --repredict`). Before fix 4c, the worst under-predictions were −8.7% (bench) and −5.3% (train).

Lattigo by parameter set (bench), median error:

| N, Q primes | median | in MB |
|---|---|---|
| 2^14, Q = 4–8 | −0.5% to +4.9% | 0.2 to 3.4 MB |
| 2^15, Q = 9–14 | +1.1% to +4.6% | 8 to 28 MB |
| 2^16, Q = 13, bootstrapping | −0.4% | −61 MB on 16.7 GB |

The largest Lattigo misses are small programs (30–60 MB), where a 2 MB page or the setup's leftovers weigh most. HEonGPU's setup and input-encryption phases match the pool probes to the byte. Its remaining misses, all within −2.8% to +2.7%, are products of ciphertexts at different levels. At N = 2^15 every HEonGPU program is within 1.3%.

### 7.3 Results on the networks

**Lattigo** (peak RSS):

| Network | Predicted (MB) | Measured (MB) | Error |
|---|---|---|---|
| conv2d (N 2^13) | 23.1 | 19.2–21.5 | +7.4 to +20.1% (+1.6 to +3.9 MB) |
| lola | 431.0 | 425.4–425.5 | +1.3% |
| mlp | 510.6 | 505.6–509.7 | +0.2 to +1.0% |
| cryptonets (N 2^14) | 436.9 | 433.0–434.9 | +0.5 to +0.9% |
| full_dnn (N 2^14) | 476.0 | 469.2–472.8 | +0.7 to +1.4% |
| lenet | 13,995.8 | 14,153.7–14,156.4 | −1.1% |
| resnet20_relu (N 2^16, bootstrapping) | 55,210.1 | 55,762.5–55,935.5 | −1.3 to −1.0% |
| resnet20_silu (N 2^16, bootstrapping) | 55,194.1 | 55,926.7–55,974.5 | −1.4 to −1.3% |
| resnet34_relu (N 2^16, bootstrapping) | 65,057.6 | 65,903.6–66,022.3 | −1.5 to −1.3% |
| resnet34_silu (N 2^16, bootstrapping) | 65,055.6 | 65,955.2–65,995.4 | −1.4% |
| resnet50_relu (earlier compiler, larger node) | 163,521 | 166,368 | −1.7% |
| resnet50_silu (earlier compiler, larger node) | 163,473 | 166,209 | −1.6% |

Measured on the current compiler (`1b8cb465`, job 19898054, 3 runs each) down to resnet20, and ResNet34 after item 40 of `RL/COMPILER_LEVELS_AND_PARAMETERS.md` (job 19909696); the ResNet50 rows are from the earlier compiler (above the current node, 7.4). lola, mlp and lenet changed with the compiler fixes (their earlier predictions were 222.2, 262.0 and 13,627 MB). conv2d's second run reported 19.2 MB, below its other two (21.1, 21.5) and its own maximum RSS (22 MB).

All measured networks are within −1.7% to +1.4%, except conv2d, a few MB over on a 21 MB program. cryptonets and full_dnn were remeasured with a 40-bit first prime (fixes, item 25); memory depends on the number of primes, not their size, and did not change beyond the run-to-run spread.

**HEonGPU** (exact peak of the GPU memory pool, job 19879179, 3 runs each, no spread):

| Network | Predicted (MB) | Measured (MB) | Error | Peak at |
|---|---|---|---|---|
| conv2d (N 2^13) | 8.5 | 8.6 | −1.5% | a rotation |
| cryptonets (N 2^14) | 414.5 | 415.3 | −0.2% | a rotation |
| full_dnn (N 2^14) | 450.5 | 450.8 | −0.1% | a rotation |
| lola (N 2^14) | 402.4 | 402.7 | −0.1% | a rotation |
| mlp (N 2^14) | 481.8 | 482.3 | −0.1% | a rotation |
| lenet | 13,394.3 | 13,941.5 | −3.9% (547 MB) | a rotation |
| resnet20_relu (N 2^16, bootstrapping, old placement: 19 bootstraps) | 67,981.6 | 68,113.8 | −0.2% | a bootstrap |
| resnet20_silu (N 2^16, bootstrapping, old placement) | 67,982.6 | 68,127.8 | −0.2% | a bootstrap |
| resnet20_relu (new placement: 6 bootstraps) | 68,183.6 | 68,254.8 | −0.10% | a bootstrap |
| resnet20_silu (new placement) | 68,141.6 | 68,219.3 | −0.11% | a bootstrap |
| resnet34_relu (new placement: 11 bootstraps) | 77,867.1 | 77,998.3 | −0.17% | a bootstrap |
| resnet34_silu (new placement) | 77,900.1 | — | not measured yet | |

Every setup step (context, keys, Galois keys, encoder/encryptor/operator, inputs) matches the probes within 0.1 MB on all six. lenet's gap is in the circuit, at a rotation; it has not been traced with per-operation probes yet. Output errors are 5e-5 to 3e-3, as on Lattigo.

**HEonGPU bootstrapping, measured** (job 19880003, H200). The ResNet20 probes match every setup step of the model, the three bootstrapping steps of section 6.1 included, which were derived from HEonGPU's source alone and never measured before:

| Step | Measured (MB) | Model (MB) |
|---|---|---|
| context, keys, relin key | 34.2, 17.0, 34.0, 136.0 | 34.0, 17.0, 34.0, 136.0 |
| Galois keys | 22,304.0 | 22,304.0 |
| encoder, encryptor, operator | 52.1 | 52.1 |
| bootstrapping matrices | 3,298.5 | 3,298.5 |
| bootstrapping Galois keys | 6,664.0 | 6,664.0 |
| bootstrapping switching keys | 289.0 | 289.0 |
| inputs | 26.0 | 26.0 |

The peak (−0.2%, 132 MB) is at a bootstrap, inside the circuit. The two runs before this one were killed by the host right after the Galois keys, by HEonGPU's pinned host memory pool (fixes, item 30).

**Where the ResNets' −1.2% comes from.** A probe run of resnet20_silu (25,653 per-operation probes) matches every Lattigo object within 0.5%:

| What | Measured | Model |
|---|---|---|
| Galois keys | +9,143 MB | 9,128 MB |
| bootstrapper | +11,489 MB | 11,667 MB |
| encoded plaintexts | +32,966 MB | 33,132 MB |

The gap is the bootstrapper's freed DFT-generation values (1.4 GB of small big-number objects). Go keeps about 990 MB of their pages resident and does not reuse them for the 33 GB of plaintexts. That is Go's memory manager, not Lattigo, so by rule 4 it is not modelled. The model counts those pages only at the setup peak. Counting them at the circuit peak as well was considered: it gives +0.9 to +1.3% on the ResNets but +8% on the small N = 2^16 bootstrap programs. The current choice was kept.

### 7.4 What could not be tested

- **HEonGPU resnet50:** the model predicts 188.8 GB on the current placement (relu 188,805.1 MB, silu 188,793.1 MB), above the 141 GB of an H200, the largest GPU available. Job 19883408 was cancelled during its build, not by memory. A run would only confirm the out-of-memory error; the prediction is the result.
- **HEonGPU resnet34:** the first run aborted on a level error, which led to the placement fixes (`RL/COMPILER_LEVELS_AND_PARAMETERS.md`, items 33–39). It now has 11 bootstraps and is within −0.17% (7.3).
- **Lattigo resnet50:** predicted 163,521.1 MB (relu) and 163,473.1 MB (silu), measured earlier on a larger node (7.3). The rerun on the current compiler (job 19898054, node dn024) was killed at 104.6 GB, the node's limit, as the prediction implies.
- **Lattigo resnet34:** the first rerun on the current compiler stopped on a bootstrap Lattigo refused (`RL/COMPILER_LEVELS_AND_PARAMETERS.md`, item 40); after the fix it runs, within −1.5% to −1.3% (7.3).
- **alexnet:** never run. The current model predicts 1,100,025 MB on Lattigo and 1,099,097 MB on HEonGPU (about 1.1 TB), more than any node or GPU has.
- **Lattigo at N = 2^16 without bootstrapping, other P counts:** every program measured has P = 2 except the bootstrapping keys (P = 4).

## 8. Backend independence

**The question.** The estimator has a profile for Lattigo and one for HEonGPU. Is it one estimator, or two?

**What is shared** (`unified_memory.py`), valid for any RNS-CKKS library:
- the sizes of ciphertexts, plaintexts and keys in words of N (4.1);
- the level replay over the generated program (4.2);
- the sweep that tracks what is live at each operation and takes the maximum (4.3, 4.4).

**What a backend supplies:** a `Profile` with about twelve methods: setup objects, what each operation allocates, when memory is freed, key-switching digits, bootstrapping.

**Why a profile is needed at all.** Peak memory depends on the library's implementation choices, not only on the scheme:
- Lattigo reuses evaluator buffers and relies on Go's garbage collector; HEonGPU keeps every ciphertext until the function returns, inside a memory pool;
- key switching differs (HEonGPU method I or II, Lattigo's gadget decomposition);
- the bootstrapping algorithms differ.

No estimator can predict a library's memory without these facts. The claim is therefore not one formula for every library, but **one model in which a library is described by a profile read from its source, with no fitting.**

**What is not yet backend-independent.** Each profile is code (Lattigo about 225 lines; HEonGPU about 165, plus a 495-line simulation of its bootstrap). A new backend means writing code, not filling in a description.

**Planned (not started; after the remeasurement of section 7):**
1. **The profile as a declaration.** A fixed schema, filled in from the library's source:
   - each operation's outputs and temporaries, as formulas in (level, digits, Q, P, N);
   - the freeing policy: at last use, at end of scope, or pooled;
   - the key-switching method;
   - the setup objects;
   - the bootstrapping recipe: phases, their levels and rotation counts.

   The core interprets the schema; Lattigo and HEonGPU become two instances of it. Accepted only if every current prediction is unchanged.
2. **A held-out library** (for example OpenFHE): its profile written from its source only, then measured without adjustment. Not planned for now: it needs a CHEHAB code generator for that library.

## 9. Known limits

- **Lattigo ceiling on work buffers:** up to +16% (+8 MB) on small programs and +2–9% (up to ~40 MB) at N = 2^15.
- **Lattigo with bootstrapping at N = 2^16:** −0.4% on small programs, −1.2 to −1.4% on the ResNets (Go keeping freed setup pages, section 7.3).
- **Large networks without bootstrapping:** lenet is −1.1% (about 150 MB) on Lattigo and −3.9% (547 MB) on HEonGPU; not traced further.
- **Small programs:** a few MB of Go page placement (2 MB huge pages, reuse of freed pages) cannot come from the source. Worst under-predictions: −9.7% on bench, −6.4% on train.
- **Version dependence:** the formulas cite Lattigo v5.0.7 and HEonGPU 1.1.4. A new version needs its profile checked against its source, not refitted. Bootstrap counts are read from whichever Lattigo version `btpcounts` is built with.

## 10. Files

| File | Role |
|---|---|
| `RL/fhe_rl/unified_memory.py` | the model: core, sweep, `DeclarativeProfile` (reads a profile file, checks its formulas) |
| `RL/fhe_rl/profiles/lattigo.yaml`, `RL/fhe_rl/profiles/heongpu.yaml` | the two libraries' profiles |
| `RL/fhe_rl/lattigo_bootstrap.py` | Lattigo's bootstrapping: counts from Lattigo (`btpcounts`), bootstrapper objects, work of one bootstrap |
| `RL/fhe_rl/compiled_memory.py` | compiles RL states and calls the model; `details` (parameters, rotation keys, peak by component), `rotation_steps` and `extra_metrics` for the evaluation columns. Used by `env_unified.py`, `env.py`, `env_mo.py`, `run.py`, `test.py`, `unified_bisection.py`, `preoptimize_dataset.py` |
| `RL/fhe_rl/heongpu_bootstrap.py` | HEonGPU's bootstrapping: matrix and key counts, setup objects, simulation of one bootstrap |
| `src/fheco/code_gen/gen_func_heongpu.cpp` | generates HEonGPU code, bootstrapping included |
| `RL/fhe_rl/bootstrap_counts/` | cached Lattigo bootstrap counts |
| `benchmarks/memory_costs/btpcounts/` | asks Lattigo for the bootstrap counts |
| `scripts/measure_unified_lattigo.sbatch`, `scripts/measure_unified_heongpu.sbatch` | measure the bench/train states and networks |
| `scripts/measure_lattigo_memory.sbatch` | measures one network on Lattigo |
| `scripts/compare_unified_memory.py` | prediction vs measurement, `--repredict` with the current model |
| `scripts/compare_network_memory.py` | the same for the networks, both libraries, with the HEonGPU setup steps |
| `scripts/add_lattigo_probes.py`, `scripts/add_gpu_probes.py`, `scripts/analyze_gpu_probes.py` | per-step probes |
| `RL/fhe_rl/datasets/memory_validation/` | measurements, probes and per-network results |
