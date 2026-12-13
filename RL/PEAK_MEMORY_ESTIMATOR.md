# Peak-memory estimator for CHEHAB programs

State as of 2026-12-13 (commit `4268f235`, branch `unified-ram-film`).
Code: `RL/fhe_rl/unified_memory.py` (the model) and `RL/fhe_rl/compiled_memory.py` (how training and evaluation call it).
The fixes and issues met while building it are in `RL/PEAK_MEMORY_ESTIMATOR_FIXES.md`.

## 1. What it predicts

Given a program that CHEHAB compiles for an FHE library, the estimator predicts its peak memory before the program is built or run.

| Library | Device | What "peak memory" means | How it is measured |
|---|---|---|---|
| Lattigo v5.0.7 | CPU (Go) | peak RSS of the process | `peak_ram_memory_(MB)` printed by the program, and `/usr/bin/time` max RSS |
| HEonGPU 1.1.4 | GPU (CUDA) | peak usage of HEonGPU's device memory pool (RMM) | exact pool peak read in the program (`exact_peak_gpu_MB`) |

The RL agent uses it as the memory cost of a state. A device's RAM is given in MB, and the agent must keep the program below it.

## 2. Design rules

1. **One estimator for both libraries.** A shared core does the RNS-CKKS arithmetic and the walk over the program. Each library has a small profile for what only it decides.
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

## 5. Lattigo profile (v5.0.7)

Every number below comes from the Lattigo v5.0.7 source, and the code comments name the function.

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
| rotation | output + 5NQ + 2N d Q' + 2N Q' | `apply_galois` method II |
| add/sub/multiply_plain | new output (add_plain/sub_plain in place) + operand copies at the same level | `memory_set`, `at_same_level` |
| input encryption | NQ + 2 ciphertexts + 5N(Q+P) for the last input | `encrypt_ckks` (`gpu_space`) |
| outputs | copied into the result map | generated main |

There is no runtime constant: the pool counts only HEonGPU's own allocations.

## 7. Validation

### 7.1 Data

| Set | What it is | Lattigo | HEonGPU |
|---|---|---|---|
| bench | CHEHAB benchmark programs at several RL rewriting states | 270 measured | 269 measured |
| train | expressions of the RL training set | 196 measured | 193 measured |
| probes | per-step memory inside a program | RSS before every operation, all states | GPU pool after every setup step and operation, 24 programs |
| networks | `dnn_tensor` benchmarks | see 7.3 | none ran (see 7.4) |

Each Lattigo program was run 3 times; the comparison uses the highest. Run-to-run spread: median 1.0%, maximum 14%. All parameters are 128-bit secure; ring degrees are N = 2^14 and 2^15, plus N = 2^16 with bootstrapping.

The measurement jobs are:
- `scripts/measure_unified_lattigo.sbatch`;
- `scripts/measure_unified_heongpu.sbatch`;
- for the networks, `scripts/measure_lattigo_memory.sbatch`.

The comparison is `scripts/compare_unified_memory.py <sets> --repredict`.

### 7.2 Results on the programs

Error = predicted / measured − 1. A positive error means an over-prediction.

| Set | n | median | p5 | p95 | worst under | worst over |
|---|---|---|---|---|---|---|
| Lattigo bench | 270 | +0.8% | −2.7% | +6.5% | −9.7% | +15.9% |
| Lattigo train | 196 | +0.1% | −2.2% | +4.9% | −6.4% | +11.6% |
| HEonGPU bench | 269 | −0.0% | −3.9% | — | −8.7% (3.4 MB) | +2.7% |
| HEonGPU train | 193 | −0.0% | −2.7% | — | −5.3% | +2.1% |

Lattigo by parameter set (bench), median error:

| N, Q primes | median | in MB |
|---|---|---|
| 2^14, Q = 4–8 | −0.5% to +4.9% | 0.2 to 3.4 MB |
| 2^15, Q = 9–14 | +1.1% to +4.6% | 8 to 28 MB |
| 2^16, Q = 13, bootstrapping | −0.4% | −61 MB on 16.7 GB |

The largest Lattigo misses are small programs (30–60 MB), where a 2 MB page or the setup's leftovers weigh most. HEonGPU's setup and input-encryption phases match the pool probes to the byte. Its remaining misses (2–8 MB) are products of ciphertexts at different levels. At N = 2^15 every HEonGPU program is within 1.3%.

### 7.3 Results on the networks (Lattigo)

| Network | Predicted (MB) | Measured (MB) | Error |
|---|---|---|---|
| conv2d (N 2^13) | 23.1 | 21.3–21.5 | +7.4 to +8.5% (+1.7 MB) |
| lola (N 2^13) | 222.2 | 221–224 | −0.6 to +0.4% |
| mlp (N 2^13) | 262.0 | 263–266 | −1.5 to −0.5% |
| cryptonets (N 2^14) | 436.9 | 435–439 | −0.5 to +0.4% |
| full_dnn (N 2^14) | 476.0 | 471–479 | −0.6 to +1.1% |
| lenet | 13,627 | 13,775–13,781 | −1.1% |
| resnet20_relu (N 2^16, bootstrapping) | 55,210 | 55,868–55,963 | −1.3 to −1.2% |
| resnet20_silu (N 2^16, bootstrapping) | 55,194 | 55,850–55,922 | −1.3 to −1.2% |
| resnet34_relu (N 2^16, bootstrapping) | 65,042 | 65,898–65,985 | −1.4 to −1.3% |
| resnet34_silu (N 2^16, bootstrapping) | 65,057 | 65,820–65,874 | −1.2% |

All ten measured networks are within −1.5% to +1.1%, except conv2d, which is 1.7 MB over on a 21 MB program.

**Where the ResNets' −1.2% comes from.** A probe run of resnet20_silu (25,653 per-operation probes) matches every Lattigo object within 0.5%:

| What | Measured | Model |
|---|---|---|
| Galois keys | +9,143 MB | 9,128 MB |
| bootstrapper | +11,489 MB | 11,667 MB |
| encoded plaintexts | +32,966 MB | 33,132 MB |

The gap is the bootstrapper's freed DFT-generation values (1.4 GB of small big-number objects). Go keeps about 990 MB of their pages resident and does not reuse them for the 33 GB of plaintexts. That is Go's memory manager, not Lattigo, so by rule 4 it is not modelled. The model counts those pages only at the setup peak. Counting them at the circuit peak as well was considered: it gives +0.9 to +1.3% on the ResNets but +8% on the small N = 2^16 bootstrap programs. The current choice was kept.

### 7.4 What could not be tested

- **HEonGPU networks: none ran.** All failed when the generated parameters were rejected by HEonGPU:
  - N = 2^9 is below its minimum of 2^12;
  - primes of 26 and 29 bits are below its 30-bit minimum;
  - lola and mlp exceed the 128-bit security bound once the generator raises P to 50 bits.

  The parameter fix waits on the owner of `dnn_tensor_benchmarks.cpp`. HEonGPU is therefore validated on the 462 programs and the 24 probe programs only. Its networks rely on the same core and on the profile those programs check; the bootstrap is not modelled for HEonGPU.
- **resnet50_relu / resnet50_silu (Lattigo):**
  - an earlier run was killed at 105 GB (exit 137);
  - the SiLU one failed (exit 2);
  - older runs, before GOGC=1, peaked at 230–235 GB.

  A new run (job 19867791: `SETS=nets NETWORKS=resnet50_relu`, 3 runs, 300 GB on a 1 TB node) is waiting on the group memory quota.
- **alexnet:** never run. The (older) model predicts about 1.1 TB, more than any node has.
- **Lattigo at N = 2^16 without bootstrapping, other P counts:** every program measured has P = 2 except the bootstrapping keys (P = 4).

## 8. Known limits

- **Lattigo ceiling on work buffers:** up to +16% (+8 MB) on small programs and +2–9% (up to ~40 MB) at N = 2^15.
- **Lattigo with bootstrapping at N = 2^16:** −0.4% on small programs, −1.2 to −1.4% on the ResNets (Go keeping freed setup pages, section 7.3).
- **Large Lattigo networks without bootstrapping:** lenet is −1.1% (about 150 MB); not traced further.
- **Small programs:** a few MB of Go page placement (2 MB huge pages, reuse of freed pages) cannot come from the source. Worst under-predictions: −9.7% on bench, −6.4% on train.
- **Version dependence:** the formulas cite Lattigo v5.0.7 and HEonGPU 1.1.4. A new version needs its profile checked against its source, not refitted. Bootstrap counts are read from whichever Lattigo version `btpcounts` is built with.

## 9. Files

| File | Role |
|---|---|
| `RL/fhe_rl/unified_memory.py` | the model: core, profiles, sweep |
| `RL/fhe_rl/compiled_memory.py` | compiles RL states and calls the model (used by `env_unified.py`, `run.py`, `test.py`, `unified_bisection.py`, `preoptimize_dataset.py`) |
| `RL/fhe_rl/bootstrap_counts/` | cached Lattigo bootstrap counts |
| `benchmarks/memory_costs/btpcounts/` | asks Lattigo for the bootstrap counts |
| `scripts/measure_unified_lattigo.sbatch`, `scripts/measure_unified_heongpu.sbatch` | measure the bench/train states and networks |
| `scripts/measure_lattigo_memory.sbatch` | measures one network on Lattigo |
| `scripts/compare_unified_memory.py` | prediction vs measurement, `--repredict` with the current model |
| `scripts/add_lattigo_probes.py`, `scripts/add_gpu_probes.py`, `scripts/analyze_gpu_probes.py` | per-step probes |
| `RL/fhe_rl/datasets/memory_validation/` | measurements, probes and per-network results |
