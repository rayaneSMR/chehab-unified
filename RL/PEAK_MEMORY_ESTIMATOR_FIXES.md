# Peak-memory estimator: fixes and issues

This is the record of what was wrong, how it was found, and what changed. The estimator itself is described in `RL/PEAK_MEMORY_ESTIMATOR.md`. Commits are on branch `unified-ram-film`.

## 1. HEonGPU model

Before these fixes, the model under-predicted: bench median −5.0%, worst −31.6%; train worst −44.7%. After them, the medians are 0.0% on both sets. With fix 4c, the worst under-predictions are −2.8% (bench, 102 programs on the current compiler) and −1.9% (train); they were −8.7% and −5.3% before it.

| # | Problem | How it was found | Fix | Commit |
|---|---|---|---|---|
| 1 | Ciphertexts were freed after their last use, but the generated code declares them as locals of the circuit function, freed only when it returns | reading `gen_func_heongpu`; the largest misses were long programs | `frees_after_last_use = False`: all buffers live to the end | `3692c5ca` |
| 2 | The context's NTT/INTT tables and the encoder, encryptor and decryptor objects were missing | GPU pool probes after each setup step | context 2N per prime of Q and P; encoder FFT tables 2.25N; device copies of pk and sk | `b67f3ef0`, `0ecd229f` |
| 3 | Several operation temporaries were wrong | pool probes around each operation (24 probe programs) | `negate` allocates a new output; `add_plain`/`sub_plain` work in place; `at_same_level` copies the operand that is above; relinearise and rescale temporaries from `relinearize`/`rescale_inplace` | `b67f3ef0` |
| 4 | The peak of small programs is during input encryption, which the model did not consider | probes: setup + inputs matched to the byte except during encryption | `input_encryption`: NQ + 2 ciphertexts + 5N(Q+P) (`encrypt_ckks`'s `gpu_space`) | `0ecd229f` |
| 4b | Bootstrapping was modelled for Lattigo only (counts from `btpcounts`); HEonGPU had none, since its generated code could not bootstrap | checking every branch: none generated HEonGPU bootstrapping | derived from HEonGPU's source (`heongpu_bootstrap.py`): matrix and key counts, setup objects, call-by-call simulation of `regular_bootstrapping`; the context's ring is separate from the circuit's levels, and inputs keep their full-Q buffer. Measured on ResNet20: every bootstrapping setup step exact, peak −0.2% | `0a648d7a` |
| 4c | Fix 3's in-place `add_plain`/`sub_plain` set the result's buffer to 0 words, as if freed, until its next write; the other in-place operations (relinearise, rescale, negate) keep the operand's ciphertext | writing the profile as a data file (`profiles/heongpu.yaml`), where the entry stood out next to the others | the buffer keeps the operand's ciphertext (`size: src`). It changes the peak of 33 of the 138 measured programs (bench, train, probes, GPU walk): their median error goes from −1.98% to −0.01%, the worst under from −7.70% to −6.73%, and 24 of the 33 come closer to the measurement | the commit after `844768bf` |

## 2. Lattigo model

Before these fixes, Lattigo had two fitted terms: a setup overhead and the written part of the evaluator buffers. With them, the medians were −3.3% (bench) and −4.2% (train), with worst cases near −12%. The user's rule was formulas only, no fitting.

| # | Problem | How it was found | Fix | Commit |
|---|---|---|---|---|
| 5 | Fitted `WRITTEN_BUFFERS` (evaluator buffers) | rule: no fitting | buffers derived from `rlwe.NewEvaluatorBuffers` and the hefloat buffers. Written rows alone gave −6%/−10%; RSS falls between "written" and "allocated" (2 MB huge pages, Go page reuse); **ceiling chosen**: counted whole once a key switch writes them | `a8955f93` |
| 6 | The ceiling also counted all buffers for a plaintext product or a rescale (+28% outliers) | per-term probes: a plaintext product adds no RSS | a rescale or plaintext product counts only `buffQ[0]` | `a8955f93` |
| 7 | Fitted `SETUP_OVERHEAD` | rule: no fitting | sum of the source objects: ring tables, two encryptors, **two encoders** (`ckks.NewEvaluator` builds its own), decryptor, encryption leftovers, plus the Go runtime constant 10.14 MB from the start/params probes | `a8955f93` |
| 8 | `BuffDecompQP` sized ⌈Q/P⌉ QP polynomials; Lattigo allocates **Q** of them (`BaseRNSDecompositionVectorSize(MaxLevelQ, 0)`) | a Go probe at N = 2^14 measured the buffers at 150.2 MB, exactly the Q-sized formula | Q QP polynomials; the circuit's key switches write only `BuffDecompQP[0]`, so the rest counts only for the bootstrapper (whose ModUp writes all of it) | `52b8eea0` |
| 9 | The two encapsulation keys (dense-to-sparse, sparse-to-dense) were sized on one Q and one P prime; they are **full-size keys** (56 MB each at N = 2^14) | a Go probe printing every bootstrapping key's size | counted like the other bootstrapping keys; `btpcounts` comment corrected | `52b8eea0` |
| 10 | The bootstrapper's own setup objects and the memory inside a bootstrap were missing | reading `bootstrapping.NewEvaluator` and `bootstrap()` | rings, automorphism tables, encoders of the bootstrapping parameters; the largest phase of CoeffsToSlots / EvalMod / SlotsToCoeffs (baby-step ciphertexts, power basis from `OptimalSplit`/`SplitDegree`); `btpcounts` now reports baby steps, DFT start levels, imaginary part and EvalMod degree | `52b8eea0` |
| 11 | The freed DFT generation values were added to the circuit peak, counting pages twice | probes: a bootstrap's temporaries and the inputs land on those freed pages | counted only at the setup peak (`setup_transient`) | `52b8eea0` |
| 12 | Counts files written by the old `btpcounts` lacked the new fields (crash on the ResNets) | `KeyError: 'imag_part'` on the cluster | a counts file missing a field is regenerated | `e693db80` |

Effect on Lattigo:

| | Old fitted model | Now |
|---|---|---|
| bench median | −3.3% | +0.8% |
| train median | −4.2% | +0.1% |
| N = 2^16 bootstrap programs | | −0.4% |
| cryptonets / full_dnn | −2.2% | inside the measured ranges |
| ResNets (ReLU and SiLU) | | −1.4 to −1.2% |
| lenet, mlp, lola | | −1.5 to +0.4% |

## 3. What was tried and rejected

| Idea | Why it was rejected |
|---|---|
| Fitted setup and buffer constants (previous Lattigo model) | overfits one library version; replaced by source formulas |
| A GC simulator for Lattigo | replaced by forcing the GC (GOGC=1) in the generated programs (2026-12-08) |
| Counting only the rows a key switch writes (floor) | under-predicts small programs by 5–6 MB |
| Rounding written regions up to 2 MB huge pages | depends on Go's address layout, which can change between Go versions |
| Go GC headroom (heap goal = live × 1.01 at GOGC=1) | rejected by the user: models Go's runtime, not the library |
| Counting the freed DFT generation pages at the circuit peak | +0.9 to +1.3% on the ResNets but +8% on the small N = 2^16 bootstrap programs; the current choice (−1.2% on the ResNets) was kept |
| Conformal safety margin | not wanted: MB-level errors are acceptable |

## 4. Network parameter issues

| # | Issue | Status |
|---|---|---|
| 13 | conv2d, cryptonets and full_dnn used N = 2^9: HEonGPU's minimum is 2^12 ("Poly modulus degree is not supported"), and it is not 128-bit secure | N raised to the smallest secure one: conv2d 2^13, cryptonets and full_dnn 2^14 (`6bc1d5d5`) |
| 14 | HEonGPU rejects primes below 30 bits; the networks use 26 and 29-bit primes ("invalid modulus bit size") | all primes 30 bits or more, the same parameters for both libraries (`3ce2b591`) |
| 15 | lola and mlp fail HEonGPU's security check: the generator raises P primes to 50 bits (`std::max(50, log_p)`), giving 259 bits > 218 at N = 2^13 | lola and mlp at N = 2^14 on the standard ring, P {50, 50} (`3ce2b591`) |
| 15b | The ResNets never ran on HEonGPU: the generator had no bootstrapping, and their 61-bit P primes exceed HEonGPU's 60-bit limit | `regular_bootstrapping` generated with Lattigo's default layout; P lowered to 60 bits for both libraries (1,756 ≤ 1,761 bits at N = 2^16) (`9f0f9d23`) |
| 15c | With bootstrapping, constants were encoded over all 26 primes and dropped in place, keeping the full buffer: about 82 GB of plaintexts for ResNet20 | plaintexts dropped out of place into a new plaintext, freeing the full one (`d8f54d49`) |
| 16 | SiLU ResNets reached the bootstrap with an invalid scale | SiLU approximation built from ciphertext operations only (`e958de94`) |
| 17 | resnet50_relu was killed at 105 GB (exit 137); resnet50_silu failed (exit 2) | resnet50_relu measured on a 1 TB node: 166,368 MB, model −1.7%. resnet50_silu rerun after the SiLU fix (job 19879316) |
| 18 | alexnet: the model predicts about 1.1 TB | never run |
| 25 | full_dnn's outputs (about 48) overflowed its 33-bit first prime on both libraries: the last level holds values only up to about 2^(bits(Q0) − scale − 1) | first prime 40 bits for full_dnn and cryptonets, 320 bits in all; output error 1e-3 to 4e-3 on outputs of about 48 (`32a44e96`). Memory unchanged: it depends on the number of primes |

## 4b. HEonGPU generator issues found by the networks

Before these networks, the HEonGPU generator had only produced the bench and train programs (a few hundred operations). The networks were the first large programs it produced. None of these issues affects the model; they blocked or falsified the measurements.

| # | Issue | How it was found | Fix | Commit |
|---|---|---|---|---|
| 26 | Compiling ResNet20 took hours: one local variable per value (31,678 reference vectors, 6,032 constants) makes gcc's time grow with the square of their number; 480,000 lines of constant values; one generic lambda per operation (24,714) in nvcc's `cicc` front end | build timings: 2,000 locals 14 s, 4,000 locals 57 s; `ps` showed `cicc` running for 30+ minutes | reference values in one table, freed after their last use; constants in a `std::deque`; constant values in a binary file read at run time; one helper per operation kind (`add_inplace_aligned`, ...). ResNet20 now builds in about 26 minutes | `5cda1701`, `dc767dd7`, `02f5241c` |
| 27 | "Ciphertexts can not be rescaled!": the generator rescaled every product eagerly and then emitted the program's own rescale on an already rescaled value | conv2d and lola runs | the program's rescale is emitted only on a value not rescaled yet (a cipher × cipher product or a sum of one); the model counts levels the same way | `562bc9ff` |
| 28 | Constants were rounded to integers: the generator read `ConstInfo::val_` instead of `float_val_` | output errors of 10 to 5,000 against about 1e-5 on Lattigo; an emulation of the generated circuit with HEonGPU's primes | `float_val_` for CKKS constants and reference values | `32a44e96` |
| 29 | Jobs killed by the host (exit 137, OUT_OF_MEMORY): the HEonGPU job asked for no memory, so it got 8 × 3,750 MB | `sacct` | `--mem=128G` | `562bc9ff` |
| 30 | ResNet20 killed by the host right after the Galois keys, even with 128 GB. HEonGPU's host buffers come from an RMM pool of pinned memory: it starts at 100 MB, and its maximum is 40% of the node's free RAM (`sysinfo`, blind to the job's limit). The first host buffer above 100 MB, the host copy of one ResNet20 Galois key (a few hundred MB) when the program measures the keys' size, makes RMM grow the pool to that maximum at once: hundreds of GB of pinned memory on an H200 node. The small networks never needed a host buffer above 100 MB | the kill came right after the `galois_keys` probe, also once the serialization was fixed; `HostVector` uses `rmm_pinned_allocator`; `max_host_memorypool_size = 0.4` in `defines.h` | the generated program builds its context with `MemoryPoolConfig::Defaults()` and `max_host_bytes` = 16 GB; the device pool, which is measured, keeps its defaults. ResNet20 then peaked at 5.6 GB of host memory. An earlier guess, the serialization of the 22 GB of keys into an `ostringstream`, was also fixed (a stream that only counts the bytes) but was not the cause | `b48892b4`, `dfc30bae` |
| 31 | "named symbol not found" on V100 nodes: HEonGPU is built for sm_90 only | job logs on dn* nodes | `--gres=gpu:h100:1` or `gpu:h200:1` | — |
| 33 | ResNet34 aborted with "Ciphertext modulus can not be rescaled!" (a rescale of a ciphertext holding only Q0). The bootstrap placement (`level_dag.cpp`, `estimate_term_depth`) charged a level for cipher × cipher products only, as Lattigo spends them: Lattigo leaves a cipher × plain product's scale to grow and its bootstrapper scales the input down. The HEonGPU generator rescales every `multiply_plain` (item 27), so each one costs a level there. On a ResNet34 path, a square and then two plaintext products in a row cost 3 levels where the plan had counted 1; ResNet20 fit by chance | `scripts/check_heongpu_levels.py`, which replays the generated program's levels by HEonGPU's rules without a GPU and prints the history of the first rescale HEonGPU would refuse | a flag `CKKSParams::plain_mul_consumes_level`, set on the HEonGPU path only: there each cipher × plain product costs a level. Lattigo's placement is unchanged | `9e90af6c` |
| 34 | With item 33 alone, no bootstrap input went deeper than depth 22 of 25: three of every ten levels unused. `matmul` (`dsl/matmul.cpp`) ends with a rescale of its sum of plaintext products, which the plan charged a level on top of the products; the HEonGPU generator emits no rescale there (the products are already rescaled). Products were also kept from reaching level 0, which a rescale may | the checker's depth of each bootstrap's input | with the flag, a rescale term costs no level (every product is charged where it is computed) and a product may reach level 0 (HEonGPU's `bootstrap()` drops to Q0 first anyway) | `cadba67c` |
| 35 | Then 27 of ResNet20's 33 bootstraps (28 of ResNet34's 39) took a ciphertext with every level left. When a product needed a bootstrap, the plan bootstrapped its operand, a rotation of a matmul's input `c` (a baby step). The IR then replaces every use of the bootstrapped term, including the input's other rotations already placed, but the plan kept their old level 0 and bootstrapped each of them again, at the top level | the checker's history of the first bootstraps of a ciphertext still at the top | with the flag, the levels of the terms already placed are recomputed after each bootstrap, and a rotation's or negation's source at the same level is bootstrapped instead of it, so one bootstrap serves every baby step. ResNet20: 19 bootstraps (first version) → **6**; ResNet34: level error → **11**; every bootstrap input at depth 25, levels consistent. At first on HEonGPU only; since `7f419c21` on both backends (item 39) | `acad95fc` |
| 36–39 | Found by the audit of about 11,500 programs and a review of items 33–35: only one low operand bootstrapped; the last product could go below 0; the HEonGPU depth ignored plaintext products; Lattigo kept the stale levels | `scripts/audit_programs.py` | see `RL/COMPILER_LEVELS_AND_PARAMETERS.md` section 4, which also records the parameter changes since the first version and the bootstrap placement (lazy, not Orion's) | `7f419c21`, `fad1e581` |
| 40 | The placement bootstrapped a Lattigo plaintext product before its rescale (scale Δ²), which Lattigo's bootstrapping refuses: ResNet34 stopped after 16 min | the Lattigo remeasurement | a ciphertext above scale Δ is never bootstrapped; see `RL/COMPILER_LEVELS_AND_PARAMETERS.md` section 4 | `02a7379d` |

## 5. Infrastructure issues

| # | Issue | Fix |
|---|---|---|
| 19 | Measurement jobs starting together on several nodes built the compiler at the same time and corrupted `libfheco.a`; `flock` does not lock across nodes on /scratch | a lock built on `mkdir` (atomic across nodes; a lock older than 2 h is taken over), in `scripts/memory_states.sh` (`d0ec4050`) |
| 20 | Thousands of per-expression work files were tracked in git | untracked and ignored (`4539a0ac`, `077d7034`). Side effect: the pull deleted the cluster's Lattigo per-expression folders, so `rss_probes.csv` was pushed empty. The data was recovered from git history (commit `59d902ab`) for the analysis |
| 21 | Probe tags like `term 123` contain a space; the parser read `term` only | regex `^PROBE (.+) (\d+)$` |
| 22 | `add_lattigo_probes.py` used a Python 3.12 f-string; batch jobs run an older Python | rewritten for older versions (`4268f235`) |
| 23 | Go is not on the login node's PATH; `btpcounts` runs out of memory on a login node | add `/share/apps/NYUAD5/go/1.25.4/bin` to PATH; run on a compute node (`srun --mem=16G`) |
| 24 | The cluster's old git: `pull --autostash` needs `--rebase`; the Windows mount loses the exec bit | `git pull --rebase --autostash`; `git -c core.fileMode=false` locally |
| 32 | Lattigo network jobs waited days for a whole `compute` node (`--mem=0`) | `-p condo -q c2 --mem=<size>` with a size above the measured peak |

## 6. Issues carried over from the previous estimator's report

The previous estimator's report (`RL/PEAK_RAM_ESTIMATOR_REDESIGN.md`, now on branch `GOGC-Simulator`) also recorded problems outside memory. Their status:

| Issue | Status |
|---|---|
| The level DAG ignored the scale manager's rescales: ResNet-20 got 2 bootstraps instead of 5 | fixed (`015d20ae`) |
| Each input of a vectorized expression was registered twice, so two variables shared one input ciphertext and later operations overwrote it | fixed (`98339f95`) |
| The environment's matcher looked inside the step of a rotation | fixed |
| The small networks used N = 2^9 (insecure) | fixed (item 13) |
| **The ResNets compute invalid values:** the "relu" is x², every convolution weight is 0.05 and nothing normalizes, so values grow to about 10^30 and the reference reaches NaN; bootstrapping is only valid on [−1, 1]. Orion's ResNets use trained weights with BatchNorm, composite-polynomial ReLU and per-layer range scaling | open: the benchmark needs trained weights and range scaling. Memory is not affected (same operations), but `max_abs_error` of the ResNets is meaningless until then |
| **AlexNet:** the Go compiler crashes on its generated program ("internal compiler error: assertion failed"), and it would need about 1.1 TB | set aside |
| **A state that does not compile gets the previous state's memory:** `_estimate` in `env.py` and `env_unified.py` returns the last value when the estimator raises | fixed in `env_unified.py`: skipped in training, rewrite undone, error in evaluation (`RL/MEMORY_BUDGETS.md` section 7); `env.py` (demos only) unchanged |
| **The budgets did not bind:** under the previous estimator, no training expression exceeded them | fixed by design: budgets are r × the program's starting peak, so every r < 1 binds (`RL/MEMORY_BUDGETS.md`) |

## 7. Open items

1. HEonGPU ResNets on the corrected placement: done. resnet20_relu −0.10%, resnet20_silu −0.11%, resnet34_relu −0.17%; resnet50 predicted at 188.8 GB, above the H200's 141 GB, so it cannot run.
5. The HEonGPU depth now counts plaintext products (item 38).
6. Lattigo's placement now has the fixes of items 35–37 (item 39). Its 28 unused levels on the networks remain (`RL/COMPILER_LEVELS_AND_PARAMETERS.md` section 6).
7. Every set (bench, train, their rewrites, the networks) is being remeasured on both libraries on the current compiler, since items 36–39 changed the programs.
8. Backend independence: see `RL/PEAK_MEMORY_ESTIMATOR.md` section 8.
2. resnet50_silu on Lattigo: done, −1.6%.
3. HEonGPU lenet: −3.9% at a rotation, to trace with per-operation probes (`--ops`).
4. The memory budgets: now relative to each program's starting peak (`RL/MEMORY_BUDGETS.md`); their range waits on the payoff table.
