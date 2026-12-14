# Peak-RAM estimator: redesign from scratch

Status on 2026-12-01, branch `unified-ram-film`. This report covers:

- how the previous estimator worked and why it is being replaced;
- what has changed so far;
- how the new estimator is built and why each part is designed the way it is;
- what has been validated;
- what remains to do.

Backends in scope: **Lattigo (CPU)** and **HEonGPU (GPU)**. SEAL is out of scope. Most of the work so far is on Lattigo.

---

## 1. Summary

**The quantity to predict** is the peak RAM of the program the compiler generates. For Lattigo, that is the **peak RSS** of the Go process: the largest amount of physical memory it ever occupied. It is the number the benchmarks report, and the number the operating system uses when it kills a process that uses too much memory. The RL agent needs this prediction *before* running anything, to respect a budget.

**The previous estimator** was a closed-form formula on the agent's s-expression, followed by curve fits that map the formula's output to measured RSS. The fits were made on 397 small programs, none of which contained a rotation. Several of its parts were patches: a factor of 1.76 for rotation keys, a monotone clamp at N = 32768, and a safety margin. Network weights (plaintexts) were not counted at all. It was never validated on neural networks.

**The new estimator** is built from the compiled program itself, and every part of it comes from the Lattigo source or from a direct measurement. It has three layers:

1. **Exact sizes** of every object (keys, weights, ciphertexts, buffers), from the Lattigo v5.0.7 source.
2. **Liveness:** which objects exist at each point of the program.
3. **A replay of Go's garbage collector:** the allocations, in program order, replayed through Go's own pacing rule, which turns "live bytes" into "peak RSS".

No coefficient is fitted on the networks. The costs that depend only on the CKKS parameters (runtime, encoder, evaluator) are measured once per parameter set, with a separate tool.

**Results so far.** On 5 networks run locally, the predicted peak RSS is within **+0.1% to +1.3%** of the mean of 5 measured runs for conv2d, full_dnn, mlp and lola, and **−9.7% (−3 MB)** for cryptonets, whose heap is small. Live memory alone, which is what the previous design's formula part computes, misses by −19% to −33%. On the cluster, with every prediction written before the runs: **lenet −2.8%** (17 GB), **ResNet-20 −5.1%** (90 GB) and **ResNet-34 −5.4%** (107 GB), both with bootstrapping, and **ResNet-50 +16.5%** (233 GB). The ResNet-50 error came from Go's forced cleanup every 2 minutes, which the simulator did not model. With it, ResNet-50 is at **−1.6%** and ResNet-20/34 at −5.5% / −6.0% (section 4.4).

Along the way, the work found and fixed problems outside the estimator: generated programs that took hours to compile, a missing import that broke every bootstrapped network, and a bootstrap placement that placed too few bootstraps. It also found that the ResNet benchmarks compute invalid values (section 4.8), which is open.

**What remains:**

- the remaining underestimate of about 5% (phase of the GC sawtooth);
- the ResNet benchmarks' values (waiting for their author);
- add HEonGPU;
- port the program construction to Python, so that the RL agent can use the estimator on its expressions;
- build the fitting / calibration / test sets;
- add the conformal margin;
- set the budgets;
- only then, train.

---

## 2. The previous estimator: how it worked

Files: `RL/fhe_rl/memory.py`, `RL/pytrs/ckks_memory_estimator.py`, `RL/fhe_rl/packing.py`, `RL/fhe_rl/memory_calib.json`. The entry point is `MemoryEstimator(margin=False).estimate(expr)`, used by the RL environments.

Steps, for one s-expression:

1. **Packing** (`packing.py`). The expression is rewritten the way the compiler packs vector lanes. Rotations inside `Vec` lanes are dropped.
2. **Parameters** (`chehab_params(depth)`). N, L and K are chosen from the multiplicative depth, mirroring the compiler's default parameter selector. Bootstrapping is assumed above depth 12.
3. **Closed-form terms** (`estimate_peak_memory`), in bytes:
   - relinearization key = `ceil(L/K) · 2 · N · (L+K) · 8`;
   - Galois keys = (number of distinct rotations) × the same size;
   - public + secret key = `3 · N · (L+K) · 8`;
   - "context_evaluator" = `a · N · (L+K) · 8`, with `a = 26.50` for CPU;
   - "key_switching_scratch" = `(c · L + r · [has rotations]) · N · (L+K) · 8`, with `c = 0.72`, `r = 1.50`;
   - ciphertexts = the peak of live ciphertext bytes, from a liveness pass over the expression DAG (`_Liveness`). **Constants (plaintexts) are not counted.**

   The coefficients `a`, `c` and `r` were fitted on measurements; they are not derived from the library.
4. **Calibration per N** (`memory_calib.json`, "calib-v3-packed"), applied to everything except the Galois keys:
   - N = 16384: a log-log fit, `log rss = a + b·log(net) + cL·L`, with a = −0.14, b = 1.22, cL = −0.067 (267 rows);
   - N = 32768: a constant ratio, `rss = 1.76 × net` (130 rows).
   Both were fitted on a pilot of **397 programs, all without rotations** (`"note": "fit on G=0 pilot rows only"`).
5. **Galois keys** multiplied by `GALOIS_KEY_FACTOR = 1.76`, taken from a synthetic probe. Programs with rotations were never validated against the pipeline (`validated = (G == 0)`).
6. **Monotone clamp** (`_MONO_FACTOR = 1.05`). The N = 16384 fit extrapolated so steeply in L that a deeper program could be predicted *smaller* when it crossed to N = 32768. The fix was to force every N = 32768 prediction above 1.05 × the largest N = 16384 floor.
7. **Margin:** multiply by the held-out p90 ratio (1.049 and 1.056). This is off during training (`margin=False`).

### Why it is being replaced

| Problem | Consequence |
|---|---|
| Curve fits on 397 pilot programs, all without rotations | Every program with a rotation is predicted outside the data the fit was made on. Rotations are exactly what the agent manipulates. |
| Weights (plaintext constants) not counted | For neural networks, weights are often the largest term (mlp: 111 MB of 241 MB live; lenet: 7.2 GB of 13.6 GB). |
| Coefficients `a`, `c`, `r` fitted, not derived | They cannot be justified in the paper, and they don't transfer to other parameter sets. |
| GC slack absorbed by a ratio (1.76) or a log-log fit | The measured RSS / live ratio ranges from 1.6 to 2.5 depending on the program. One ratio cannot be right, as section 4.4 shows. |
| Patches (Galois factor 1.76, monotone clamp, two models for two N) | A design of patches is hard to defend and fragile outside the pilot. |
| Never validated on neural networks | The networks are the paper's main benchmarks. |
| Budgets don't bind on the training set | Over the 42,674 training expressions, the predicted maximum is 720 MB and the p99 is 162 MB, so the budgets of 1500 / 2000 / 2600 MB are never exceeded. The training set also contains no rotation (`<<`). The constraint is therefore not exercised during training. |
| The measured "peak RAM" included benchmark overhead | Key serialization and the plain reference added garbage to the measurement (fixed, see section 3). |

---

## 3. What changed so far

**Nothing of the previous estimator has been removed yet.** `fhe_rl/memory.py` is still what `env.py`, `env_unified.py`, `run.py` and `unified_bisection.py` use. The new estimator lives alongside it and is **not yet connected to training**. It will replace the old one once it is validated and once the RL agent can call it (section 7).

Changes made, by commit (all on `unified-ram-film`, pushed):

| Commit | Change | Why |
|---|---|---|
| `34b8325f` | The unified system uses the peak-RAM constraint by default instead of noise (noise is still selectable). | The constraint of the paper is peak RAM. |
| `3f2e2a4f` | `--export-program`: the compiler writes the generated program as JSON (`chehab-program/1`). For each term it records the operation, operands, level-relevant information and **the buffer it writes into**; it also records the CKKS parameters and the rotation keys. | The tree s-expression grows multiplicatively with depth (shared subexpressions are printed again each time). It cannot represent the networks; lenet's tree did not even fit in memory. The export lists each operation once. |
| `d70457f5` | `scripts/export_nn_programs.sbatch` | Exports all 13 networks on the cluster. |
| `5d739a8e` | `RL/fhe_rl/program_memory.py` (live-memory part) and `// term <id>` markers in the generated Go, written only when exporting. | First version of the new estimator, and the markers needed to check it inside the circuit. |
| `97c72482` | `src/fheco/ckks/level_dag.cpp`: the bootstrap placement solver looks nodes up in its hash table instead of scanning all nodes for every edge. The result is identical. | The scan made the solver quadratic with string comparisons; every ResNet hit the 2-hour limit. It now takes 6 s for ResNet-20. All ResNets and AlexNet now export. |
| `d5696f34` | Generated Lattigo `main`: the key size is printed with `BinarySize()` instead of serializing every key, and the RAM sampler stops right after the circuit, with the plain reference computed afterwards. | The serialization copied every rotation key (105 MB of garbage for mlp), and the reference allocated one array per operation (about 1.4 GB for lenet) during the measured window. The reported peak now covers setup + inference only. Printed key sizes are identical, and precision is unchanged. |
| `bd53f977` | Peak-RSS prediction (cost table, allocation trace, GC simulation), the cost profiler `benchmarks/memory_costs/`, and the measured cost tables `RL/fhe_rl/memory_costs/*.jsonl`. | Second and third layers of the new estimator. |
| `42bfa0ab` | `scripts/measure_lattigo_memory.sbatch` | Measures the networks and their object costs on the cluster. |
| `554f0ae7`, `2f69b0a6`, `2ebb91f4` | Measurement job: load Go on the compute nodes; one build at a time (`flock`) and one profiler binary per job; a failed run is recorded with its exit code instead of stopping the job; Go's build cache on `/scratch`; no `module load gcc` (it breaks the conda compiler `build/` is configured with). | Every one of these crashed a job in its first minute on the cluster. |
| `0b0470c6` | Generated Lattigo program: the weight encoding and the plain reference are split into functions of about 4,000 lines (`init_constants_<i>`, `reference_<i>`); the reference keeps its values in a table and drops each one after its last use. The bootstrapping header imports `ringqp`. | The Go compiler's time grows much faster than linearly with a function's size: lenet did not build in 5½ hours, and now builds in 6 minutes; mlp went from 290 s to 22 s. Without the import, every bootstrapped network failed to build. |
| `e7d87fe0`, `da39eaea`, `29ba8935`, `0cae4c52`, `ecdc9c7c` | Bootstrapping in the estimator (section 4.6). The job writes the estimator's prediction before the runs. | Predictions are recorded before the measurement exists. |
| `015d20ae` | Bootstrap placement counts the explicit rescales and mod_switches; the generated code stops with an error on a failed bootstrap. | The placement placed 2 bootstraps in ResNet-20 where 5 are needed (section 4.8). |

A change that was proposed and dropped: reusing the encoding buffer of the weights. The profiler showed that 96% of the encoding garbage is allocated **inside Lattigo** (section 4.4). Removing it would require patching the library we benchmark against.

---

## 4. The new estimator

File: `RL/fhe_rl/program_memory.py`. Main entry points:

- `peak_memory(program)`: peak **live** bytes, by component;
- `predict_rss(program, default_costs(program))`: predicted **peak RSS**, with the startup RSS, the peak heap and the number of GC cycles.

From the command line:

```
cd RL && python3 -m fhe_rl.program_memory <export>.json ...
```

### 4.1 Input: the exported program

The compiler is run with `--export-program out.json`. The JSON lists every term in the order the code generator emits them. Each term has:

- its role (input, constant, operation) and its type (ciphertext or plaintext);
- the operation and its operands;
- whether a constant is a scalar;
- the **buffer** (`object`) the generated code writes the result into. The generator reuses buffers like registers, and the export records which one each term uses;
- whether a ciphertext is rotated through hoisting.

The file also records the CKKS parameters (`log_n`, `log_q`, `log_p`, `log_p_boot`, ring type, bootstrapping) and the list of rotation steps, which gives one Galois key each.

**Why the compiled program and not the s-expression:** memory is decided by what the code generator emits. That covers which buffers it reuses, which constants become plaintexts, which rotations are hoisted, and where it rescales and bootstraps. The export contains exactly that. It is also the only representation that scales to the networks.

### 4.2 Layer 1: exact sizes of every object

All sizes come from the Lattigo v5.0.7 source. In the formulas:

- N is the ring degree;
- Q is the number of ciphertext primes (one "row" of N 64-bit numbers per prime);
- P is the number of key-switching primes;
- dnum = ceil(Q / P);
- one row is N × 8 bytes.

| Object | Size | Lattigo source |
|---|---|---|
| Ciphertext at level ℓ | 2 polynomials × (ℓ+1) rows | `rlwe.NewCiphertext` |
| Weight (plaintext constant) | 1 polynomial × Q rows (always at the maximum level) | `hefloat.NewPlaintext(params, MaxLevel)` in the generated code |
| Relinearization key, Galois key | dnum × 2 polynomials × (Q+P) rows | `rlwe.NewGadgetCiphertext` |
| Per-key table in the evaluator | N × 8 bytes per Galois key | `rlwe.NewEvaluator` (`AutomorphismIndex`) |
| Decomposition buffer (hoisting, evaluator) | **Q** QP polynomials, not dnum | `BaseRNSDecompositionVectorSize(MaxLevelQ, 0)` = (levelQ + 1) / 1 |
| Evaluator buffers | a degree-2 ciphertext, 6 QP polynomials, 1 Q polynomial, the decomposition buffer, N words, 3 Q polynomials | `rlwe.NewEvaluatorBuffers`, `ckks.newEvaluatorBuffers` |

Go allocates small objects in fixed **size classes** and large ones in whole 8 KiB pages, so every size is rounded the same way (`size_class()`).

**Two rules on buffers, both read from the source:**

- **A reused buffer keeps the size of its highest level.** `ring.Poly.Resize` only shortens the slice of rows; each row is its own allocation, and the dropped rows stay reachable from the slice's backing array, which Go's GC scans in full.
- **A buffer lives from its first write to its last use.** Go's compiler frees a local variable after its last use. Input ciphertexts and outputs live for the whole call, since they are held in maps.

### 4.3 Layer 2: liveness and the live-memory curve

`peak_memory()` replays the operations in order. It tracks each term's level: each `rescale` and each ciphertext × ciphertext `mul`, which the generator emits as `MulRelin` + `Rescale`, drops one level. It also tracks each buffer's allocated level and lifetime, and sums the live bytes at every operation.

**Validation with probes.** A probe is a line added to a *copy* of the generated program. At a chosen operation, it forces a GC and prints the exact live heap; the `// term <id>` markers tell where each operation starts. About 40 probes were placed in each of the 5 local networks. Measured − predicted should be **constant**: the fixed objects the model does not list, such as the Go runtime, are the same at every probe.

| Network | Prediction varies by | Measured − predicted | Spread across probes |
|---|---|---|---|
| conv2d | 0.06 MB | 0.58–0.60 MB | 0.027 MB |
| cryptonets | 0.63 MB | 0.91–0.95 MB | 0.045 MB |
| full_dnn | 0.88 MB | 0.92–0.98 MB | 0.062 MB |
| mlp | 10.75 MB | 8.03–8.12 MB | 0.091 MB |
| lola | 8.50 MB | 7.99–8.00 MB | 0.012 MB |

The probes found two errors, both now fixed:

- the decomposition buffer holds Q polynomials, not dnum;
- hoisting is decided per term, not per buffer.

Before the circuit, keys and weights match too, measured as the change in live heap across each phase. For mlp, the keys come to 109.5 MB measured and 109.5 MB predicted, and the weights to 111.5 MB measured and 111.4 MB predicted.

### 4.4 Layer 3: from live bytes to peak RSS (the garbage collector)

**In plain words, before the details.** A Go program does not free memory as soon as it stops using it. That memory becomes **garbage**, and from time to time Go runs a **cleanup** (garbage collection, GC) that frees all of it at once. A cleanup has two phases:

- **marking**: starting from the program's variables, Go follows every pointer and marks every object that is still reachable, hence still useful. This takes time proportional to the live memory (seconds for tens of GB), and Go does it *while the program keeps running*, using 25% of the CPU;
- **sweeping**: everything not marked is garbage, and its space is reused.

Between two cleanups the garbage piles up, so the memory follows a sawtooth: it climbs with the garbage, drops at each cleanup, climbs again. The peak we measure is the highest tooth, and its height depends on *when* the last cleanups happen. Encoding the weights is where most garbage is made: each weight leaves Lattigo's internal temporary copies behind while live memory keeps growing.

**Why live bytes are not enough.** Go does not free garbage immediately. It lets the heap grow to a **goal** of about 2 × what was live after the previous collection (GOGC = 100), then collects. The RSS therefore also holds the garbage allocated since the last collection. Measured peak RSS / live ranged from 1.6 to 2.5.

**Options considered:**

1. **A ratio on live memory.** This is what the previous estimator did. It's wrong because the ratio varies with the program.
2. **`GOMEMLIMIT`,** which makes the runtime enforce the budget. Tested: RSS dropped to within 2–15 MB of the limit, but the circuit ran 62% slower on mlp and 140% slower on lola when the limit was tight. Rejected, because it slows down at the limit and would change the reported timings.
3. **Replaying the program's allocations through Go's pacing rule.** **Chosen.** This is the same method as the deep-learning memory estimators DNNMem (Gao et al., FSE 2020) and xMem (Middleware 2025), which replay a computation graph through a model of the framework's allocator. Here, the allocator is Go's GC.

**Where the garbage comes from.** Every allocation of the 5 programs was measured per phase and per operation, using Go's cumulative allocation counter at each term marker. For mlp:

| Phase | Allocated | Stays live | Garbage |
|---|---|---|---|
| Keys | 223 MB | 110 MB | 113 MB, of which 105 MB was the serialization copy, now removed |
| Weight encoding | 577 MB | 111 MB | 465 MB |
| Plain reference | 76 MB | 0 | 76 MB, now outside the measured window |
| Encrypted circuit | 11 MB | ~11 MB | ~0 |

The circuit produces almost no garbage, because Lattigo reuses its evaluator buffers. The garbage comes from setup, mainly from encoding the weights. The Go allocation profiler traced that garbage to `ckks.SingleFloat64ToFixedPointCRT`, which calls `ring.ModuliChain()` (8·Q bytes) and `ring.BRedConstants()` (24·Q bytes) **once per non-zero coefficient**. That gives an exact formula for the garbage of one encoded weight:

```
garbage per weight = size_class(slots × 8)                    (the values array)
                   + nonzero_coefficients × (size_class(8Q) + size_class(24Q))
```

A scalar constant encodes to a single non-zero coefficient.

**Costs measured once per parameter set.** The cost profiler (`benchmarks/memory_costs/main.go`) reads the parameters from an export and measures, for one object at a time:

- the bytes **allocated** (`TotalAlloc`);
- the bytes **live** afterwards (`HeapAlloc` after a forced GC).

It forces GCs, which is fine in a measurement tool. Every object is kept alive until the end, because otherwise Go frees an object after its last use and the next step subtracts it. This caused two artifacts in the first versions of the tool. The output is a cost table, `RL/fhe_rl/memory_costs/lattigo_logn<..>_q<..>_p<..>_<ring>.jsonl`, found automatically by `default_costs(program)`.

Measured / formula (live part):

| Object | conv2d | cryptonets | mlp | lenet |
|---|---|---|---|---|
| Relinearization key | 0.898 | 0.990 | 1.000 | 1.000 |
| Galois key | 0.979 | 1.000 | 1.000 | 1.000 |
| Weight plaintext | 0.999 | 1.000 | 1.000 | 1.000 |
| Input ciphertext | 0.958 | 0.987 | 0.999 | 1.000 |
| Garbage per weight (measured vs formula) | 0.026 vs 0.033 MB | 0.1196 vs 0.1191 | 1.5632 vs 1.5625 | 4.0629 vs 4.0625 |

The deviations at N = 512 are a few kilobytes of bookkeeping. With only 2 primes, some coefficients of conv2d's weights round to zero, and zero coefficients allocate nothing.

Measured once per parameter set, with no formula needed because they don't depend on the network:

- the fixed setup (parameters, key generator, encoder, encryptor/decryptor, evaluator): 0.51 / 1.33 / 19.8 / 51.1 MB;
- the startup RSS: about 9 MB (11.6 MB for lenet).

**The allocation trace** (`allocation_trace`) lists the events "allocate A bytes; live memory changes by D" in the order of the generated `main`. For each thing the program does, the simulator needs two numbers: **how much memory it asks for** (including what is thrown away right after) and **how much of it stays useful**. Examples from ResNet-20:

| Program step | Asks for | Stays useful | Where the numbers come from |
|---|---|---|---|
| Create a Galois key | 59 MB | 59 MB (the key) | profiler (the kept part equals the formula) |
| Create the bootstrapper | 14,800 MB | 3,846 MB (matrices + buffers) | profiler for the 14.8 GB; **formula** for the 3.8 GB kept |
| Encode one weight | 5.5 MB plaintext + ≈ 24 MB of temporary copies inside Lattigo | 5.5 MB | formula (`encode_garbage`, per non-zero coefficient) |
| One circuit operation | its result ciphertext (and temporaries) | depends on which ciphertexts are no longer used | the live-memory sweep (`peak_memory`) |

The order of the events:

1. parameters → key generator + sk/pk → relinearization key → each Galois key;
2. the key generator dies;
3. encoder → encryptor/decryptor → evaluator (fixed part + N × 8 bytes per key);
4. for bootstrapped programs: bootstrapping parameters → bootstrapping keys → bootstrapping evaluator (the generated `main` builds them right after the evaluator);
5. input encryption, plus one more encryption from the timing loop;
6. each weight;
7. each operation of the circuit: buffer allocations, and buffer deaths that lower the live memory; a bootstrap call allocates what the profiler measured for one call.

**The GC simulation** (`simulate_gc`) applies the rule from the Go runtime source (`runtime/mgcpacer.go`):

- goal = live after the last cycle × (1 + GOGC/100), at least 4 MiB;
- a cycle starts at the **trigger** = `max(marked + 61/64 · (goal − marked), goal − 4 MiB)`, the runtime's upper bound;
- it keeps the live bytes of that moment.

The trigger choice is supported in two ways:

- **by the logs:** `GODEBUG=gctrace=1` shows the real cycles starting at goal − 4 MB (mlp: 146 for a goal of 150, 306 for 310, 362 for 366);
- **by the results:** the runtime's lower bound (45/64) underestimates every network.

**Where each rule comes from, and what is documented.**

- **The goal is documented exactly** in the Go GC guide: `goal = live + (live + GC roots) × GOGC / 100`. The GC roots are the goroutine stacks and global variables, a few MB here against GBs of heap, so the simulator uses `goal = 2 × live` (GOGC = 100, the default, which the generated programs keep). The roots term is left out; it is negligible at these sizes.
- **When a cleanup starts is not a fixed formula.** The pacer design document (Go 1.18) explains that the runtime *measures*, on the previous cycles, how fast the program allocates compared with how fast marking progresses, and starts the cleanup so that marking finishes just as the heap reaches the goal. Only the bounds are fixed: between 60% and 95% of the distance from live to goal, with a 4 MiB margin for large heaps (`runtime/mgcpacer.go`). The exact start therefore depends on the machine's speed, not only on the program, and cannot be derived from the documentation alone.
- **The simulator takes the latest bound** (95%, or goal − 4 MiB). This is right when marking is fast compared with allocation, which the logs confirm on the small networks. It is the assumption most likely to break on very large heaps, where marking takes seconds.

**The simulation, step by step** (`simulate_gc`). It keeps four numbers: **live** (still useful), **heap** (what Go holds: live + uncollected garbage), and the **goal** and **trigger** computed at the last cleanup. For each event of the trace:

1. if the event only frees (an object dies), live goes down and the heap does not move: the garbage stays until the next cleanup, as in Go;
2. if the event allocates, the allocation is added to the heap gradually; if the heap reaches the trigger partway, a cleanup happens at that point: the heap drops to the live memory of that moment, a new goal (2 × live) and trigger are computed, and the rest of the allocation continues (possibly causing another cleanup);
3. the highest heap ever reached is kept.

Small example: 10 GB live after a cleanup, so goal = 20 GB. Each weight adds 0.1 GB live and 0.5 GB garbage. After 16 weights the heap is at 19.6 GB; on the 17th it reaches 20 GB, a cleanup happens, the heap drops to the 11.7 GB still live, and the new goal is 23.4 GB. The peak is the top of the highest tooth, about 2 × the live memory at the last cleanup, lower if the encoding ends before a tooth fills up.

**From the peak heap to the peak RSS.** The RSS is the RAM the operating system has actually given the process: the heap plus what Go needs to exist (its code and internal structures, about 10 MB, nearly constant). The profiler measures, at the start of an empty Go program, the RSS (`start_rss`, 10.5 MB for the ResNet parameters) and the heap (`start_live`, 0.4 MB). So:

```
predicted peak RSS = start_rss + (peak heap − start_live)
ResNet-20:           10.5 MB  + (85,262 MB − 0.4 MB) ≈ 85,273 MB
```

**What the simulation simplifies:**

| Simplification | Real behaviour of Go | Possible effect |
|---|---|---|
| The trigger is always the latest bound | Go starts earlier when it expects a lot of allocation during marking | at very large heaps, lower real teeth: an overestimate |
| A cleanup is instantaneous | marking takes time; what is allocated meanwhile survives the cycle (floating garbage) | higher real teeth: an underestimate |
| Allocations are spread evenly within an event | the order inside an event varies | small shifts in when cleanups happen |

None of these numbers is fitted: the 2×, the 95%/60% bounds and the 4 MiB are Go's constants.

**The second reason Go cleans up: a timer (found with `gctrace` on ResNet-50).** Go starts a cleanup for two reasons, not one:

1. **the heap reaches the trigger** (the rule above);
2. **no cleanup has run for 2 minutes.** A background thread of the runtime (`sysmon`) then forces one. The constant is `forcegcperiod = 2 * 60 * 1e9` nanoseconds in `runtime/proc.go`. It exists so that a program that allocates slowly still gives memory back. It is the same on every machine.

The first version of the simulator modelled only reason 1. On the small networks the difference is invisible, because the heap reaches the trigger long before 2 minutes pass. ResNet-50 is different. Encoding its weights takes many minutes, and the heap is around 200 GB, so the next trigger would be around 400 GB. The program never gets there: every 2 minutes the timer cleans up first. The `gctrace` output shows this directly. The last real cycles of ResNet-50 are exactly 120 s apart and marked `(forced)`, at 203 → 223 → 237 GB. The simulator, without the timer, let the heap grow to its next trigger instead: 271 GB, hence the +16.5%.

**How the timer is simulated.** The simulator needs a clock, so every event of the allocation trace now carries a duration:

- the cost profiler measures how long each setup step takes (key generation, each kind of key, encoder, evaluator, one weight, one scalar constant, the bootstrapper, one bootstrap call). It prints this as `ns` on each line of the cost table (`CostTable.seconds`);
- circuit operations other than bootstraps count as 0 s. They are short next to the encoding and the bootstraps. This is a simplification.

`simulate_gc` advances the clock event by event. Within an event, allocation and time are spread evenly. A cleanup happens at whichever comes first: the heap reaching the trigger, or 120 s since the last cleanup. As in Go, the timer only counts after a first cleanup has happened. A forced cleanup does the same as a normal one: the heap drops to the live memory, and a new goal and trigger are computed.

**Results with the timer** (step durations profiled on one compute node, ResNet-20 parameters; the runs were on other nodes):

| Network | Simulated peak heap, no timer | with timer | Real max heap (`gctrace`) | Predicted RSS with timer | Measured RSS (mean) | Error |
|---|---|---|---|---|---|---|
| resnet20_relu | 85,262 MB | 84,880 MB | — | ≈ 84,890 MB | 89,878 MB | −5.5% |
| resnet34_relu | ≈ 101,194 MB | 100,571 MB | 107,325 MB | ≈ 100,581 MB | 107,033 MB | −6.0% |
| resnet50_relu | ≈ 271,598 MB | 229,381 MB | 236,789 MB | ≈ 229,391 MB | 233,105 MB | **−1.6%** (was +16.5%) |

The other 11 predictions (local networks, lenet) are unchanged, since their programs never go 2 minutes without a cleanup.

**Cycle-by-cycle check against `gctrace`.** Go does not label timer cycles in `gctrace`; `(forced)` only marks explicit `runtime.GC()` calls. They are recognised by their 120 s spacing and by a heap below its goal.

- **ResNet-50.** The real cycles are trigger cycles up to 739.6 s. After that the timer drives them: 859.9, 980.3, 1100.8, 1224.9 s (120.4 s apart). The peak, 236.8 GB, is the tooth that ends at 1100.8 s, when the weights are finished (160.4 GB live afterwards). The simulation has the same structure: timer cycles from 836.5 s, with the peak tooth ending when the weights are finished (229.4 GB, 160.3 GB live afterwards). The difference is speed. In one 120 s window the real heap grows by 94 GB (142.9 → 236.8). The simulated heap grows by 85 GB (144.5 → 229.4), because the profiled time per weight is about 10% slower than the measurement node's. The −3% on the heap is therefore the machine-speed dependence described below.
- **ResNet-34.** The real peak (107.3 GB) is a timer cycle at 509.7 s, exactly 120.1 s after the last trigger cycle (389.6 s, 54.1 GB live, goal 108.1 GB). It fired just before the heap reached the trigger. The simulation's last trigger cycle kept about 50 GB, so its tooth stops at 100.6 GB. Its next tooth only reaches 86 GB before the timer fires (573.4 s). This is the phase problem: the peak is about 2 × the live memory at the last cycle, and the real last cycle happened a little later in the encoding than the simulated one.
- **Two profiling runs** of the step durations (two jobs) give 229,381 and 229,942 MB for ResNet-50: the prediction is stable against timing noise on one node.

**What the timer adds, honestly.** The 2-minute rule is machine-independent, but *where in the program* those 2 minutes fall depends on how fast the machine runs each step. A node twice as slow encodes half as many weights between two forced cleanups, so its teeth are lower. The prediction therefore depends on the step durations of the machine it was profiled on. In practice this only matters for programs that run for several minutes with a huge heap. The calibration set will measure how much it moves the error.

**What remains: the phase of the sawtooth (ResNet-20 and -34, about −5%).** All three ResNets are now underestimated. The peak is the top of the highest tooth, and where the teeth fall depends on every earlier cleanup. One cleanup missed or added early on, for example a real one at startup (47 → 17 MB) that the simulation does not reproduce, shifts all later teeth. The last tooth can then end a few GB higher or lower. Underestimates are the dangerous side for a budget. They are handled either by a phase-independent upper bound or by the conformal margin (section 7).

**A bound that does not depend on the phase (`peak_bound`).** The simulation picks one sequence of cleanups. The bound looks at all of them at once. Whatever the sequence, every tooth starts at a cleanup, at some moment t, with the heap at the live memory L(t). It cannot rise above two ceilings:

- **the goal:** 2 × L(t). Go starts the next cleanup before the heap goes past it;
- **the timer:** L(t) + what the program allocates in the 120 s after t. The next cleanup comes at the latest 2 minutes later.

The tooth is at most the smaller of the two. The peak is at most the largest such value over all t. The bound is computed at every event boundary, and at 16 points inside each event that allocates more than 1/1000 of the trace. ResNet-34's real case fits this: its last cleanup kept 54 GB, and the heap reached 107 GB just before the timer. Without step timings, the timer ceiling becomes "everything allocated until the end".

Synthetic check: 20 GB live at the start, then 300 weights of 0.5 GB live plus 2 GB garbage, each taking 5 s, so 60 GB are allocated every 2 minutes. The simulation gives 215.7 GB, and the bound 218.0 GB, which is 158 GB live plus 60 GB. Without the timer, the bound would be 283 GB. At a machine speed of × 0.8 the bound is 208 GB, and at × 1.25 it is 230 GB: a faster machine allocates more within 2 minutes.

**Bound on the local networks** (no step timings in their cost tables, so the timer ceiling is off; RSS = start_rss + heap − start_live):

| Network | Measured RSS (mean) | Simulation | Bound |
|---|---|---|---|
| conv2d | 12.0 MB | +1.0% | +1.0% |
| cryptonets | 32.3 MB | −9.6% | **−4.5%** |
| full_dnn | 32.2 MB | −1.2% | +1.2% |
| mlp | 383.5 MB | +0.3% | +8.3% |
| lola | 329.8 MB | +0.1% | +6.8% |
| lenet | 16,953 MB | −2.8% | **−1.9%** |
| resnet20_relu (repo table, without timings) | 89,878 MB | −5.1% | +3.8% |

**What this shows.** The bound is an upper bound *of the model*: it covers every possible GC phase. It does not cover errors elsewhere in the model. On cryptonets and lenet even the bound is below the measurement. So something outside the GC phase is missing there, about 1.5 MB on cryptonets and about 300 MB on lenet. Possible sources: the RSS beyond the heap (memory freed by a cleanup but not yet returned to the system, span fragmentation, runtime structures that grow with the heap), Go's GC roots in the goal, or what is allocated during marking. Two consequences:

- a guaranteed budget still needs the conformal margin on top;
- RSS vs heap should be measured on lenet, e.g. `gctrace` next to the RSS sampler, to find these MB.

**Bound on the ResNets, with the step timings** (the timed cost table, now the repo's table for these parameters; RSS = heap + 11.6 MB):

| Network | Measured RSS (mean) | Simulation | Bound, profiled speed | Bound, speed × 0.8 / × 1.25 |
|---|---|---|---|---|
| resnet20_relu | 89,878 MB | −5.5% | 91,865 MB (+2.2%) | 91,260 / 92,481 MB |
| resnet34_relu | 107,033 MB | −6.0% | 107,980 MB (+0.9%) | 107,242 / 108,664 MB |
| resnet50_relu | 233,105 MB | −1.6% | 231,219 MB (**−0.8%**) | 217,056 / 248,922 MB |

The bound covers ResNet-20 and -34, closely. ResNet-50 is the only network where the timer ceiling sets the peak, and there the bound depends on the machine's speed. At the profiled speed it is 0.8% below the measured RSS, and 2.4% below the real heap of 236.8 GB. The measurement node was about 10% faster (cycle-by-cycle check above). At × 1.25 the bound covers it, at +6.8%.

### 4.5 Validation of the peak RSS (5 local networks, new harness, 5 runs each)

| Network | Live only | Predicted RSS | Measured (min–max) | Mean | Error |
|---|---|---|---|---|---|
| conv2d | 9.7 MB | 12.1 | 11.9–12.1 | 12.0 | +0.2 MB (+1.3%) |
| cryptonets | 22.5 | 29.2 | 32.1–32.6 | 32.3 | −3.1 MB (−9.7%) |
| full_dnn | 23.7 | 31.8 | 31.7–32.5 | 32.2 | −0.4 MB (−1.2%) |
| mlp | 260.5 | 384.6 | 372.4–390.9 | 383.5 | +1.1 MB (+0.3%) |
| lola | 221.2 | 330.2 | 322.6–335.1 | 329.8 | +0.3 MB (+0.1%) |

The simulated GC cycles of mlp follow the real ones: 12 cycles in both, with the last one at 376 → 226 MB simulated and 362 → 217 MB real.

**Known limits:**

- **Small heaps (under about 30 MB).** The peak is the top of the last cycle of the sawtooth. Near the 4 MB floor, a cycle 1–2 MB earlier or later moves that top by a few MB (cryptonets −3 MB). The calibration set will quantify this, and the conformal margin will cover it.
- **Run-to-run variation.** The same program varies by about ±3–5% between runs (mlp: 372–391 MB), because GC timing and the 0.1 ms RSS sampler differ from run to run. Validation therefore always compares against several runs.

**Cluster validation (Go 1.25.4, compute nodes).** Each prediction was written by the job before the runs (`prediction.txt`).

| Network | Predicted peak RSS | Measured (mean, runs) | Range | Error | Build | Time per run |
|---|---|---|---|---|---|---|
| lenet | 16,484 MB | 16,953 MB (5) | 16,652–17,171 | **−2.8%** | 352 s | 81 s |
| resnet20_relu | 85,273 MB | 89,878 MB (3) | 89,576–90,274 | **−5.1%** | 94 s | 709 s |
| resnet34_relu | 101,204 MB | 107,033 MB (3) | 106,828–107,368 | **−5.4%** | 119 s | 906 s |
| resnet50_relu | 271,608 MB | 233,105 MB (3) | 230,583–235,332 | **+16.5%** | 279 s | 1,877 s |

The time per run covers the whole program (keys, bootstrapper, weight encoding, inference, precision check). The ResNet runs computed invalid values (section 4.8), which does not change their memory: the same objects are created whatever the values.

ResNet-50 was the outlier: the measured peak is 1.43 × its live peak, the simulated one was 1.66 ×. The cause was not the trigger rule. Go's `gctrace` showed that marking takes under a second and that the last cleanups are forced every 120 s. The simulator now models that timer (section 4.4): ResNet-50 −1.6%.

**RL programs: CHEHAB benchmarks and a training sample (cluster).** `scripts/measure_expression_memory.py` compiles each expression with the RL pipeline (`veclang_runner`, which now writes the export), profiles every new parameter set, writes the predictions, then builds and runs each program 3 times. `scripts/summarize_expression_memory.py` summarizes the results.

The first run lost 34 benchmarks and 22 training programs at the build: the Lattigo generator wrote `eval.NegNew`, which Lattigo v5 does not have (the old calibration harness patched the generated file instead of the generator). The generator now writes `eval.MulNew(x, -1)`: exact, no level consumed, scale unchanged, one new ciphertext at the same level, as the estimator assumes. The second run, below, measured every program that compiled.

| Set | Measured | Error, median | p10 … p90 | Worst under / over | Bound, median (min … max) | Run-to-run spread, median (max) | Kendall τ: prediction / bound / live peak |
|---|---|---|---|---|---|---|---|
| CHEHAB benchmarks (`benchmarks.txt`) | 69 of 69 | +1.7% | −2.5% … +9.3% | −7.9% / +20.6% | +5.9% (−1.2% … +34.0%) | 3.1% (22.0%) | 0.983 / 0.986 / 0.984 |
| Training sample (150 random lines of `final_llm_dataset.txt`, seed 0) | 143 of 150 | +0.1% | −3.4% … +6.1% | −10.0% / +11.6% | +5.6% (−1.0% … +21.0%) | 5.4% (16.4%) | 0.986 / 0.951 / 0.950 |

By operation mix: 66 benchmarks and all 143 training programs have multiplications (benchmarks: median +1.5%), 3 benchmarks are additions only (+6.8% … +12.2%). None has a rotation.

What these results show:

- **The typical error is zero.** The median error (+0.1% to +1.7%) is smaller than the run-to-run variation of one program (3–5%).
- **80% of the programs are within about −3% … +9%.** The tails (−10%, +21%) are of the same size as the largest run-to-run spread of a single program (16–22%), so they are mostly GC-phase noise, which no point prediction can remove; the margin has to cover it.
- **The bound is almost never exceeded:** its worst case is −1.0% / −1.2%, with a median overestimate of about 6%. In the first run, the programs above 100 MB were all within −4.3% … +5.4%, and the large errors were on programs of 37–95 MB (GC phase, and the untouched buffers of add-only programs).
- **Kendall τ (0.95–0.99) is inflated** by the range of sizes: the live peak alone scores 0.95–0.98. It does not show that the estimator ranks rewrites of one expression correctly.
- 6 training expressions failed in the generator, and 1 crashed `veclang_runner` with signal 8 (an arithmetic error). Not investigated yet.

**What this validation does not cover: the programs the agent produces.** `veclang_runner.generator` compiles the expression as written, and every line of `benchmarks.txt` and `final_llm_dataset.txt` is an unoptimized expression: a `Vec` of scalar computations, with no vector operation and no rotation. So every measured program has no rotation key (checked: the export lists rotations under the op name `rotate`, and none appears). During training, the estimator is called on rewritten states, which contain rotations, rotation keys and hoisted-rotation buffers. Those parts of the estimator are only validated on the 5 networks of the table above. The next measurement must use rewritten expressions, several per source expression, which also gives the meaningful ranking test (rewrites of the same expression).

**Rewritten states: random walks (`scripts/random_walk_states.py`).** To get the states the agent sees, each source expression is rewritten 40 times with the environment's own rules, and the states after 0, 10, 20 and 40 rewrites are kept. At each step the walk picks a rule family uniformly among those with a match (normal rewrites, vectorize, vectorize with rotation, de-rotate), then a rule, then one of its first 16 matches (the environment's `max_positions`). Picking the family first matters: picking uniformly among all matches gives walks made almost only of identity rewrites (`a → a*1`, `a → a+0`, which match everywhere), with no vectorization and no rotation. With families, 6 of 8 test walks contain rotations.

A local test on 8 benchmarks (32 states, 1 run each, WSL machine, not the cluster): 30 compiled, with N = 2¹⁴ and 2¹⁵, 14 with a rotation key, 0.1–2.1 GB. Error: median +6.0%, from +0.4% to +26.3%, never under. Above 200 MB: +0.4% … +9.2%. The rank order of the 42 pairs of rewrites of one source was right for 33 (bound: 35), but with 1 run per program the noise cannot be separated; the cluster run (3 runs) decides that.

**Cluster run of the walks (compute nodes, 3 runs each).** 30 source expressions from the benchmarks and 30 from the training set (seed 0), 4 states each (after 0, 10, 20, 40 rewrites): 120 + 120 states.

| Set | Measured | Simulation, median (p10 … p90) | Worst under / over | Bound, median (min … max) | Run-to-run spread, median (max) | Kendall τ: prediction / bound / live peak |
|---|---|---|---|---|---|---|
| Walks from benchmarks | 118 of 120 | +2.2% (−1.3% … +9.3%) | −3.6% / +16.5% | +5.4% (−1.1% … +28.3%) | 3.9% (24.2%) | 0.971 / 0.964 / 0.952 |
| Walks from training lines | 120 of 120 | +1.3% (−3.6% … +4.8%) | −9.8% / +15.3% | +5.7% (−2.5% … +21.7%) | 5.8% (20.5%) | 0.959 / 0.948 / 0.925 |

By operation mix (simulation, median): with multiplications only +2.1% (benchmarks, 60) and +1.1% (training, 75); with multiplications and rotations +2.8% (54) and +1.5% (45); 4 states with bootstrapping +8.7% (+7.7% … +9.4%).

The ranking test, on pairs of states from the same source whose measured ranges (min–max over the 3 runs) do not overlap:

| Set | Sources | Pairs | Separated by more than the run-to-run variation | Ordered right: simulation / bound |
|---|---|---|---|---|
| Walks from benchmarks | 30 | 174 | 127 | 126 / 125 |
| Walks from training lines | 30 | 180 | 115 | 113 / 113 |

What these results show:

- **The estimator is as accurate on rewritten states as on the source expressions.** States with rotations have the same error as states without (median +1.5% … +2.8%), so rotation keys and rotation buffers are modeled correctly. Before this run they were validated only on the 5 networks.
- **It orders rewrites of one expression correctly.** Of the 242 pairs whose difference is larger than the noise, the simulation orders 239 right (98.8%) and the bound 238. This is the test that matters for the agent, which compares rewrites of the same program; the Kendall τ over all programs does not show it (the live peak alone already scores 0.93–0.95).
- **The bound's worst miss is −2.5%** (training walks), against −1.0% / −1.2% on the unrewritten sets. It stays under the run-to-run spread of one program (median 5.8%), and the conformal margin q is there for it: q will be about 1.025 or a little more, not 1.0.
- **Bootstrapping states are overestimated by about 9%** (only 4 states). That is on the safe side for a budget, but it is a systematic offset; it is too few states to change the model now.
- 1 benchmark state crashed `veclang_runner` (signal 6, an abort) and 1 run failed; not investigated yet.

Problems found on the way, and what was done:

- **The generator rejected every rewritten state.** It loaded the expression with the training loader (`load_expressions`), which also drops expressions not rooted at `Vec` and vector sizes outside the training set. It now compiles the expression as written.
- **Malformed lines in `final_llm_dataset.txt`.** 1,574 lines (3.6%) have unbalanced parentheses (the 6 generator failures); training drops them. 1,442 more (3.3%) have operators with the wrong number of arguments (`(* x)`, a `+` with 25 arguments); the CHEHAB benchmarks use only binary `+`/`*` and `-` with 1 or 2 arguments. **Training keeps these lines.** One of them crashed the compiler (signal 8: a modulo by the size of an empty operand list, `compiler.cpp`); 4 others compiled and were in the training sample (indices 9904, 12540, 33642, 35383). The measurement script now keeps only well-formed lines (41,233 of 44,249).
- **The environment lets rules rewrite the step of a rotation**: `(<< x 1)` becomes `(<< x (* 1 1))`, which the compiler never finishes compiling. The walks skip those matches. In training, the agent could take such actions; this bug of the environment is now fixed (commit 48c96303: no rule matches inside the step of a rotation, in `env_unified.py` and `pytrs`).
- **Some states do not compile to Lattigo**: an operation between two plaintexts ("backend does not support plain plain evaluation"). They are recorded as compilation failures. Another abort happened in the compiler's statistics pass, after the Go program was written; the script now judges compilation by the program written.

### 4.6 Bootstrapping

**What a bootstrap does to memory** (Lattigo source, `he/hefloat/bootstrapping`). The generated code writes `ctX = bootstrapper.Bootstrap(ctY)`. `Bootstrap` returns a **new** ciphertext, so what `ctX` held before becomes garbage. The new ciphertext is at the top level, but it was allocated by `SlotsToCoeffsNew` at `MaxLevel + 3` (the default SlotsToCoeffs depth) and brought down by rescales that only shorten its rows, so it keeps **MaxLevel + 1 + 3 rows**: 14.7 MB instead of 11.5 MB at N = 2¹⁶. `term_levels()` resets the level to the maximum after a bootstrap.

**The bootstrapper's own memory.** Bootstrapping works on its own, larger parameters. For the ResNets, Lattigo derives N = 2¹⁶, **26** Q primes and **8** P primes. It keeps three things:

- **its keys**: the Galois keys (the conjugation key among them), the relinearization key and the 2 encapsulation keys (dense→sparse, sparse→dense). For the ResNets, **51** keys of 8 QP polynomials (dnum = 4, × 2), not the 52 first counted (conjugation had been counted twice);
- **the DFT matrices** of CoeffsToSlots and SlotsToCoeffs: lists of linear transformations, each holding a number of diagonals, each diagonal a QP polynomial at its level (`he.NewLinearTransformation`);
- **a CKKS evaluator on the bootstrapping ring**, sized like the ordinary evaluator (buffers + one index per Galois key).

**Formula, not measurement.** The cost profiler prints the structure of these objects (`bootstrap_structure`: how many QP polynomials at which levels). The estimator computes their bytes as Σ count × (levelQ + 1 + levelP + 1) × N × 8 (`bootstrapper_bytes`). The diagonal counts come from Lattigo's FFT factorization and are taken from the real objects, as the number of rotation keys is taken from the program. Checked against the measured bytes:

| Object | N = 2¹² (test) | N = 2¹⁶ (ResNets) |
|---|---|---|
| Keys | 337.50 vs 337.79 MB (−0.09%) | 6,936.0 vs 6,936.3 MB (−0.01%) |
| Evaluator (DFT matrices + CKKS evaluator) | 59.41 vs 60.90 MB (−2.46%) | 3,846.0 vs 3,880.1 MB (−0.88%) |

At N = 2¹⁶ the matrices take 3,186.5 MB and the evaluator 659.5 MB. The remaining gap is the small DFT, Mod1 and polynomial evaluators, which the formula does not count.

**What is still measured.** What the bootstrapper *allocates* while being built (14.8 GB for the ResNets, 10 GB of which is garbage, which the GC simulation needs) and what one call allocates (1.43 GB) and its live peak (+405 MB above what was live before it, measured with GOGC = 1 and a 100 µs heap sampler during the call). These depend on Lattigo's internal temporaries.

### 4.7 The conformal margin (how a prediction becomes a safe budget check)

**The problem.** The estimator is a few percent off, in both directions. The RL agent must reject programs that exceed a RAM budget. If it compares the raw prediction with the budget, a program predicted at 98 GB for a 100 GB budget is accepted, even though it may really use 104 GB. Some safety margin is needed. The question is how large, and with what guarantee.

**The method (split conformal prediction).** It needs no assumption about the shape of the errors (no Gaussian, no fitted model):

1. Take a **calibration set**: programs that were *not* used to design or tune the estimator. Predict each one, then measure it.
2. For each program, compute a **score**: measured / predicted (1.05 means it used 5% more than predicted).
3. Sort the n scores. For a coverage of 90%, take the ⌈(n + 1) × 0.9⌉-th smallest. Call it q.
4. The safe prediction of any new program is **predicted × q**. The agent checks *predicted × q ≤ budget*.

**The guarantee.** If the new programs come from the same population as the calibration programs, at least 90% of them use no more than predicted × q. This holds for any finite n. It is a theorem about ranks, not an approximation. The condition "same population" is why the sets are split **by source expression** (section 7). The rewrites of one expression are near-copies. If some sit in calibration and others in test, the test coverage looks better than it really is.

**Illustration on the 10 validated networks.** This is only an illustration: these networks served to develop the estimator, so they cannot be its calibration set. With n = 9, a coverage of 90% needs the ⌈10 × 0.9⌉ = 9th smallest score, i.e. the largest.

| Network | measured / simulation | measured / bound |
|---|---|---|
| conv2d | 0.99 | 0.99 |
| cryptonets | **1.11** | **1.05** |
| full_dnn | 1.01 | 0.99 |
| mlp | 1.00 | 0.92 |
| lola | 1.00 | 0.94 |
| lenet | 1.03 | 1.02 |
| resnet20_relu | 1.06 | 0.98 |
| resnet34_relu | 1.06 | 0.99 |
| resnet50_relu | 1.02 | 1.01 |
| **q (90%)** | **1.11** → margin +11% | **1.05** → margin +5% |

This illustrates three points:

- **Simulation or bound.** The bound costs a little on average, but its errors are more concentrated, so its margin is smaller (+5% instead of +11%). Which one gives the tighter *safe* prediction is decided on the real calibration set (section 4.4).
- **One outlier sets the margin when n is small.** Cryptonets' error, on a 32 MB heap, decides the margin for 100 GB programs. The real calibration set needs many programs (hundreds). It may also need separate margins by heap size (*Mondrian* conformal: one q per size class), so that small-heap errors do not inflate the margin of large programs.
- **The margin is checked, not trusted.** On the test sets, the fraction of programs that really exceed predicted × q must be at most about 10%.

**Calibration on the walks, with the fixed compiler (section 4.8: inputs registered once).** All RL sets were measured again on the cluster (3 runs each) after the fix; these numbers replace those above for the paper.

| Set | Measured | Simulation, median (p10 … p90) | Worst under / over | Bound, median (min … max) | Run-to-run spread, median (max) | Rewrites of one source ordered right (simulation / bound) |
|---|---|---|---|---|---|---|
| Walks from benchmarks | 119 of 120 | +2.3% (−1.6% … +8.0%) | −5.4% / +20.4% | +5.5% (−1.1% … +33.8%) | 3.6% (19.4%) | 123 / 122 of 124 |
| Walks from training lines | 120 of 120 | +1.4% (−2.7% … +6.9%) | −10.5% / +15.4% | +7.7% (−0.9% … +22.7%) | 5.2% (16.7%) | 118 / 118 of 125 |
| CHEHAB benchmarks | 69 of 69 | +2.5% (−2.1% … +9.5%) | −4.0% / +18.4% | +5.4% (−0.7% … +27.6%) | 2.8% (20.8%) | – |
| Training sample (150 well-formed lines, seed 0) | 150 of 150 | +0.8% (−3.3% … +7.4%) | −10.4% / +14.6% | +5.6% (−1.4% … +32.7%) | 4.4% (21.0%) | – |

The fix did not change the conclusions: the bound is never more than 1.4% under, and 241 of the 249 pairs of rewrites separated by more than the noise are ordered right (96.8%).

`scripts/calibrate_memory_margin.py`: score = highest of the 3 runs / prediction; the 60 sources are split in halves (all states of a source on the same side); q is the ⌈(n+1)(1−α)⌉-th smallest calibration score.

| Coverage | q, simulation | q, bound | Test coverage of the bound over 200 splits, mean (min … max) | Rule of 4.9 (smaller median overestimate on the calibration half) |
|---|---|---|---|---|
| 90% | 1.052 | 1.008 | 90.1% (71.7% … 98.3%) | simulation (+6.5% vs +8.6%) |
| 95% | 1.065 | 1.016 | 95.2% (85.0% … 100%) | bound (+10.1% vs +10.2%) |
| 99% | 1.104 | 1.033 | 99.1% (94.2% … 100%) | bound (+12.1% vs +18.9%) |

q is from all 239 states. With the bound and q at 99%, the sets not used for calibration are covered at 100% (benchmarks: 69 states, 100% of runs) and 99.3% (training sample: 99.8% of runs), with a median overestimate of +8.9% / +9.1%. The overestimate comes from the bound itself on small programs (test half: +12.9% under 100 MB, +5.3% above), not from q.

What this shows:

- **The mean coverage over splits is the target** (90.1%, 95.2%, 99.1%), so the correlation between the states of a walk does not bias q. One split can be far from it (71.7% … 98.3% at 90%): with 30 sources per half, a single split is a noisy estimate, hence the 200 splits.
- **With the bound, q is almost 1** (1.008 … 1.033): the bound already covers nearly everything. With the simulation, q is 1.05 … 1.10, because q has to cover its tails (−10%).
- **The coverage level was not fixed in advance.** It is a choice about the cost of a violation (an out-of-memory crash), not about the data. 99% costs 1.7% more memory than 95% (q 1.033 vs 1.016).
- **The guarantee holds for random-walk states.** The agent's states are drawn by its policy, not at random; the coverage on the agent's programs has to be measured after training (section 4.9).

### 4.8 Problems found in the compiler and the benchmarks

**Bootstrap placement (fixed, `015d20ae`).** The level DAG (`src/fheco/ckks/level_dag.cpp`) counted only ciphertext × ciphertext products as consuming a level, not the explicit `rescale`s that the scale manager inserts after each linear layer, nor `mod_switch`es. On ResNet-20 it saw 9 levels where the program spends 19 (10 rescales + 9 products), and placed 2 bootstraps instead of 5: the ciphertext reached level −9 and the first bootstrap failed. The generated code discarded the bootstrap's error, so the program crashed later on a nil ciphertext. Now:

- `rescale` costs 1 level, except right after a product that has already rescaled (as both generators do), and `mod_switch` costs 1;
- a rescale may land on level 0, so the bootstrap starts from the rescaled ciphertext at level 0, as Lattigo's bootstrapping expects;
- the generated code stops with the error of a failed bootstrap.

ResNet-20 now has 5 bootstraps and no level below 0. Programs without bootstrapping export byte-for-byte identically.

**The ResNets compute invalid values (open, waiting for the benchmark's author).** All ResNet runs end with `max_abs_error: NaN`, and ResNet-20's decrypted output is around 10³⁰. The network diverges even without encryption: the "relu" activation is actually x², every convolution weight is 0.05 (a 3×3 convolution over 8 channels multiplies values by about 3.6), and nothing normalizes the values. Following the order of magnitude layer by layer: 0.5 → 160 → 10¹² → 10⁵² → 10²¹³ → infinity. The plain reference reaches infinity (hence NaN), and the encrypted values leave [−1, 1], the only range where bootstrapping is valid (its modular reduction is approximated by a sine wave, accurate only near 0), so the bootstraps return garbage.

Orion's ResNets differ on exactly these points: CIFAR-10 / ImageNet sizes, ReLU as a composite polynomial of degrees 15, 15, 27 (or SiLU of degree 127), trained weights with BatchNorm, and `net.fit()`, which measures each layer's range and inserts scale-down multiplications so that every activation and bootstrap input stays in [−1, 1]. Matching Orion means adding those, which changes the programs (more depth, more bootstraps) and therefore the memory, to be re-measured.

**AlexNet (set aside).** The Go compiler itself crashed on the generated program ("internal compiler error: assertion failed"), probably an internal limit of the compiler on a file of this size. AlexNet is predicted at 1.1 TB live (801 GB of weight plaintexts), more than any node (the largest have 987 GB), so it could not run even if it built.

---

**Every RL program read its inputs from shared, overwritten ciphertexts (fixed, uncommitted).** A walk state (`benchmarks_33_s40`) failed at its bootstrap: "initial Q/Scale = 0". Printing the level of every term showed that an input ciphertext was already at level 2 when the program first used it. The cause is in the compiler's front end for vectorized expressions (`compiler.cpp`, and the copy in `compiler_mine.cpp`): `Ciphertext cipher(label)` registers the input, and the next line, `func->init_input(cipher, label)`, registered it a second time. Every input therefore had two input terms with the same label. The program used one and the other was dead, but the Lattigo and HEonGPU generators still declared a variable for it, bound to the **same** ciphertext (`c127 := encryptedInputs["c55"]` and `c128 := encryptedInputs["c55"]`). Having no use, the dead variable was a free buffer for the buffer reuse, so later operations wrote their results into it in place, i.e. into a live input. Every RL program checked had such pairs (6 to 140 per program). Effects:

- **Wrong results**: the corrupted inputs change the values computed (it went unnoticed because the RL programs' outputs are not checked), and here a level too low for the planned bootstrap.
- **Memory**: the programs allocated fewer ciphertexts than the program they describe. The new predictions differ by −2.1% … +3.3% (bound: median +0.6%, at most +2.8%, almost all on programs under 100 MB); the measured peaks change too. **The RL measurements of section 4.5 (benchmarks, training sample, walks) were taken on these programs and must be redone before calibrating q.** The networks are not affected: only `veclang_runner` calls `format_vectorized_code`, where the bug was.

The fix removes the second registration. With it, `benchmarks_33_s40` has one variable per input, and its bootstrap gets a ciphertext at level 1 with scale 2⁴⁰.

### 4.9 Decisions before wiring the estimator into training

**Which number the budget check uses: the bound, with a margin.** The agent needs one number per state: "does this program fit in the RAM budget?". On the 212 RL programs, the bound was never more than 1.2% under the measurement and was about 6% over it on a typical program. The simulation was up to 10% under; to be as safe it needs a factor of about 1.1, so it ends up about 10% over. The simulation cannot do better: where the GC cycles fall changes from run to run (up to 16–22% on small programs), and a single prediction cannot follow that. The bound does not depend on where the cycles fall. The simulation stays as a diagnostic: it explains the measurement cycle by cycle, and it gives the accuracy table of the paper. The rule is fixed before the calibration data is seen: the one whose margin-corrected value has the smaller median overestimate on the calibration split wins, at the same coverage.

**What needs calibration: one number.** The estimator has no fitted parameter: object sizes come from the cost profiler, and the GC rules come from the Go runtime. Only the margin `q` is calibrated (section 4.7). It covers what the model leaves out: machine speed (the 2-minute timer), memory outside the Go heap, and the remaining run-to-run variation.

**The calibration set.** The margin's guarantee holds for states drawn like the calibration states, so these must look like the states the check is applied to:

- starting expressions (training set and CHEHAB benchmarks) and their rewritten states (random walks, and the agent's states once it exists), which carry the rotations;
- the networks, if the agent optimizes them. There are few of them, and they are expensive (a ResNet run takes 30 minutes and 90–230 GB), so they are reported separately and do not set `q` on their own.

The whole training set is not needed and cannot be measured (41,233 expressions × 3 runs). The guarantee depends on the number of calibration programs, not on the size of the dataset: with n programs, the coverage is between 1−α and 1−α+1/(n+1). A few hundred are enough. Two rules matter more than size: (1) a held-out test split, on which the coverage is reported; (2) splits by source expression, because the rewrites of one source are correlated.

**One `q` for all sizes, no size classes.** With the simulation, one `q` would be set by the small programs, whose peak varies most from run to run, and would be far too loose for large ones. With the bound this mostly disappears: the bound already covers the variation due to where the GC cycles fall, so `q` only covers what is left (on the 212 programs, the bound's worst miss is 1.2%, so `q` ≈ 1.0–1.02). The bound is looser on small programs (+10–30%) than on large ones (+1–6%); that comes from the bound itself, not from `q`, and reflects that a small program's peak really varies more. Splitting into size classes is therefore not needed, and is not planned.

**Wiring into the environment (Stage 0): run the compiler itself.** A prediction takes 0.3–4 ms (16–351 terms), but it needs the exported program: the terms after CSE and constant folding, their levels, which objects are reused, and the rotation keys. The plan was to rebuild that program in Python. Timing the pipeline changed the plan: per state, the C++ compiler (`veclang_runner`) takes about 0.12 s (0.006–4.5 s on the walked states), while the Python generator in front of it took 4.7 s, almost all of it Python start-up and the import of torch, to write three small files. The environment already runs in Python with torch loaded, so it can write those files itself and call the compiler. This gives the exact program the measurements are made on, by construction; a Python re-implementation of the compiler's passes would be a second implementation to keep in agreement with the first.

- `veclang_runner/generator.py` now exposes `write_compiler_inputs(expression, folder)`. It sorts the inputs: they came from a Python `set`, whose order changes with the hash seed of each process, so one expression could compile to programs with different input orders.
- `fhe_rl/compiled_memory.py`: `CompiledMemoryEstimator`, with the interface of the old `MemoryEstimator` (`estimate(expression) -> MB`). It writes the files into a private directory (environments run in parallel), runs `veclang_runner` with the export, and returns the bound (or the simulation) times the margin `q` (1.0 until calibrated). Results are cached per expression. A state that does not compile raises `CompileError`.
- Check: on the 30 walked states compiled locally, the program it builds matches the one measured (same parameters, rotation keys, operation counts and live peak) in 30 of 30.
- The measurement script writes the compiler inputs with the same function, so measured and estimated programs are built the same way.

The environment calls the estimate once per step with the memory constraint methods (`nato_sc`, Lagrangian); only `noise_masking` estimates every candidate action. It still uses the old `MemoryEstimator` (`env_unified.py`, `constraint_metric == "mem"`): switching is one line, done once the estimator is validated on the walked states and the margin is calibrated. Two points to settle then: (1) the environment's `_estimate` returns the previous value when the estimator raises, so a state that does not compile would silently get the previous state's memory; (2) every parameter set the agent can reach needs a cost table (profiled on the cluster).

**The environment bug is fixed.** pytrs's matcher (`rewrite_rule.py`) and the environment's fast copy of it (`env_unified.py`, `_find_matches`) no longer look inside the step of a rotation `(<< x k)`. On the 8 test walks: 273 matches were inside a rotation step before, 0 after, and the fast matcher still returns the same matches as pytrs (41,800 matches compared).

**HEonGPU.** The compiler already has a HEonGPU generator (`gen_func_heongpu.cpp`), which writes the same program export and makes the program report `peak_gpu_memory_(MB)`: the peak usage of HEonGPU's memory pool, sampled every 100 µs. `veclang_runner` now takes backend 2 (HEonGPU, CKKS), and `scripts/measure_expression_gpu_memory.py` compiles expressions to HEonGPU, builds them with CMake/nvcc (the build of `run_morl_heongpu_ckks_benchmarks.py`) and records the peak GPU memory over 3 runs, with the structure of each program. There is no HEonGPU model yet, on purpose: as for Lattigo, the model is designed from measurements. What should carry over: layer 2 (liveness) depends only on the program. Layer 1 needs HEonGPU's sizes (key formats, temporaries of each operation). Layer 3 has no garbage collector: memory freed goes back to the pool at once, so the first hypothesis is "peak = live peak + keys + the pool's rounding", checked on the measurements.

## 5. Affected files

New:

- `RL/fhe_rl/program_memory.py`: the new estimator (sizes, liveness, cost table, allocation trace, GC simulation, CLI).
- `RL/fhe_rl/memory_costs/*.jsonl`: measured cost tables for 4 parameter sets: N = 2⁹ with Q = 2 and Q = 7, N = 2¹³ conjugate-invariant, N = 2¹⁴.
- `benchmarks/memory_costs/main.go`, `go.mod`, `go.sum`: the cost profiler. `go.mod` was force-added because `.gitignore` excludes `*.mod`, a rule meant for Fortran. This is also why `lattigo_backend/go.mod` is missing from the repo.
- `src/fheco/code_gen/program_export.hpp/.cpp`: the program export.
- `scripts/export_nn_programs.sbatch`, `scripts/measure_lattigo_memory.sbatch`: cluster jobs.

Modified:

- `src/fheco/code_gen/gen_func_lattigo.cpp`: export hooks, term markers, harness (`BinarySize`, the sampler stops after the circuit), weight encoding and plain reference split into small functions, bootstrap error checked.
- `src/fheco/code_gen/constants_lattigo.hpp`: `ringqp` imported in the bootstrapping header.
- `src/fheco/code_gen/gen_func_heongpu.cpp`: export hooks. Its harness needed no change, because the reported GPU peak comes from the GPU pool and the reference lives in CPU memory.
- `src/fheco/code_gen/CMakeLists.txt`, `benchmarks/dnn_tensor/dnn_tensor_benchmarks.cpp` (`--export-program`).
- `src/fheco/ckks/level_dag.cpp`: the bootstrap solver lookup fix, and the level count of rescales and mod_switches.
- `RL/fhe_rl/memory_costs/lattigo_logn16_q11_p3_standard.jsonl`: the cost table of the ResNet parameters, with the bootstrapper's structure.
- `RL/fhe_rl/__main__.py`, `run.py`, `unified_bisection.py`, `preoptimize_dataset.py`, `scripts/run_benchmarks_unified.py`: the peak-RAM constraint by default.

Unchanged and still in use: `RL/fhe_rl/memory.py`, `RL/pytrs/ckks_memory_estimator.py`, `RL/fhe_rl/packing.py`, `RL/fhe_rl/memory_calib.json`.

Validation scripts (scratch, not in the repo yet): phase instrumentation, probes, allocation trace per term. They will be added if the paper reports these checks.

---

## 6. Progress

- [x] Peak-RAM constraint by default in the unified system.
- [x] Analysis of the previous estimator and the decision to redesign it.
- [x] Program export from the compiler (Lattigo and HEonGPU).
- [x] Export of all 13 networks for both backends. The ResNets and AlexNet needed the bootstrap solver fix. AlexNet needs 52 GB of RAM to compile.
- [x] Exact object sizes, validated against measurement.
- [x] Buffer liveness, validated inside the circuit with probes.
- [x] Benchmark harness cleanup (key serialization, plain reference).
- [x] Cost profiler and cost tables for 4 parameter sets.
- [x] GC simulation, validated on 5 networks (+0.1% to +1.3%, cryptonets −3 MB).
- [x] Build time of large generated programs (split functions): lenet 6 min instead of > 5½ h.
- [x] Lenet: −2.8% (predicted before measurement).
- [x] Bootstrapping in the estimator: levels, the new ciphertext of each call, the bootstrapper's keys and matrices by formula (−0.01% and −0.88%).
- [x] Bootstrap placement fix in the compiler.
- [x] ResNet-20 and ResNet-34: −5.1% and −5.4%.
- [x] ResNet-50: +16.5% explained by Go's 2-minute forced cleanup (`gctrace`); simulated with profiled step durations: −1.6%.
- [ ] The ResNets' invalid values: waiting for the benchmark's author (x² activations, constant weights, no range scaling).

## 7. What remains, in order

1. **The sawtooth phase (about −5% on the ResNets):** find which early cleanups the simulation misses, or bound the peak independently of the phase; otherwise leave it to the conformal margin.
2. **The ResNet benchmarks:** depending on the author's answer, make them Orion-like (real activations, range scaling) or normalize the weights, then re-measure.
3. **AlexNet:** set aside (does not fit on any node; the Go compiler crashes on its program).
4. **HEonGPU.** Its memory pool (RMM) is deterministic, so live accounting plus the pool's behaviour should suffice, without a GC simulation. This needs a GPU node, a cost profile of HEonGPU objects, and validation on the same networks.
5. **Python port of the program construction (Stage 0).** The RL agent works on s-expressions and cannot call the compiler at every step. The estimator therefore needs the program (operations, buffers, constants, levels) built in Python from the expression: a port of the compiler's lowering and buffer allocator. It is checked against the real export on the training expressions and rewrites; that is the fidelity check.
6. **The data for calibration and testing:**
   - the training expressions, the agent's rewrites and the rotation programs, pooled and split by source expression into fit / calibration / test sets, so that rewrites of one expression never end up on both sides;
   - the neural networks as a separate held-out test;
   - the RL test benchmarks as a further test set.

   Each program is compiled, exported and measured several times.
7. **Conformal margin:** from the calibration set, a margin that guarantees a chosen coverage, for example 90% of programs below the predicted bound. Metrics on the test sets:
   - median and p90 error, and bias;
   - coverage;
   - how often a program predicted under budget actually exceeds it;
   - ranking quality on rewrite pairs (Kendall τ).
8. **Budgets:** chosen from the distribution of validated predictions, so that they actually bind. Under the previous estimator, none of the training set exceeded them.
9. **Replace `MemoryEstimator` in the environments,** then train.

## 8. Open questions and risks

- **Small-heap error** (cryptonets −3 MB). It is irrelevant for budgets of hundreds of MB, but the test sets must report it.
- **Build time of large generated Go programs.** Solved by splitting the large functions (lenet 352 s, ResNets 94–279 s). AlexNet's program still crashes the Go compiler.
- **Machine speed.** The 2-minute forced cleanup ties long programs' peaks to how fast the machine runs each step. The step durations come from one profiling node (ResNet-50 −1.6% with them).
- **The parameters of the small networks** (N = 512) are insecure, and mlp's differ from Orion's. They were kept as they are, by decision.
- **Go version.** The GC rule was read from the Go version installed locally (1.26). The cluster runs 1.25.4, whose pacer constants are the same.
- **Training-set parameters.** The RL training expressions use the compiler's default parameters (N = 16384 / 32768), which need their own cost tables. These are measured the same way, with one profiler run per parameter set.

## 9. References used for the design

- Lattigo v5.0.7 source: `core/rlwe` (keys, evaluator buffers, `Resize`), `schemes/ckks` (encoder, `SingleFloat64ToFixedPointCRT`), `he/hefloat/bootstrapping` (parameters, keys).
- Go runtime: `runtime/mgcpacer.go` (heap goal, trigger bounds), `runtime/proc.go` (`forcegcperiod`, the 2-minute forced cleanup), the GC guide (go.dev/doc/gc-guide), the GC pacer redesign proposal (design 44167).
- Albert, Genaim, Gómez-Zamalloa, *Parametric inference of memory requirements for garbage collected languages* (ISMM 2010). Peak heap of GC'd programs, under "free when dead" versus "collect when full"; our model sits between the two, with Go's concrete rule.
- Gao et al., *Estimating GPU Memory Consumption of Deep Learning Models* (DNNMem, ESEC/FSE 2020), and xMem (arXiv 2510.21048): computation graph → allocation events → allocator simulation. The critique in arXiv 2602.17817 notes that DNNMem's validation is narrow and its code unavailable.
- KeyMemRT (arXiv 2601.18445): liveness-based memory management in FHE; keys dominate memory; no validation of predicted against measured peak.
- FHE-Agent (arXiv 2511.18653): an approximate per-layer memory cost in Orion, without keys and without validation.
- Orion (Ebel, Garimella, Reagen, ASPLOS 2025, arXiv 2311.03470): its ResNets, activations (composite ReLU 15/15/27, SiLU 127), range estimation (`net.fit()`, inputs of bootstraps and activations in [−1, 1]) and bootstrap counts (37 for ResNet-20 with ReLU).
- Go GC guide (go.dev/doc/gc-guide): the documented heap goal, live + (live + GC roots) × GOGC/100; the pacer design document (golang/proposal, design 44167): the trigger is chosen from measured allocation and marking rates, bounded between 0.6 and 0.95 of the distance to the goal.
