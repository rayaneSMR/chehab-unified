// Cost profiler: for the CKKS parameters of a chehab-program/1 export, measures what each
// kind of object costs in Lattigo v5.0.7: bytes allocated while creating it (TotalAlloc) and
// bytes still live once created (HeapAlloc after a forced GC). Forcing GCs is fine here: this
// is a measurement tool, not a benchmark.
//
// Its output (one JSON line per step) is the cost table read by
// RL/fhe_rl/program_memory.py (CostTable.from_profile), one file per parameter set:
//
//	cd benchmarks/memory_costs && go build -o costprof .
//	./costprof <export.json> [hamming_weight] > <parameter set>.jsonl
//
// The hamming weight is the one of the benchmark (192 by default, 8192 for mlp and lola).
// Every object is kept alive until the end (runtime.KeepAlive): Go frees an object after its
// last use, which would otherwise be subtracted from the step that follows it.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"runtime/metrics"
	"strconv"
	"strings"
	"time"

	"github.com/tuneinsight/lattigo/v5/core/rlwe"
	"github.com/tuneinsight/lattigo/v5/he/hefloat"
	"github.com/tuneinsight/lattigo/v5/he/hefloat/bootstrapping"
	"github.com/tuneinsight/lattigo/v5/ring"
	"github.com/tuneinsight/lattigo/v5/ring/ringqp"
	"github.com/tuneinsight/lattigo/v5/utils"
)

type export struct {
	Params struct {
		LogN      int    `json:"log_n"`
		LogQ      []int  `json:"log_q"`
		LogP      []int  `json:"log_p"`
		LogPBoot  []int  `json:"log_p_boot"`
		LogScale  int    `json:"log_scale"`
		Bootstrap bool   `json:"bootstrap"`
		RingType  string `json:"ring_type"`
		LogSlots  int    `json:"log_slots"`
	} `json:"params"`
}

var last runtime.MemStats
var lastTime time.Time // end of the previous step

func rss() uint64 {
	data, _ := os.ReadFile("/proc/self/statm")
	f := strings.Fields(string(data))
	v, _ := strconv.ParseUint(f[1], 10, 64)
	return v * uint64(os.Getpagesize())
}

// step reports the bytes allocated since the previous step, the change in live bytes and the
// time the step took (ns, before the forced GC), which the GC simulation needs for Go's
// 2-minute forced collection.
func step(name string, count int) {
	ns := time.Since(lastTime).Nanoseconds()
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("{\"step\": %q, \"count\": %d, \"allocated\": %d, \"live_delta\": %d, \"live\": %d, \"rss\": %d, \"ns\": %d}\n",
		name, count, m.TotalAlloc-last.TotalAlloc, int64(m.HeapAlloc)-int64(last.HeapAlloc), m.HeapAlloc, rss(), ns)
	runtime.ReadMemStats(&last) // exclude ReadMemStats' own allocations from the next step
	lastTime = time.Now()
}

// polys counts ring.Poly rows: "levelQ/levelP" -> number of QP polynomials at those levels.
type polys map[string]int

func (c polys) add(p ringqp.Poly) {
	c[fmt.Sprintf("%d/%d", p.LevelQ(), p.LevelP())]++
}

func (c polys) gadget(g *rlwe.GadgetCiphertext) {
	for _, row := range g.Value {
		for _, v := range row {
			for _, p := range v {
				c.add(p)
			}
		}
	}
}

// structure prints what the bootstrapper's keys and DFT matrices are made of (QP polynomials
// and their levels), so that their size can be computed from the parameters and checked
// against the measured bytes. It runs after the measurements and does not change them.
func structure(btpParams bootstrapping.Parameters, keys *bootstrapping.EvaluationKeys, btp *bootstrapping.Evaluator) {
	bp := btpParams.BootstrappingParameters
	out := map[string]any{
		"step":   "bootstrap_structure",
		"log_n":  bp.LogN(),
		"q":      bp.QCount(),
		"p":      bp.PCount(),
		"slots":  btpParams.LogMaxSlots(),
		"c2s":    nil,
		"s2c":    nil,
		"galois": nil,
	}
	gal := polys{}
	for _, gk := range keys.GaloisKeys {
		gal.gadget(&gk.GadgetCiphertext)
	}
	out["galois"], out["galois_count"] = gal, len(keys.GaloisKeys)
	if keys.RelinearizationKey != nil {
		rlk := polys{}
		rlk.gadget(&keys.RelinearizationKey.GadgetCiphertext)
		out["relin"] = rlk
	}
	for name, evk := range map[string]*rlwe.EvaluationKey{
		"dense_to_sparse": keys.EvkDenseToSparse, "sparse_to_dense": keys.EvkSparseToDense,
		"n1_to_n2": keys.EvkN1ToN2, "n2_to_n1": keys.EvkN2ToN1,
		"real_to_cmplx": keys.EvkRealToCmplx, "cmplx_to_real": keys.EvkCmplxToReal} {
		if evk != nil {
			c := polys{}
			c.gadget(&evk.GadgetCiphertext)
			out[name] = c
		}
	}
	for name, m := range map[string][]hefloat.LinearTransformation{
		"c2s": btp.C2SDFTMatrix.Matrices, "s2c": btp.S2CDFTMatrix.Matrices} {
		c := polys{}
		for _, lt := range m {
			for _, p := range lt.Vec {
				c.add(p)
			}
		}
		out[name] = c
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}

func main() {
	var e export
	raw, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	if err := json.Unmarshal(raw, &e); err != nil {
		panic(err)
	}
	h := 192
	if len(os.Args) > 2 {
		h, _ = strconv.Atoi(os.Args[2])
	}
	p := e.Params

	runtime.GC()
	runtime.ReadMemStats(&last)
	fmt.Printf("{\"step\": \"start\", \"live\": %d, \"rss\": %d}\n", last.HeapAlloc, rss())
	lastTime = time.Now()

	lit := hefloat.ParametersLiteral{LogN: p.LogN, LogQ: p.LogQ, LogP: p.LogP, LogDefaultScale: p.LogScale}
	if p.RingType == "conjugate_invariant" {
		lit.RingType = ring.ConjugateInvariant
	} else if p.Bootstrap {
		lit.RingType = ring.Standard
	}
	if p.Bootstrap || h == 8192 { // same rule as gen_main_go
		lit.Xs = ring.Ternary{H: h}
	}
	params, err := hefloat.NewParametersFromLiteral(lit)
	if err != nil {
		panic(err)
	}
	step("params", 1)

	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	pk := kgen.GenPublicKeyNew(sk)
	step("sk_pk", 1)

	rlk := kgen.GenRelinearizationKeyNew(sk)
	step("relin_key", 1)

	// Two batches of Galois keys: the second batch gives the marginal cost of one key,
	// free of one-off effects inside the key generator.
	const nKeys = 4
	galEls := make([]uint64, 2*nKeys)
	for i := range galEls {
		galEls[i] = params.GaloisElement(1 << i)
	}
	gks := kgen.GenGaloisKeysNew(galEls[:nKeys], sk)
	step("galois_keys_first", nKeys)
	gks = append(gks, kgen.GenGaloisKeysNew(galEls[nKeys:], sk)...)
	step("galois_keys", nKeys)

	encoder := hefloat.NewEncoder(params)
	step("encoder", 1)
	enc := rlwe.NewEncryptor(params, pk)
	dec := rlwe.NewDecryptor(params, sk)
	step("encryptor_decryptor", 1)
	// Two evaluators, with 4 and 8 Galois keys: their difference is the per-key part.
	eval4 := hefloat.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk, gks[:nKeys]...))
	step("evaluator_4keys", 1)
	eval := hefloat.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk, gks...))
	step("evaluator_8keys", 1)
	runtime.KeepAlive(eval4)

	const nConst = 20
	slots := params.MaxSlots()
	pts := make([]*rlwe.Plaintext, nConst)
	for i := range pts {
		pts[i] = hefloat.NewPlaintext(params, params.MaxLevel())
		values := make([]float64, slots)
		for j := range values {
			values[j] = float64((i+j)%17+1) / 17.0
		}
		encoder.Encode(values, pts[i])
	}
	step("weight_plaintexts", nConst)

	// Scalar constants, written as in the generated code (every slot set to the same value),
	// encode to a single non-zero coefficient: only their time is used (their bytes follow the
	// formula).
	scalars := make([]*rlwe.Plaintext, nConst)
	for i := range scalars {
		scalars[i] = hefloat.NewPlaintext(params, params.MaxLevel())
		values := make([]float64, slots)
		for j := range values {
			values[j] = float64(i+1) / 17.0
		}
		encoder.Encode(values, scalars[i])
	}
	step("scalar_plaintexts", nConst)

	cts := make([]*rlwe.Ciphertext, 4)
	for i := range cts {
		pt := hefloat.NewPlaintext(params, params.MaxLevel())
		values := make([]float64, slots)
		for j := range values {
			values[j] = float64(j%17+1) / 17.0
		}
		_ = encoder.Encode(values, pt)
		cts[i], _ = enc.EncryptNew(pt)
	}
	step("input_ciphertexts", len(cts))

	if p.Bootstrap {
		btpLit := bootstrapping.ParametersLiteral{LogN: utils.Pointy(params.LogN()), LogP: p.LogPBoot, Xs: ring.Ternary{H: h}}
		if p.LogSlots > 0 {
			btpLit.LogSlots = utils.Pointy(p.LogSlots)
		} else {
			btpLit.LogSlots = utils.Pointy(params.LogMaxSlots())
		}
		btpParams, err := bootstrapping.NewParametersFromLiteral(params, btpLit)
		if err != nil {
			panic(err)
		}
		step("bootstrap_params", 1)
		btpKeys, _, err := btpParams.GenEvaluationKeys(sk)
		if err != nil {
			panic(err)
		}
		step("bootstrap_keys", 1)
		btp, err := bootstrapping.NewEvaluator(btpParams, btpKeys)
		if err != nil {
			panic(err)
		}
		step("bootstrap_evaluator", 1)
		// Peak inside the call: with GOGC=1 the heap stays within ~1% (plus the 4 MiB minimum
		// runway) of the live bytes, so the largest heap sampled during the call bounds the live
		// peak from above. Only this step runs with GOGC=1; TotalAlloc does not depend on it.
		liveBefore := last.HeapAlloc
		debug.SetGCPercent(1)
		stop, done := make(chan struct{}), make(chan uint64)
		go func() {
			sample := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}}
			var peak uint64
			for {
				select {
				case <-stop:
					done <- peak
					return
				default:
				}
				metrics.Read(sample)
				if v := sample[0].Value.Uint64(); v > peak {
					peak = v
				}
				time.Sleep(100 * time.Microsecond)
			}
		}()
		out, err := btp.Bootstrap(cts[0])
		close(stop)
		peak := <-done
		debug.SetGCPercent(100)
		if err != nil {
			panic(err)
		}
		fmt.Printf("{\"step\": \"bootstrap_call_peak\", \"live_before\": %d, \"peak_heap\": %d, \"peak_above_before\": %d}\n",
			liveBefore, peak, int64(peak)-int64(liveBefore))
		step("bootstrap_call", 1)
		// The call above ran with GOGC=1, which slows it down: time a second call at GOGC=100.
		out2, err := btp.Bootstrap(cts[1])
		if err != nil {
			panic(err)
		}
		step("bootstrap_call_timed", 1)
		runtime.KeepAlive(out2)
		runtime.KeepAlive(out)
		runtime.KeepAlive(btp)
		structure(btpParams, btpKeys, btp)
	}
	runtime.KeepAlive([]any{kgen, eval4, sk, pk, rlk, gks, encoder, enc, dec, eval, pts, scalars, cts})
}
