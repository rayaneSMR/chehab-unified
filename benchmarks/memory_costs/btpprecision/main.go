// btpprecision: the time and the precision of Lattigo's bootstrap under several settings of its modular
// reduction (EvalMod), of its refinement and of the number of slots it bootstraps, for the parameters of
// a chehab-program/1 export. It tells whether a cheaper bootstrap (less precise, or of a ciphertext that
// holds fewer values) saves enough time to be worth choosing per placement. The slots variants take the
// layout a program has (the values, then zeros) and bootstrap it with Evaluate, which keeps the count.
//
//	cd benchmarks/memory_costs && go build -o btpprecision ./btpprecision
//	./btpprecision <export.json> [samples] [variant ...] > btp_precision.tsv
//
// Every variant keeps the program's own chain (params), so all return the ciphertext to the same level;
// they differ in the primes the bootstrap adds above it (boot_levels, log_qp) and in its time. The input
// is at level 1 with values uniform in [-1, 1]; the precision is -log2 of the error against them, real
// part, over all slots (Lattigo's GetPrecisionStats): min (worst slot), mean and median.
//
// Output: one row per variant: variant, the settings, depth of CoeffsToSlots/EvalMod/SlotsToCoeffs,
// boot_levels, log_qp, then ms (median) min_ms max_ms, and the precisions of the last sample.
package main

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"strconv"
	"time"

	"github.com/tuneinsight/lattigo/v5/core/rlwe"
	"github.com/tuneinsight/lattigo/v5/he/hefloat"
	"github.com/tuneinsight/lattigo/v5/he/hefloat/bootstrapping"
	"github.com/tuneinsight/lattigo/v5/ring"
	"github.com/tuneinsight/lattigo/v5/utils"
)

type export struct {
	Params struct {
		LogN     int   `json:"log_n"`
		LogQ     []int `json:"log_q"`
		LogP     []int `json:"log_p"`
		LogPBoot []int `json:"log_p_boot"`
		LogScale int   `json:"log_scale"`
		LogSlots int   `json:"log_slots"`
	} `json:"params"`
}

const hammingWeight = 192 // the generated program's secret

// variant: the settings that differ from Lattigo's defaults (Mod1Degree 30, DoubleAngle 3, K 16,
// LogMessageRatio 8, EvalModLogScale 60, one iteration). No degree below 30: Lattigo's discrete cosine
// needs at least 2(K - 1) = 30 with K 16, and a smaller K raises the bootstrap's failure probability.
type variant struct {
	name       string
	degree     int       // Mod1Degree
	double     int       // DoubleAngle
	ratio      int       // LogMessageRatio
	evalScale  int       // EvalModLogScale
	iterations []float64 // IterationsParameters.BootstrappingPrecision; nil: one iteration
	logSlots   int       // slots bootstrapped (the input's own); 0: the program's
}

var variants = []variant{
	{name: "default", degree: 30, double: 3, ratio: 8, evalScale: 60},
	{name: "deg62", degree: 62, double: 3, ratio: 8, evalScale: 60},
	{name: "angle2", degree: 30, double: 2, ratio: 8, evalScale: 60},
	{name: "angle4", degree: 30, double: 4, ratio: 8, evalScale: 60},
	{name: "ratio6", degree: 30, double: 3, ratio: 6, evalScale: 60},
	{name: "ratio10", degree: 30, double: 3, ratio: 10, evalScale: 60},
	{name: "scale50", degree: 30, double: 3, ratio: 8, evalScale: 50},
	{name: "meta2", degree: 30, double: 3, ratio: 8, evalScale: 60, iterations: []float64{25, 25}},
	// Fewer slots: the input holds 2^s values followed by zeros; Lattigo's bootstrap first folds the slots
	// (a trace), which turns that layout into the sparse one, so only the slot count changes.
	{name: "slots14", degree: 30, double: 3, ratio: 8, evalScale: 60, logSlots: 14},
	{name: "slots13", degree: 30, double: 3, ratio: 8, evalScale: 60, logSlots: 13},
	{name: "slots12", degree: 30, double: 3, ratio: 8, evalScale: 60, logSlots: 12},
	{name: "slots11", degree: 30, double: 3, ratio: 8, evalScale: 60, logSlots: 11},
	{name: "slots9", degree: 30, double: 3, ratio: 8, evalScale: 60, logSlots: 9},
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: btpprecision <export.json> [samples] [variant ...]")
		os.Exit(2)
	}
	data, err := os.ReadFile(os.Args[1])
	check(err)
	var e export
	check(json.Unmarshal(data, &e))
	samples := 5
	if len(os.Args) > 2 {
		samples, err = strconv.Atoi(os.Args[2])
		check(err)
	}
	chosen := variants
	if len(os.Args) > 3 {
		chosen = nil
		for _, name := range os.Args[3:] {
			for _, v := range variants {
				if v.name == name {
					chosen = append(chosen, v)
				}
			}
		}
	}
	p := e.Params
	if len(p.LogPBoot) == 0 {
		fmt.Fprintln(os.Stderr, "the export has no bootstrapping primes (log_p_boot)")
		os.Exit(2)
	}
	params, err := hefloat.NewParametersFromLiteral(hefloat.ParametersLiteral{
		LogN: p.LogN, LogQ: p.LogQ, LogP: p.LogP, LogDefaultScale: p.LogScale,
		RingType: ring.Standard, Xs: ring.Ternary{H: hammingWeight},
	})
	check(err)
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	encoder := hefloat.NewEncoder(params)
	enc := rlwe.NewEncryptor(params, sk)
	dec := rlwe.NewDecryptor(params, sk)

	logSlots := params.LogMaxSlots()
	if p.LogSlots > 0 {
		logSlots = p.LogSlots
	}
	rng := rand.New(rand.NewSource(1))
	all := make([]float64, 1<<logSlots)
	for i := range all {
		all[i] = 2*rng.Float64() - 1
	}

	fmt.Println("variant\tlog_slots\tmod1_degree\tdouble_angle\tlog_message_ratio\teval_mod_log_scale\titerations" +
		"\tdepth_cts\tdepth_evalmod\tdepth_stc\tboot_levels\tlog_qp\tms\tmin_ms\tmax_ms\tsamples" +
		"\tmin_prec\tmean_prec\tmedian_prec")
	for _, v := range chosen {
		slots := logSlots
		if v.logSlots > 0 {
			slots = v.logSlots
		}
		values := all[:1<<slots]
		// The fold multiplies the message by the number of blocks it sums, so the ratio q0 / |m| grows by
		// as many bits, up to 8 (the rule of Lattigo's own tests, evaluator_test.go).
		ratio := v.ratio + min(max(logSlots-slots, 0), 8)
		lit := bootstrapping.ParametersLiteral{LogN: utils.Pointy(params.LogN()), LogP: p.LogPBoot,
			Xs: ring.Ternary{H: hammingWeight}, LogSlots: utils.Pointy(slots),
			Mod1Degree: utils.Pointy(v.degree), DoubleAngle: utils.Pointy(v.double),
			LogMessageRatio: utils.Pointy(ratio), EvalModLogScale: utils.Pointy(v.evalScale)}
		iterations := 1
		if v.iterations != nil {
			lit.IterationsParameters = &bootstrapping.IterationsParameters{BootstrappingPrecision: v.iterations,
				ReservedPrimeBitSize: 28}
			iterations = len(v.iterations)
		}
		btp, err := bootstrapping.NewParametersFromLiteral(params, lit)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", v.name, err)
			continue
		}
		keys, _, err := btp.GenEvaluationKeys(sk)
		check(err)
		bootstrapper, err := bootstrapping.NewEvaluator(btp, keys)
		if err != nil { // a setting Lattigo refuses: reported, the other variants still run
			fmt.Fprintf(os.Stderr, "%s: %v\n", v.name, err)
			keys = nil
			runtime.GC()
			continue
		}

		// Encoded on all the slots, zeros after the values, then marked as holding 2^slots: the layout
		// the program has, read as the sparse one by the bootstrap's trace.
		padded := make([]float64, 1<<logSlots)
		copy(padded, values)
		pt := hefloat.NewPlaintext(params, 1)
		pt.LogDimensions.Cols = logSlots
		check(encoder.Encode(padded, pt))
		in, err := enc.EncryptNew(pt)
		check(err)
		in.LogDimensions.Cols = slots
		gap := rlwe.NewScale(float64(int(1) << (logSlots - slots)))
		var times []float64
		var out *rlwe.Ciphertext
		for s := 0; s < samples; s++ {
			start := time.Now()
			out, err = bootstrapper.Evaluate(in.CopyNew()) // not Bootstrap: it packs a sparse input as a full one
			times = append(times, float64(time.Since(start).Nanoseconds())/1e6)
			check(err)
		}
		// The trace sums the 2^(logSlots-slots) blocks and Lattigo divides by their number, made for a sparse
		// input that repeats in every block; ours is in one block, so the result is the values / gap:
		// its scale is divided by gap (metadata only).
		out.Scale = out.Scale.Div(gap)
		if out.Level() != params.MaxLevel() {
			panic(fmt.Sprintf("%s: bootstrap returned level %d, not %d", v.name, out.Level(), params.MaxLevel()))
		}
		stats := hefloat.GetPrecisionStats(params, encoder, dec, values, out, 0, false)
		sort.Float64s(times)
		n := len(times)
		minPrec, _ := stats.MinPrecision.Real.Float64()
		meanPrec, _ := stats.MeanPrecision.Real.Float64()
		medianPrec, _ := stats.MedianPrecision.Real.Float64()
		fmt.Printf("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.1f\t%.1f\t%.1f\t%.1f\t%d\t%.2f\t%.2f\t%.2f\n",
			v.name, slots, v.degree, v.double, ratio, v.evalScale, iterations,
			btp.DepthCoeffsToSlots(), btp.DepthEvalMod(), btp.DepthSlotsToCoeffs(),
			btp.BootstrappingParameters.MaxLevel()-params.MaxLevel(), btp.BootstrappingParameters.LogQP(),
			times[n/2], times[0], times[n-1], n, minPrec, meanPrec, medianPrec)
		bootstrapper, keys = nil, nil
		runtime.GC()
	}
}
