// oplatency: the latency of each Lattigo operation at each level, for the parameters of a
// chehab-program/1 export, with the calls the generated programs make (gen_func_lattigo.cpp).
// It is the cost table of the joint placement of bootstraps and rescales.
//
//	cd benchmarks/memory_costs && go build -o oplatency ./oplatency
//	./oplatency <export.json> [samples] [bootstrap_samples] > latency.tsv
//
// Output: one row per operation and level, "op level ms min_ms max_ms samples", where level is that
// of the operands and ms is the median. Levels are visited round by round, so a slow change of the
// machine's speed reaches every level alike. bootstrap_samples = 0 leaves the bootstrap out.
package main

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"strconv"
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
		LogN     int   `json:"log_n"`
		LogQ     []int `json:"log_q"`
		LogP     []int `json:"log_p"`
		LogPBoot []int `json:"log_p_boot"`
		LogScale int   `json:"log_scale"`
		LogSlots int   `json:"log_slots"`
	} `json:"params"`
}

const hammingWeight = 192 // the generated program's secret

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func count(i, otherwise int) int {
	if len(os.Args) <= i {
		return otherwise
	}
	n, err := strconv.Atoi(os.Args[i])
	check(err)
	return n
}

type operation struct {
	name  string
	level int
	run   func() error
	times []float64
}

func (o *operation) sample() {
	start := time.Now()
	err := o.run()
	o.times = append(o.times, float64(time.Since(start).Nanoseconds())/1e6)
	check(err)
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: oplatency <export.json> [samples] [bootstrap_samples]")
		os.Exit(2)
	}
	data, err := os.ReadFile(os.Args[1])
	check(err)
	var e export
	check(json.Unmarshal(data, &e))
	samples, bootSamples := count(2, 31), count(3, 5)
	p := e.Params

	params, err := hefloat.NewParametersFromLiteral(hefloat.ParametersLiteral{
		LogN: p.LogN, LogQ: p.LogQ, LogP: p.LogP, LogDefaultScale: p.LogScale,
		RingType: ring.Standard, Xs: ring.Ternary{H: hammingWeight},
	})
	check(err)
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	rotation := params.GaloisElement(1)
	evk := rlwe.NewMemEvaluationKeySet(kgen.GenRelinearizationKeyNew(sk), kgen.GenGaloisKeyNew(rotation, sk))
	eval := hefloat.NewEvaluator(params, evk)
	encoder := hefloat.NewEncoder(params)
	enc := rlwe.NewEncryptor(params, sk)

	values := make([]float64, params.MaxSlots())
	for i := range values {
		values[i] = float64(i%17+1) / 17.0
	}
	// Weights have no period, unlike values: a periodic vector encodes to mostly zero coefficients, which are
	// faster to convert.
	weights := make([]float64, params.MaxSlots())
	random := rand.New(rand.NewSource(1))
	for i := range weights {
		weights[i] = 2*random.Float64() - 1
	}
	encrypt := func(level int) (*rlwe.Plaintext, *rlwe.Ciphertext) {
		pt := hefloat.NewPlaintext(params, level)
		check(encoder.Encode(values, pt))
		ct, err := enc.EncryptNew(pt)
		check(err)
		return pt, ct
	}

	var operations []*operation
	add := func(name string, level int, run func() error) {
		operations = append(operations, &operation{name: name, level: level, run: run})
	}
	digits := make([]ringqp.Poly, params.BaseRNSDecompositionVectorSize(params.MaxLevelQ(), 0))
	for i := range digits {
		digits[i] = params.RingQP().NewPoly()
	}
	for level := 0; level <= params.MaxLevel(); level++ {
		pt, a := encrypt(level)
		_, b := encrypt(level)
		sum := hefloat.NewCiphertext(params, 1, level)
		scaled := hefloat.NewCiphertext(params, 1, level) // a ct-pt product, at the scale squared
		check(eval.Mul(a, pt, scaled))
		rotated := hefloat.NewCiphertext(params, 1, level)

		add("add", level, func() error { return eval.Add(a, b, sum) })
		add("mul_plain", level, func() error { return eval.Mul(a, pt, scaled) })
		// A weight encoded just before its product (fhe_rl.weight_plan), into a buffer that is reused.
		encoded := hefloat.NewPlaintext(params, level)
		add("encode", level, func() error { return encoder.Encode(weights, encoded) })
		add("rotate", level, func() error { return eval.Rotate(a, 1, rotated) })
		// A hoisted group of rotations decomposes its source once, then applies each rotation.
		add("decompose", level, func() error {
			eval.DecomposeNTT(level, params.MaxLevelP(), params.PCount(), a.Value[1], a.IsNTT, digits)
			return nil
		})
		hoisted := operations[len(operations)-1].run
		add("rotate_hoisted", level, func() error {
			return eval.AutomorphismHoisted(level, a, digits, rotation, rotated)
		})
		check(hoisted())
		if level == 0 {
			continue // a product or a rescale needs a prime to drop
		}
		product := hefloat.NewCiphertext(params, 1, level)
		square := hefloat.NewCiphertext(params, 1, level)
		rescaled := hefloat.NewCiphertext(params, 1, level)
		add("mul", level, func() error { return eval.MulRelin(a, b, product) })
		add("square", level, func() error { return eval.MulRelin(a, a, square) })
		add("rescale", level, func() error { return eval.Rescale(scaled, rescaled) })
	}
	// The first round fills caches and pools; it is not kept.
	for round := 0; round <= samples; round++ {
		for _, o := range operations {
			o.sample()
			if round == 0 {
				o.times = nil
			}
		}
	}

	if len(p.LogPBoot) > 0 && bootSamples > 0 {
		lit := bootstrapping.ParametersLiteral{LogN: utils.Pointy(params.LogN()), LogP: p.LogPBoot,
			Xs: ring.Ternary{H: hammingWeight}, LogSlots: utils.Pointy(params.LogMaxSlots())}
		if p.LogSlots > 0 {
			lit.LogSlots = utils.Pointy(p.LogSlots)
		}
		btp, err := bootstrapping.NewParametersFromLiteral(params, lit)
		check(err)
		keys, _, err := btp.GenEvaluationKeys(sk)
		check(err)
		bootstrapper, err := bootstrapping.NewEvaluator(btp, keys)
		check(err)
		var boots []*operation
		for level := 1; level <= params.MaxLevel(); level++ {
			_, a := encrypt(level)
			boots = append(boots, &operation{name: "bootstrap", level: level, run: func() error {
				out, err := bootstrapper.Bootstrap(a.CopyNew())
				if err == nil && out.Level() != params.MaxLevel() {
					err = fmt.Errorf("bootstrap returned level %d, not %d", out.Level(), params.MaxLevel())
				}
				return err
			}})
		}
		for round := 0; round < bootSamples; round++ {
			for _, o := range boots {
				o.sample()
			}
		}
		operations = append(operations, boots...)
	}

	sort.SliceStable(operations, func(i, j int) bool { return operations[i].name < operations[j].name })
	fmt.Println("op\tlevel\tms\tmin_ms\tmax_ms\tsamples")
	for _, o := range operations {
		sort.Float64s(o.times)
		n := len(o.times)
		fmt.Printf("%s\t%d\t%.4f\t%.4f\t%.4f\t%d\n", o.name, o.level, o.times[n/2], o.times[0], o.times[n-1], n)
	}
}
