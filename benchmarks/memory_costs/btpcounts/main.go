// btpcounts: the counts that size Lattigo's bootstrapper for the parameters of a chehab-program/1
// export, read from Lattigo's own bootstrapping parameters, without generating any key or matrix.
//
// The bootstrapper's memory is made of RNS-CKKS objects whose sizes are formulas
// (RL/fhe_rl/unified_memory.py): evaluation keys of 2 * digits * (Q+P) * N words, the plaintext
// vectors of the DFT matrices of (level+1 + P) * N words each, and an evaluator. How many there are,
// and at which modulus, is decided by Lattigo's bootstrapping defaults (depths of the DFTs, number
// of slots, modular-reduction polynomial), so it is asked from Lattigo rather than re-derived:
// what this prints follows the Lattigo version the programs are built with.
//
//	cd benchmarks/memory_costs && go build -o btpcounts ./btpcounts
//	./btpcounts <export.json> [hamming_weight]   # one JSON object on stdout
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"strconv"

	"github.com/tuneinsight/lattigo/v5/he"
	"github.com/tuneinsight/lattigo/v5/he/hefloat"
	"github.com/tuneinsight/lattigo/v5/he/hefloat/bootstrapping"
	"github.com/tuneinsight/lattigo/v5/ring"
	"github.com/tuneinsight/lattigo/v5/utils"
)

type export struct {
	Params struct {
		LogN     int    `json:"log_n"`
		LogQ     []int  `json:"log_q"`
		LogP     []int  `json:"log_p"`
		LogPBoot []int  `json:"log_p_boot"`
		LogScale int    `json:"log_scale"`
		RingType string `json:"ring_type"`
		LogSlots int    `json:"log_slots"`
	} `json:"params"`
}

type matrix struct {
	DFT     string `json:"dft"`     // cts (CoeffsToSlots) or stc (SlotsToCoeffs)
	Level   int    `json:"level"`   // level of its plaintexts: level+1 Q primes, plus all P primes
	Vectors int    `json:"vectors"` // plaintext vectors stored (non-zero diagonals, after baby-step giant-step)
	// Baby-step rotations of its input that the evaluation keeps at once (he.BSGSIndex, rotation 0
	// excluded): GetPreRotatedCiphertextForDiagonalMatrixMultiplication allocates one QP ciphertext
	// (NewElementExtended) per baby step, freed after the matrix.
	BabySteps int `json:"baby_steps"`
	// Giant steps (he.BSGSIndex's index, rotation 0 excluded): MultiplyByDiagMatrixBSGS does one
	// ModDown and one key switch for each.
	GiantSteps int `json:"giant_steps"`
}

// mod1 is what sizes EvalMod (hefloat.Mod1Evaluator): the polynomials it evaluates and the level it
// starts at; their power bases are the ciphertexts it keeps.
type mod1 struct {
	LevelStart  int `json:"level_start"`
	Degree      int `json:"degree"`
	InvDegree   int `json:"inv_degree"`
	DoubleAngle int `json:"double_angle"`
}

type counts struct {
	LogN          int      `json:"log_n"`
	QCount        int      `json:"q_count"`          // primes of the bootstrapping modulus
	PCount        int      `json:"p_count"`          // special primes of the bootstrapping keys
	Digits        int      `json:"digits"`           // RNS decomposition of its keys at the top level
	GaloisKeys    int      `json:"galois_keys"`      // rotation keys, the conjugation key included
	RelinKeys     int      `json:"relin_keys"`       // 1
	RingSwitch    int      `json:"ring_switch_keys"` // full-size keys between the residual and bootstrapping rings
	Encapsulation int      `json:"encapsulation_keys"`
	Matrices      []matrix `json:"matrices"`
	CtsLevelStart int      `json:"cts_level_start"` // CoeffsToSlots outputs (ctReal, ctImag)
	StcLevelStart int      `json:"stc_level_start"` // SlotsToCoeffs output
	ImagPart      bool     `json:"imag_part"`       // CoeffsToSlotsNew allocates ctImag (all slots used)
	Mod1          mod1     `json:"mod1"`
	// Live heap of the DFT matrices' diagonals as Lattigo generates them before encoding them
	// (GenMatrices: big-number complex values), both DFTs. The bootstrapper frees them once encoded,
	// but the process keeps their pages (the RSS of the bootstrapped programs measured grows by both
	// during setup): measured here, there is no formula for it.
	DFTGeneration uint64 `json:"dft_generation_bytes"`
}

func heap() uint64 {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return m.HeapAlloc
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: btpcounts <export.json> [hamming_weight]")
		os.Exit(2)
	}
	data, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	var e export
	if err := json.Unmarshal(data, &e); err != nil {
		panic(err)
	}
	h := 192
	if len(os.Args) > 2 {
		if h, err = strconv.Atoi(os.Args[2]); err != nil {
			panic(err)
		}
	}
	p := e.Params
	// The residual parameters as the generated program builds them (gen_func_lattigo.cpp).
	params, err := hefloat.NewParametersFromLiteral(hefloat.ParametersLiteral{
		LogN: p.LogN, LogQ: p.LogQ, LogP: p.LogP, LogDefaultScale: p.LogScale,
		RingType: ring.Standard, Xs: ring.Ternary{H: h},
	})
	if err != nil {
		panic(err)
	}
	btpLit := bootstrapping.ParametersLiteral{LogN: utils.Pointy(params.LogN()), LogP: p.LogPBoot, Xs: ring.Ternary{H: h}}
	if p.LogSlots > 0 {
		btpLit.LogSlots = utils.Pointy(p.LogSlots)
	} else {
		btpLit.LogSlots = utils.Pointy(params.LogMaxSlots())
	}
	btp, err := bootstrapping.NewParametersFromLiteral(params, btpLit)
	if err != nil {
		panic(err)
	}
	pb := btp.BootstrappingParameters

	// GenEvaluationKeys: GaloisElements plus the conjugation element (counted once).
	gal := map[uint64]bool{pb.GaloisElementForComplexConjugation(): true}
	for _, g := range btp.GaloisElements(pb) {
		gal[g] = true
	}
	c := counts{
		LogN: pb.LogN(), QCount: pb.QCount(), PCount: pb.PCount(),
		Digits:     pb.BaseRNSDecompositionVectorSize(pb.MaxLevelQ(), pb.MaxLevelP()),
		GaloisKeys: len(gal), RelinKeys: 1,
		CtsLevelStart: btp.CoeffsToSlotsParameters.LevelStart,
		StcLevelStart: btp.SlotsToCoeffsParameters.LevelStart,
		ImagPart:      btp.CoeffsToSlotsParameters.LogSlots == pb.LogMaxSlots(),
		Mod1: mod1{
			LevelStart:  btp.Mod1ParametersLiteral.LevelStart,
			Degree:      btp.Mod1ParametersLiteral.Mod1Degree,
			InvDegree:   btp.Mod1ParametersLiteral.Mod1InvDegree,
			DoubleAngle: btp.Mod1ParametersLiteral.DoubleAngle,
		},
	}
	if params.N() != pb.N() || params.RingType() != pb.RingType() {
		c.RingSwitch = 2
	}
	if btp.EphemeralSecretWeight != 0 {
		c.Encapsulation = 2 // DenseToSparse and SparseToDense, full-size keys over all of Q and P
	}

	// The DFT matrices as hefloat.NewDFTMatrixFromLiteral allocates them (NewLinearTransformation).
	for _, d := range []struct {
		name string
		lit  hefloat.DFTMatrixLiteral
	}{{"cts", btp.CoeffsToSlotsParameters}, {"stc", btp.SlotsToCoeffsParameters}} {
		logdSlots := d.lit.LogSlots
		if logdSlots < pb.LogMaxDimensions().Cols && d.lit.Format == hefloat.RepackImagAsReal {
			logdSlots++
		}
		cols := 1 << logdSlots
		before := heap()
		diags := d.lit.GenMatrices(pb.LogN(), pb.EncodingPrecision())
		c.DFTGeneration += heap() - before
		level, idx := d.lit.LevelStart, 0
		for i := range d.lit.Levels {
			for j := 0; j < d.lit.Levels[i]; j++ {
				list := diags[idx].DiagonalsIndexList()
				n, baby, giant := len(list), 0, 0
				if d.lit.LogBSGSRatio >= 0 {
					n1 := he.FindBestBSGSRatio(list, cols, d.lit.LogBSGSRatio)
					index, _, rotN2 := he.BSGSIndex(list, cols, n1)
					n = 0
					for _, v := range index {
						n += len(v)
					}
					for _, r := range rotN2 {
						if r != 0 {
							baby++
						}
					}
					for j := range index {
						if j != 0 {
							giant++
						}
					}
				}
				c.Matrices = append(c.Matrices, matrix{DFT: d.name, Level: level, Vectors: n, BabySteps: baby, GiantSteps: giant})
				idx++
			}
			level -= pb.LevelsConsumedPerRescaling()
		}
		runtime.KeepAlive(diags)
	}
	out, _ := json.Marshal(c)
	fmt.Println(string(out))
}
