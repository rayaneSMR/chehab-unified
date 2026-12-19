"""Random small networks as an export and a Go program with the generator's layout, at insecure small
parameters, to run joint plans on real ciphertexts."""
import json, random, sys
import numpy as np
seed, outdir = int(sys.argv[1]), sys.argv[2]
rng = random.Random(seed); LOGN, L = 12, 4; N = 1 << (LOGN - 1)
nrng = np.random.default_rng(seed)
terms, ref, const = [], {}, {}
def new(**k): k["id"] = len(terms) + 1; terms.append(k); return k["id"]
def plain(scale): i = new(role="const", type="plain", scalar=False); const[i] = ref[i] = nrng.uniform(-scale, scale, N); return i
def op(o, v, *operands, **k): i = new(role="op", type="cipher", op=o, operands=list(operands), **k); ref[i] = v; return i
x = new(role="input", type="cipher", label="image"); inp = nrng.uniform(-1, 1, N); ref[x] = inp
steps = set()
def rot(a, s): steps.add(s); return op("rotate", np.roll(ref[a], -s), a, steps=s)
def conv(a, k):
    acc = None
    for s in rng.sample(range(0, 9), k):
        r = rot(a, s) if s else a
        q = plain(1.2 / k); m = op("mul", ref[r] * ref[q], r, q)
        acc = m if acc is None else op("add", ref[acc] + ref[m], acc, m)
    return op("rescale", ref[acc], acc)
def act(a):
    s = op("square", ref[a] ** 2, a) if rng.random() < .5 else op("mul", ref[a] ** 2, a, a)
    q = plain(.5); l = op("mul", ref[a] * ref[q], a, q); l = op("rescale", ref[l], l)
    y = op("add", ref[s] + ref[l], s, l)
    return op("sub", ref[y] - ref[a], y, a) if rng.random() < .3 else y
for block in range(rng.randint(3, 4)):
    y = act(conv(x, rng.randint(2, 4))); y = conv(y, rng.randint(1, 3))
    short = x if rng.random() < .6 else conv(x, 1)
    x = op("add", ref[y] + ref[short], y, short)
    if rng.random() < .3: x = op("negate", -ref[x], x)
    if rng.random() < .3: x = op("mul", ref[x] * ref[short], x, short)
terms[x - 1]["output"] = ["classification"]
logq, logp = [55] + [40] * L, [60, 60]
params = dict(log_n=LOGN, log_q=logq, log_p=logp, log_p_boot=[60] * 8, log_scale=40, bootstrap=True, log_slots=-1)
json.dump(dict(backend="lattigo", params=params, terms=terms), open(f"{outdir}/mini.json", "w"))
arr = lambda v: "[]float64{" + ",".join(repr(float(a)) for a in v) + "}"
go = ['package main\n\nimport (\n\t"fmt"\n\t"math"\n\t"github.com/tuneinsight/lattigo/v5/core/rlwe"\n\t"github.com/tuneinsight/lattigo/v5/he/hefloat"\n\t"github.com/tuneinsight/lattigo/v5/he/hefloat/bootstrapping"\n\t"github.com/tuneinsight/lattigo/v5/ring"\n\t"github.com/tuneinsight/lattigo/v5/ring/ringqp"\n\t"github.com/tuneinsight/lattigo/v5/utils"\n)\nvar _ ringqp.Poly\nvar bootstrapper *bootstrapping.Evaluator\nfunc bootstrap(ct *rlwe.Ciphertext, params hefloat.Parameters, term int) *rlwe.Ciphertext {\n	if int(math.Round(ct.LogScale())) != params.LogDefaultScale() {\n		panic(fmt.Errorf("bootstrap of term %d: its scale is 2^%.2f, not 2^%d", term, ct.LogScale(), params.LogDefaultScale()))\n	}\n	ct.Scale = params.DefaultScale()\n	out, err := bootstrapper.Bootstrap(ct)\n	if err != nil {\n		panic(fmt.Errorf("bootstrap of term %d failed: %w", term, err))\n	}\n	return out\n}\n']
go += [f"var p{i} *rlwe.Plaintext\n" for i in const]
go.append("func init_constants(params hefloat.Parameters, encoder *hefloat.Encoder) {\n")
for i, v in const.items(): go.append(f"\tp{i} = hefloat.NewPlaintext(params, params.MaxLevel())\n\tencoder.Encode({arr(v)}, p{i})\n")
go.append("}\n\nfunc network(\n\tencryptedInputs map[string]*rlwe.Ciphertext,\n\tencryptedOutputs map[string]*rlwe.Ciphertext,\n\teval *hefloat.Evaluator,\n\tparams hefloat.Parameters,\n) {\n\tc1 := encryptedInputs[\"image\"]\n\t_ = c1\n\n\t// FHE Operations\n\n\t// Store outputs\n}\n\n")
ints = lambda v: "[]int{" + ",".join(map(str, v)) + "}"
go.append(f'''func check(err error) {{ if err != nil {{ panic(err) }} }}
func main() {{
	params, err := hefloat.NewParametersFromLiteral(hefloat.ParametersLiteral{{LogN: {LOGN}, LogQ: {ints(logq)}, LogP: {ints(logp)}, LogDefaultScale: 40, RingType: ring.Standard, Xs: ring.Ternary{{H: 192}}}})
	check(err)
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	gal := []uint64{{}}
	for _, s := range {ints(sorted(steps) or [1])} {{ gal = append(gal, params.GaloisElement(s)) }}
	eval := hefloat.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(kgen.GenRelinearizationKeyNew(sk), kgen.GenGaloisKeysNew(gal, sk)...))
	btp, err := bootstrapping.NewParametersFromLiteral(params, bootstrapping.ParametersLiteral{{LogN: utils.Pointy(params.LogN()), LogP: {ints([60] * 8)}, Xs: ring.Ternary{{H: 192}}, LogSlots: utils.Pointy(params.LogMaxSlots())}})
	check(err)
	keys, _, err := btp.GenEvaluationKeys(sk)
	check(err)
	bootstrapper, err = bootstrapping.NewEvaluator(btp, keys)
	check(err)
	encoder := hefloat.NewEncoder(params)
	init_constants(params, encoder)
	pt := hefloat.NewPlaintext(params, params.MaxLevel())
	check(encoder.Encode({arr(inp)}, pt))
	ct, err := rlwe.NewEncryptor(params, sk).EncryptNew(pt)
	check(err)
	in, out := map[string]*rlwe.Ciphertext{{"image": ct}}, map[string]*rlwe.Ciphertext{{}}
	network(in, out, eval, params)
	got := make([]float64, params.MaxSlots())
	check(encoder.Decode(rlwe.NewDecryptor(params, sk).DecryptNew(out["classification"]), got))
	worst, largest := 0.0, 0.0
	for i, w := range {arr(ref[x])} {{ worst = math.Max(worst, math.Abs(got[i]-w)); largest = math.Max(largest, math.Abs(w)) }}
	fmt.Printf("METRICS {{\\"bootstrap_count\\":0,\\"max_error\\":%.3g,\\"largest\\":%.3g}}\\n", worst, largest)
}}
''')
open(f"{outdir}/mini.go", "w").write("".join(go))
