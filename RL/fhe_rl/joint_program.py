"""Rewrite a generated Lattigo program so that it follows a joint placement of bootstraps and rescales.

The compiler generates a program and its export (--export-program). This replaces the block of the
network function that holds the FHE operations, and nothing else: parameters, keys, constants, inputs,
timing and the check against the plaintext reference stay those of the generated program, so that the
two programs differ by the placement only.

    python -m fhe_rl.joint_program <export.json> <program.go> <latency.tsv> <out.go> [--plan export]

--plan export applies the plan the compiler computed (dnn_tensor_benchmarks_runner_bin --joint-plan
<latency.tsv>, src/fheco/ckks/joint_placement.cpp: the same plans as joint_dp, faster) instead of
solving here; it is replayed and checked all the same.

Each term runs at the level the plan gives it: its result is written to a ciphertext resized to that
level, at which Lattigo evaluates it (an operation runs at the lowest level among its operands and its
output). Ciphertexts are reused once their last reader is done, as the generator does.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from .bootstrap_dp import load
from .joint_dp import PRODUCTS, NONE, Plan, Table, as_compiled, check, lazy, place, term_costs, trace

HELPERS = '''
// fit gives ct the level an operation must run at, allocating it at its first use.
func fit(ct **rlwe.Ciphertext, params hefloat.Parameters, level int) *rlwe.Ciphertext {
	if *ct == nil {
		*ct = hefloat.NewCiphertext(params, 1, level)
	} else {
		(*ct).Resize(1, level)
	}
	return *ct
}

// below is ct seen at a lower level: the same polynomials without their last primes.
func below(ct *rlwe.Ciphertext, level int) *rlwe.Ciphertext {
	if ct.Level() == level {
		return ct
	}
	view := &rlwe.Ciphertext{}
	view.MetaData = ct.MetaData
	for i := range ct.Value {
		view.Value = append(view.Value, ring.Poly{Coeffs: ct.Value[i].Coeffs[:level+1]})
	}
	return view
}

func must(err error, term int) {
	if err != nil {
		panic(fmt.Errorf("term %d: %w", term, err))
	}
}
'''


def operations(data, prog, tr, plan) -> list[str]:
    """The Go statements of the plan."""
    source: dict[int, int] = {}
    for i in prog.order:
        skip = prog.op[i] in ("rescale", "relin", "mod_switch")
        source[i] = source[prog.cipher_operands[i][0]] if skip else i
    terms = {t["id"]: t for t in data["terms"]}
    cipher = set(prog.op)
    boots = set(plan.bootstraps)
    labels: dict[int, list[str]] = {}
    for i in sorted(prog.outputs):
        labels.setdefault(source[i], []).extend(terms[i]["output"])
    order = [t for t in tr.order if t in plan.level]

    # A term has up to three versions: as computed, rescaled, and bootstrapped.
    def version(t, degree):
        if degree == 2 or (t not in plan.rescales and t not in boots):
            return t, "computed"
        return t, "bootstrapped" if t in boots else "rescaled"

    def reads(t):
        return [version(o, 1 if tr.kind[t] in PRODUCTS else plan.degree[t]) for o in tr.operands[t]]

    left = Counter(v for t in order for v in reads(t))
    left.update(version(t, 1) for t in labels)
    for t in order:
        if t in plan.rescales:
            left[t, "computed"] += 1
        if t in boots:
            left[t, "rescaled" if t in plan.rescales else "computed"] += 1

    out: list[str] = []
    name: dict[tuple, str] = {}
    inputs = {t for t in order if tr.kind[t] == "input"}
    free, made = [], 0

    def take():
        nonlocal made
        if free:
            return free.pop()
        made += 1
        return f"x{made}"

    def release(v):
        left[v] -= 1
        if left[v] == 0 and v[0] not in inputs:
            free.append(name.pop(v))

    rotations = Counter(tr.operands[t][0] for t in order if tr.kind[t] == "rotate")
    decomposed = None
    for t in order:
        kind, level = tr.kind[t], plan.level[t]
        if kind == "input":
            name[t, "computed"] = f"c{t}"
            continue
        out.append(f"\t// term {t}")
        versions = reads(t)
        operand = {o: name[v] for o, v in zip(tr.operands[t], versions)}
        steps = terms[t].get("steps")
        hoisted = kind == "rotate" and rotations[tr.operands[t][0]] > 1 and steps
        if hoisted and decomposed != (versions[0], level):
            x = operand[tr.operands[t][0]]
            out.append(f"\teval.DecomposeNTT({level}, params.MaxLevelP(), params.PCount(), {x}.Value[1], {x}.IsNTT, buffDecompQP)")
            decomposed = versions[0], level
        # The result takes the place of an operand nothing else reads, when the operation allows it.
        target = None
        for v in versions:
            if left[v] == 1 and v[0] not in inputs and (kind != "mul" or v == versions[0]):
                target = v
                break
        if target:
            z = name[target]
        else:
            z = take()
        ops = []
        for o in terms[t].get("operands", []):
            if o in cipher or o in source:
                ops.append((True, operand[source[o]]))
            elif terms[o].get("type") == "cipher":  # a bootstrap of the exported program
                ops.append((True, operand[source[boot_source(terms, o)]]))
            else:
                ops.append((False, f"p{o}"))
        x = ops[0][1]
        op = terms[t]["op"]
        to = f"fit(&{z}, params, {level})"
        if kind == "rotate" and hoisted:
            call = f"eval.AutomorphismHoisted({level}, {x}, buffDecompQP, params.GaloisElement({steps}), {to})"
        elif kind == "rotate":
            call = f"eval.Rotate({x}, {steps}, {to})"
        elif kind == "square":
            call = f"eval.MulRelin({x}, {x}, {to})"
        elif op == "negate":
            call = f"eval.Mul({x}, -1, {to})"
        else:
            if not ops[0][0]:
                if op == "sub":
                    raise ValueError(f"term {t}: plaintext minus ciphertext has no rule")
                ops.reverse()
            function = {"mul": "MulRelin" if kind == "mul" else "Mul", "add": "Add", "sub": "Sub"}[op]
            call = f"eval.{function}({ops[0][1]}, {ops[1][1]}, {to})"
        # An operand that is also the output is resized before the call, as Go evaluates arguments first.
        out.append(f"\tmust({call}, {t})")
        for v in versions:
            if v == target:
                left[v] -= 1
                name.pop(v)
            else:
                release(v)
        name[t, "computed"] = z
        latest = t, "computed"
        if t in plan.rescales:
            r = plan.rescales[t]
            y = z if left[latest] == 1 and r == level else take()
            where = y if y == z else f"fit(&{y}, params, {r - 1})"
            out.append(f"\tmust(eval.Rescale(below({z}, {r}), {where}), {t})")
            if y == z:
                left[latest] -= 1
                name.pop(latest)
            else:
                release(latest)
            latest = t, "rescaled"
            name[latest] = y
        if t in boots:
            y = take()
            out.append(f"\t{y} = bootstrap({name[latest]}, params, {t})")  # the helper the compiler generates
            release(latest)
            name[t, "bootstrapped"] = y
    body = ["\tbuffDecompQP := make([]ringqp.Poly, params.BaseRNSDecompositionVectorSize(params.MaxLevelQ(), 0))",
            "\tfor i := range buffDecompQP {", "\t\tbuffDecompQP[i] = params.RingQP().NewPoly()", "\t}"]
    body += [f"\tvar x{k} *rlwe.Ciphertext" for k in range(1, made + 1)]
    body += out + ["", "\t// Store outputs"]
    for t, names in labels.items():
        body += [f'\tencryptedOutputs["{label}"] = {name[version(t, 1)]}' for label in names]
    return body


def boot_source(terms, i):
    while terms[i].get("op") == "bootstrap":
        i = terms[i]["operands"][0]
    return i


def rewrite(text: str, body: list[str], bootstraps: int) -> str:
    start = text.index("\n\t// FHE Operations\n")
    end = text.index("\n}\n", start)
    function = text.rindex("\nfunc ", 0, start)
    text = text[:function] + "\n" + HELPERS + text[function:start] + "\n\t// FHE Operations\n" + "\n".join(body) + text[end:]
    text, n = re.subn(r'\\"bootstrap_count\\":\d+', f'\\\\"bootstrap_count\\\\":{bootstraps}', text)
    if n != 1:
        raise ValueError("the program does not report its bootstraps where expected")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    ap.add_argument("program")
    ap.add_argument("latency")
    ap.add_argument("out")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--plan", choices=["solve", "export"], default="solve",
                    help="solve here (default) or apply the export's joint_plan, computed by the compiler")
    args = ap.parse_args(argv)
    with open(args.export) as f:
        data = json.load(f)
    prog = load(args.export)
    tr = trace(prog)
    cost = Table(args.latency, prog.l_eff)
    costs = term_costs(tr, cost)
    if args.plan == "export":
        j = data.get("joint_plan")
        if not j or "error" in j:
            raise SystemExit(f"{args.export}: no joint plan from the compiler ({(j or {}).get('error', 'absent')})")
        as_int = lambda m: {int(k): v for k, v in m.items()}  # noqa: E731
        plan = Plan(j["cost"], j["lower"], j["bootstraps"], as_int(j["rescales"]), as_int(j["level"]),
                    as_int(j["degree"]), j["max_states"], j["seconds"])
    else:
        plan = place(tr, cost, as_compiled(prog, lazy(prog), cost, costs)[0], args.beam, args.beam, costs)
    replayed = check(tr, plan, cost, costs)
    if abs(replayed - plan.cost) > 1e-9 * max(1.0, abs(plan.cost)):
        raise SystemExit(f"{args.export}: the plan costs {replayed} replayed, {plan.cost} as given")
    with open(args.program) as f:
        text = f.read()
    body = operations(data, prog, tr, plan)
    with open(args.out, "w", newline="\n") as f:
        f.write(rewrite(text, body, len(plan.bootstraps)))
    print(f"{args.out}: {len(plan.bootstraps)} bootstraps, {len(plan.rescales)} rescales, "
          f"modelled {plan.cost / 1e3:.1f} s, at least {plan.lower / 1e3:.1f} s")


if __name__ == "__main__":
    main()
