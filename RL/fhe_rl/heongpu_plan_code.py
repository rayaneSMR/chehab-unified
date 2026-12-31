"""Makes a generated HEonGPU program follow a memory plan (Claude outputs/Planner_coding_plan.md, step 10).

    code = planned_code(open("generated_fhe.cu").read(), program, prepared, make_plan(prepared, budget, True))

``program`` is the export written with that file (program_export.cpp). Only the circuit's operations and what
holds its data change: the parameters and the encryption stay the compiler's; the inputs
get values that make the check of the result useful (_with_known_inputs). The keys,
the inputs and the constants are kept on the CPU, and each is on the GPU only when the plan says so.
Needs HEonGPU v1.1.4 with scripts/patch_heongpu_cut_keys.py. Not for programs that bootstrap: the plan moves the
bootstrap's matrices, which HEonGPU keeps to itself.

``plan.resident``, if the plan has it (agent_gpu_code.py): the keys and plaintexts that stay on the GPU from one run to
the next. They are loaded before the time of each run starts, which is the regime of a program that runs again and again."""
import re

import numpy as np

from .memory_planner import INF, WORD, Plan, Prepared, _next_uses

HELPERS = '''
// ---- Memory plan (RL/fhe_rl/heongpu_plan_code.py)
size_t plan_setup_peak = 0;
std::vector<double> plan_ms;    // of each repetition
constexpr auto ON_GPU = heongpu::storage_type::DEVICE;
constexpr auto ON_CPU = heongpu::storage_type::HOST;

// Loads made while the GPU computes, on their own stream. A load waits for the work already queued, which may
// still use the memory it was given; the operation that needs the data waits for the load.
struct Link {
    cudaStream_t copies;
    std::unordered_map<int, cudaEvent_t> ready;
    Link() { check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking)); }
    ~Link() { cudaStreamDestroy(copies); }
    static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
    // The memory of the data is allocated by the load itself, after this event is recorded: a load must be
    // ordered after the frees queued before it, and those are all queued by then.
    void begin() {
        cudaEvent_t e;
        check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaEventRecord(e, cudaStreamDefault));
        check(cudaStreamWaitEvent(copies, e, 0));
        check(cudaEventDestroy(e));
    }
    void end(int id) {
        cudaEvent_t e;
        check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaEventRecord(e, copies));
        ready[id] = e;
    }
    void wait(int id) {
        check(cudaStreamWaitEvent(cudaStreamDefault, ready.at(id), 0));
        check(cudaEventDestroy(ready.at(id)));
        ready.erase(id);
    }
};

'''

# As gen_func_heongpu.cpp emits them; programs generated before 22 December 2026 do not have them.
ALIGNED = "".join(f"""template <typename Operand>
void {name}_inplace_aligned(heongpu::HEArithmeticOperator<SCHEME>& ops, heongpu::Ciphertext<SCHEME>& x, Operand& y) {{
    at_same_level(ops, x, y, [&](auto& a, auto& b) {{ ops.{name}_inplace(a, b); }});
}}
""" for name in ("add", "add_plain", "sub", "sub_plain", "multiply", "multiply_plain"))


def _once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"the generated program is not the one expected: {text.count(old)} times {old!r}")
    return text.replace(old, new)


class _Level:
    """The level at which a data of a given size is loaded."""

    def __init__(self, prepared: Prepared, program: dict):
        q, n, p = len(program["params"]["log_q"]), 1 << program["params"]["log_n"], len(program["params"]["log_p"])
        full = max((s for o, s in prepared.size.items() if o[0] == "key"), default=0)
        digits = lambda k: -(-k // p)
        units = lambda k: digits(k) * (k + p)
        self.top = q - 1
        self.sizes = {"in": {WORD * 2 * (k + 1) * n: k for k in range(q)},
                      "pt": {WORD * (k + 1) * n: k for k in range(q)},
                      "key": {full * units(k + 1) // units(q): k for k in range(q)}}

    def __call__(self, data, size) -> int:
        return self.sizes[data[0]][size]


def planned_code(source: str, program: dict, prepared: Prepared, plan: Plan) -> str:
    if program["backend"] != "heongpu" or program["params"]["scheme"] != "ckks":
        raise ValueError("only CKKS programs of HEonGPU")
    if program["params"].get("bootstrap"):
        raise NotImplementedError("programs that bootstrap: HEonGPU does not give access to the bootstrap's matrices")
    if not plan.fits or plan.actions is None or plan.schedule is None:
        raise ValueError("needs a plan that fits, made with with_actions=True")
    body, host_levels, resident, leave = _circuit(program, prepared, plan)

    # 1. The circuit's function: the constants are encoded as before, one at a time on the GPU.
    head, rest = source.split("    double scale = 1.0) {\n\n", 1)
    circuit, rest = rest.split("\n    // Store outputs\n", 1)
    outputs, rest = rest.split("}\n\n", 1)
    constants, _ = circuit.split("    // FHE Operations\n", 1)
    by_id = {t["id"]: t for t in program["terms"]}
    inputs = {t["id"] for t in program["terms"] if t["role"] == "input"}
    keep, first_constant = [], constants.find("    std::size_t slot_count")
    if first_constant >= 0:
        keep = [constants[first_constant:]]
    made = re.findall(r"Plaintext<SCHEME>& p(\d+) = constants", "".join(keep))
    expected = {str(t["id"]) for t in program["terms"] if t["role"] == "const"}
    if set(made) != expected:
        raise ValueError("the constants of the generated program are not those of the export")
    text = "".join(keep)
    for i in made:                             # each goes to the CPU before the next is encoded
        text = re.sub(rf"(encoder\.encode\(p{i}, vals, scale\);\n)", rf"\1        p{i}.store_in_host();\n", text)
    setup = ["    encryptedOutputs.clear();   // of the previous repetition\n", text, "    cudaDeviceSynchronize();\n"]
    size = max(by_id) + 1
    setup.append(f"    std::vector<heongpu::Ciphertext<SCHEME>> c({size}), h({size});   // on the GPU, on the CPU\n")
    setup.append(f"    std::vector<heongpu::Plaintext<SCHEME>> p({size});\n")
    source_of = {}
    for i in sorted(inputs):
        t = by_id[i]
        if t["type"] == "cipher":
            source_of[i] = f'encryptedInputs.at("{t["label"]}")'
    first = next(iter(source_of.values()), None)
    if first is None:
        raise ValueError("a program without encrypted input")
    setup.append(f"    const int ring_size = {first}.ring_size(), q_size = {first}.coeff_modulus_count();\n")
    setup += ["    Link link;\n", *resident, "    cudaDeviceSynchronize();\n",
              "    auto t_plan = std::chrono::high_resolution_clock::now();\n"]
    done = ["    cudaDeviceSynchronize();\n",
            "    plan_ms.push_back(std::chrono::duration<double, std::milli>("
            "std::chrono::high_resolution_clock::now() - t_plan).count());\n", *leave]
    outputs = re.sub(r"\] = c\d+;", "] = @;", outputs)
    results = {label: t["id"] for t in program["terms"] for label in t.get("output") or ()}
    outputs = re.sub(r'\["([^"]+)"\] = @;', lambda m: f'["{m[1]}"] = c[{results[m[1]]}];', outputs)
    out = head + "    double scale = 1.0) {\n\n" + "".join(setup) + "".join(body) + "\n    // Store outputs\n" \
        + outputs + "".join(done) + "}\n\n" + rest

    # 2. Before the circuit: its helpers, and the keys and inputs on the CPU.
    signature = re.search(r"^void \w+\(\n    std::unordered_map<std::string, heongpu::Ciphertext<SCHEME>>& encryptedInputs,", out, re.M)
    out = out[:signature.start()] + "#include <stdexcept>\n" + HELPERS + \
        ("" if "void add_inplace_aligned" in source else ALIGNED) + out[signature.start():]
    steps = {o[1] for o in host_levels if o[1] != "relin"}
    listed = re.search(r"getRotationSteps\(\) \{\s*return \{([^}]*)\}", out)[1]
    if not steps <= {int(x) for x in listed.split(",") if x.strip()}:
        raise ValueError("the rotations of the generated program are not those of the export")
    out = _once(out, "keygen.generate_galois_key(galois_keys, secret_key);",
                "keygen.generate_galois_key(galois_keys, secret_key, heongpu::ExecutionOptions().set_storage_type(ON_CPU));")
    keys = ["    cudaDeviceSynchronize();\n", "    relin_key.store_in_host();\n", "    cudaDeviceSynchronize();\n",
            "    relin_key.evict();   // store_in_host (v1.1.4) does not free the memory of this key\n"]
    for o, level in sorted(host_levels.items(), key=str):
        keys.append(f"    relin_key.cut_on_host({level});\n" if o[1] == "relin" else f"    galois_keys.cut_on_host({o[1]}, {level});\n")
    out = _once(out, "    heongpu::HEEncoder<SCHEME> encoder(context);\n", "".join(keys) + "\n    heongpu::HEEncoder<SCHEME> encoder(context);\n")
    out = re.sub(r'(        encryptedInputs\["[^"]*"\] = ct;\n)', r"        ct.store_in_host();\n\1", out)
    out = re.sub(r'(        encodedInputs\["[^"]*"\] = pt;\n)', r"        pt.store_in_host();\n        cudaDeviceSynchronize();   // v1.1.4 does not wait for a plaintext\n\1", out)
    out = _once(out, "    auto t_start = std::chrono::high_resolution_clock::now();\n",
                "    plan_setup_peak = sampler.peak_used.exchange(0);\n    auto t_start = std::chrono::high_resolution_clock::now();\n")
    out = _once(out, "    cudaDeviceSynchronize();\n    auto t_dec_start", "    const std::size_t plan_circuit_peak = sampler.peak_used.load();   // before the decryption\n"
                "    cudaDeviceSynchronize();\n    auto t_dec_start")
    out = _with_known_inputs(out, program)
    # The error of a large output is relative. An output that is not a number would pass: every comparison with it is false.
    out = _once(out, "                if (diff > max_abs_error) max_abs_error = diff;\n",
                "                diff /= std::max(1.0, std::abs(expectedOutputs[name][i]));\n                if (!(diff < 1e300)) diff = 1e300;\n                if (diff > max_abs_error) max_abs_error = diff;\n")
    return _once(out, "    return 0;\n}\n",
                 f'    std::cout << "planned_peak_(MB): {plan.peak:.3f}\\nplanned_time_(ms): {plan.time_ms or 0:.4f}\\n";\n'
                 '    std::cout << "plan_peak_(MB): " << plan_circuit_peak / (1024.0 * 1024.0) << "\\n";\n'
                 '    std::cout << "setup_peak_(MB): " << plan_setup_peak / (1024.0 * 1024.0) << "\\n";\n'
                 '    const double plan_first = plan_ms.at(0);\n    if (plan_ms.size() > 1) plan_ms.erase(plan_ms.begin());\n'
                 '    std::sort(plan_ms.begin(), plan_ms.end());\n'
                 '    std::cout << "plan_first_(ms): " << plan_first << "\\nplan_median_later_(ms): " << plan_ms[plan_ms.size() / 2]'
                 ' << "\\nplan_fastest_later_(ms): " << plan_ms[0] << "\\n";\n'
                 "    return 0;\n}\n")


def _with_known_inputs(out: str, program: dict) -> str:
    """The program checks its results against the same computation without encryption. The compiler's main gives the same values to
    every input: some differences are then always 0, the outputs of a deep network are too large for the parameters, and there is
    no reference for a program with encoded inputs. Here each input has its own values, between -scale and scale. Unchanged if a
    constant or an operation has no known value: such a program keeps the check of the compiler, or has none."""
    n, params, terms = (1 << program["params"]["log_n"]) // 2, program["params"], program["terms"]
    signs, inputs = {"add": "+", "sub": "-", "mul": "*"}, {t["label"]: k for k, t in enumerate(t for t in terms if t["role"] == "input")}
    copies = ("relin", "rescale", "mod_switch")
    if any(t["role"] not in ("input", "op") or (t["role"] == "op" and t["op"] not in (*signs, *copies, "square", "negate", "rotate")) for t in terms):
        return out

    def largest(scale: float) -> float:
        found, top = {}, 0.0
        for t in terms:
            if t["role"] == "input":
                k = inputs[t["label"]]
                x = ((np.arange(n) * (k % 5 + 1) + 7 * k) % 17 - 8) / 8 * scale
            else:
                a, op = [found[o] for o in t["operands"]], t["op"]
                x = {"add": lambda: a[0] + a[1], "sub": lambda: a[0] - a[1], "mul": lambda: a[0] * a[1], "square": lambda: a[0] * a[0],
                     "negate": lambda: -a[0], "rotate": lambda: np.roll(a[0], -t["steps"])}.get(op, lambda: a[0])()
            found[t["id"]], top = x, max(top, float(np.abs(x).max()))
        return top

    room = 2.0 ** (params["log_q"][0] - 1 - params["log_scale"]) / 16
    scale = next((1 / 2**k for k in range(8) if largest(1 / 2**k) <= room), None)
    if scale is None:
        return out
    lines = [f"    std::vector<std::vector<double>> ref({max(t['id'] for t in terms) + 1});\n"]
    for t in terms:
        i, op = t["id"], t.get("op")
        if t["role"] == "input":
            lines.append(f"    ref[{i}] = input_values({inputs[t['label']]});\n")
            continue
        a = [f"ref[{o}]" for o in t["operands"]]
        value = f"{a[0]}[i] {signs[op]} {a[1]}[i]" if op in signs else f"{a[0]}[i] * {a[0]}[i]" if op == "square" else f"-{a[0]}[i]" if op == "negate" \
            else f"{a[0]}[(i + slot_count + ({t['steps']})) % slot_count]" if op == "rotate" else f"{a[0]}[i]"
        lines += [f"    ref[{i}].resize(slot_count);\n", f"    for (std::size_t i = 0; i < slot_count; ++i) ref[{i}][i] = {value};\n"]
    lines.append("    std::unordered_map<std::string, std::vector<double>> expectedOutputs;\n")
    lines += [f'    expectedOutputs["{label}"] = ref[{t["id"]}];\n' for t in terms for label in t.get("output") or ()]
    lines.append("    bool precision_checked = true;\n")
    block = re.compile(r'(encoder\.encode\(pt, )values(, scale\);\n(?:(?!    \}\n).*\n)*?        (?:encryptedInputs|encodedInputs)\["([^"]+)"\] = )')
    out, changed = block.subn(lambda m: f"{m[1]}input_values({inputs[m[3]]}){m[2]}", out)
    if changed != len(inputs):
        raise ValueError(f"the generated program is not the one expected: {changed} inputs of {len(inputs)}")
    out = _once(out, "    std::vector<double> values(slot_count);\n", "    std::vector<double> values(slot_count);\n"
                "    auto input_values = [&](std::size_t k) {\n        std::vector<double> v(slot_count);\n"
                f"        for (std::size_t i = 0; i < slot_count; ++i) v[i] = (static_cast<double>((i * (k % 5 + 1) + 7 * k) % 17) - 8.0) / 8.0 * {scale!r};\n"
                "        return v;\n    };\n")
    old = re.compile(r"(?:    std::vector<std::vector<double>> ref\((?:.*\n)*?)?    std::unordered_map<std::string, std::vector<double>> expectedOutputs;\n"
                     r"(?:    expectedOutputs\[.*\n)*    bool precision_checked = (?:true|false);\n")
    out, changed = old.subn(lambda m: "".join(lines), out)
    if changed != 1:
        raise ValueError(f"the generated program is not the one expected: {changed} references")
    return out


def _circuit(program, prepared, plan):
    """(lines of the operations, key -> highest level it is loaded at, lines before the time starts, lines after it)."""
    order, by_id = plan.schedule, {t["id"]: t for t in program["terms"]}
    at = order.at or [{o: prepared.size[o] for o in now} for now in order.need]
    level = _Level(prepared, program)
    following = _next_uses(order.need)
    position = {i: k for k, i in enumerate(order.ops)}
    operands = {i: list(order.rewired.get(i, by_id[i]["operands"])) for i in order.ops}
    last = {o: k for k, i in enumerate(order.ops) for o in operands[i]}
    outputs = {i for i in order.ops if by_id[i].get("output")}
    labels = {}                                # an encoded input is used by its label
    for t in program["terms"]:
        if t["role"] == "input" and t["type"] == "plain":
            labels.setdefault(t["label"], t["id"])
    where = lambda o: labels.get(o[1], o[1]) if o[0] == "pt" else o[1]
    unrescaled, host_levels, dropped = set(), {}, {}
    # loads started earlier: position of the operation that needs the data -> position of the start
    early = {(position[need], o): position[start] for o, start, need in plan.prefetch or ()}
    starts = {}
    for (k, o), j in early.items():
        starts.setdefault(j, []).append((k, o))

    def load(o, k, stream=""):
        i, size = where(o), at[k][o]
        if o[0] == "res":
            return f"c[{i}] = h[{i}].copy_at(ON_GPU, h[{i}].level(){stream});"
        to = level(o, size)
        if o[0] == "key":
            host_levels[o] = max(host_levels.get(o, 0), to)
            return f"relin_key.load({to}{stream});" if i == "relin" else f"galois_keys.load({i}, {to}{stream});"
        if o[0] == "in":
            return f'c[{i}] = encryptedInputs.at("{by_id[i]["label"]}").copy_at(ON_GPU, {to}{stream});'
        host = f"p{i}" if by_id[i]["role"] == "const" else f'encodedInputs.at("{by_id[i]["label"]}")'
        return f"p[{i}] = {host}.copy_at(ON_GPU, {to}, ring_size, q_size{stream});"

    def drop(o):
        i = where(o)
        if o[0] == "key":
            return "relin_key.evict();" if i == "relin" else f"galois_keys.evict({i});"
        return f"p[{i}] = heongpu::Plaintext<SCHEME>();" if o[0] == "pt" else f"c[{i}] = heongpu::Ciphertext<SCHEME>();"

    stay = {}                                  # resident data -> the first operation that uses it
    for k, now in enumerate(order.need):
        stay.update({o: k for o in now if o in getattr(plan, "resident", ()) and o not in stay})
    resident, leave = [load(o, k) for o, k in stay.items()], [drop(o) for o in stay if o[0] == "key"]
    lines, moved = [], 0
    ids = {}                                   # load started earlier -> its number
    waiting = [a for a in plan.actions]
    for n, (kind, x) in enumerate(waiting):
        k = moved                              # position of the operation this action comes before, or follows
        if kind == "run":
            for need, o in sorted(starts.get(k, ()), key=lambda s: (s[0], str(s[1]))):
                ids[need, o] = len(ids)
                lines += ["link.begin();", load(o, need, ", link.copies"), f"link.end({ids[need, o]});"]
            lines += [f"link.wait({ids[k, o]});" for o in order.need[k] if (k, o) in early]
            i = x
            t = dict(by_id[i], operands=operands[i])
            lines.append(f"// {k}: {t['op']}")
            first = t["operands"][0]
            reuse = by_id[first]["role"] == "op" and last[first] == k and first not in outputs
            lines += _operation_code(t, by_id, reuse, labels, unrescaled)
            if i in order.drops:
                lines.append(f"c[{i}] = c[{i}].copy_at(ON_GPU, {order.drops[i]});")
            elif t["op"] == "mul" and by_id[t["operands"][1]]["type"] == "plain":
                # The rescale keeps a buffer of one prime more; the estimator counts the result without it.
                lines.append(f"c[{i}] = c[{i}].copy_at(ON_GPU, c[{i}].level());")
            if not order.made:                 # else the plan frees the results
                lines += [f"c[{o}] = heongpu::Ciphertext<SCHEME>();" for o in dict.fromkeys(t["operands"])
                          if by_id[o]["role"] == "op" and last[o] == k and o not in outputs]
            if i not in last and i not in outputs:
                lines.append(f"c[{i}] = heongpu::Ciphertext<SCHEME>();")
            moved += 1
        elif kind == "load":
            if (k, x) not in early:
                lines.append(load(x, k))
        elif kind == "store":
            lines.append(f"h[{x[1]}] = c[{x[1]}].copy_at(ON_CPU, c[{x[1]}].level());")
        elif kind == "cut":                    # after the operation k - 1, for its next use
            to = at[following[k - 1][x]][x]
            i = where(x)
            if x[0] == "key":
                lines.append(f"relin_key.load({level(x, to)});" if i == "relin" else f"galois_keys.load({i}, {level(x, to)});")
            elif x[0] == "pt":
                lines.append(f"p[{i}] = p[{i}].copy_at(ON_GPU, {level(x, to)}, ring_size, q_size);")
            else:
                lines.append(f"c[{i}] = c[{i}].copy_at(ON_GPU, {level(('in', i), to)});")
        else:                                  # evict, free
            lines.append(drop(x))
    if moved != len(order.ops):
        raise ValueError("the plan does not run every operation")
    indent = lambda text: [f"    {line}\n" for line in text]
    return indent(lines), host_levels, indent(resident), indent(leave)


def _operation_code(t, by_id, reuse, labels, unrescaled) -> list:
    """The compiler's code of an operation (gen_term_eval, gen_func_heongpu.cpp), its result in its own object:
    the first operand's buffer if nothing uses it afterwards, else a copy of what it uses of its buffer."""
    i, op, operands = t["id"], t["op"], list(t["operands"])
    cipher = [by_id[o]["type"] == "cipher" for o in operands]
    if not cipher[0]:
        raise NotImplementedError(f"operation {i}: {op} on a plaintext first")
    if op == "mul" and all(cipher) or (op not in ("mul", "square", "relin", "rescale") and any(o in unrescaled for o in operands)):
        unrescaled.add(i)
    d, a = f"c[{i}]", operands[0]
    code = [f"{d} = std::move(c[{a}]);" if reuse else f"{d} = c[{a}].copy_at(ON_GPU, c[{a}].level());"]
    if op == "rotate":
        return code + [f"ops.rotate_rows_inplace({d}, galois_keys, {t['steps']});"]
    if op == "relin":
        return code + [f"ops.relinearize_inplace({d}, relin_key);", f"ops.rescale_inplace({d});"]
    if op == "square":
        return code + [f"ops.multiply_inplace({d}, {d});", f"ops.relinearize_inplace({d}, relin_key);", f"ops.rescale_inplace({d});"]
    if op == "rescale":
        return code + ([f"ops.rescale_inplace({d});"] if a in unrescaled else [])
    if op == "negate":
        return code + [f"ops.negate_inplace({d});"]
    if op == "mod_switch":
        return code + [f"ops.mod_drop_inplace({d});"]
    if op not in ("add", "sub", "mul"):
        raise NotImplementedError(f"operation {i}: {op}")
    name, b = {"add": "add", "sub": "sub", "mul": "multiply"}[op], operands[1]
    if cipher[1]:
        return code + [f"{name}_inplace_aligned(ops, {d}, {d if b == a else f'c[{b}]'});"]
    plain = labels.get(by_id[b].get("label"), b) if by_id[b]["role"] == "input" else b
    return code + [f"{name}_plain_inplace_aligned(ops, {d}, p[{plain}]);"] + ([f"ops.rescale_inplace({d});"] if op == "mul" else [])


def main():
    """From RL/: python -m fhe_rl.heongpu_plan_code generated_fhe.cu program.json BUDGET_MB planned.cu [techniques]"""
    import json
    import sys
    from .memory_planner import make_plan, prepare
    source, program, budget, out = sys.argv[1:5]
    program = json.load(open(program, encoding="utf-8"))
    prepared = prepare(program, techniques=sys.argv[5] if len(sys.argv) > 5 else "cut,order,store,group,prefetch")
    plan = make_plan(prepared, float(budget), with_actions=True)
    if not plan.fits:
        sys.exit(f"no plan fits {budget} MB: the least is {prepared.m_min:.2f} MB")
    if plan.schedule is None:
        sys.exit(f"the program fits {budget} MB as it is ({prepared.m_unplanned:.2f} MB)")
    code = planned_code(open(source, encoding="utf-8").read(), program, prepared, plan)
    open(out, "w", encoding="utf-8", newline="\n").write(code)
    print(f"{out}: peak {plan.peak:.2f} MB, predicted time {plan.time_ms:.3f} ms")


if __name__ == "__main__":
    main()
