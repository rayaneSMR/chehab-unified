from __future__ import annotations

import random
import sys
from argparse import ArgumentParser
from pathlib import Path
from pytrs import parse_sexpr, Expr, Var, Op
from fhe_rl.utils import calc_vec_sizes


GENERATION_FOLDER = Path("veclang_runner", "temp")
IS_CIPHER = 1
IS_SIGNED = 1


VECTORIZED_CODE = "vectorized_code.txt"
INPUTS = "inputs.txt"
FHE_IO_EXAMPLE = "fhe_io_example.txt"


def resolve_inputs(node: Expr, inputs: set[str]):
    if isinstance(node, Var):
        inputs.add(node.name)
        return

    if isinstance(node, Op):
        for arg in node.args:
            resolve_inputs(arg, inputs)


def write_compiler_inputs(expression_str: str, folder: Path) -> None:
    """Write the three files veclang_runner compiles from: <folder>/vectorized_code.txt and
    <folder>/inputs.txt (read from the parent of the runner's directory) and
    <folder>/fhe_io_example.txt (read from the runner's directory)."""
    expression_parsed = parse_sexpr(expression_str)
    found: set[str] = set()
    resolve_inputs(expression_parsed, found)
    # Sorted, so that an expression always compiles to the same program (a set's order changes
    # with the hash seed of each Python process).
    inputs = sorted(found)
    vec_sizes_list = calc_vec_sizes(expression_parsed)
    slot_count = vec_sizes_list[0] if vec_sizes_list else 1
    folder.mkdir(parents=True, exist_ok=True)
    (folder / VECTORIZED_CODE).write_text(f"{expression_str}\n{slot_count} {slot_count} 1 0")
    (folder / INPUTS).write_text(" ".join(inputs) + "\n" + " ".join(str(IS_CIPHER) * len(inputs)) + "\n")
    with open(folder / FHE_IO_EXAMPLE, "w") as file:
        file.write(f"1 {len(inputs)} 1\n")
        file.writelines(f"{i} {IS_CIPHER} {IS_SIGNED} {random.randint(0, 10)}\n" for i in inputs)


if __name__ == "__main__":
    parser = ArgumentParser(description="veclang expression runner")
    parser.add_argument(
        "--veclang_expression_file",
        help="Input expression file",
        required=True,
    )

    args = parser.parse_args()
    expression_file = Path(args.veclang_expression_file)
    # Compile the first expression of the file as written. The training loader (load_expressions)
    # would also drop vector sizes outside its training set and every expression not rooted at Vec,
    # such as the rewritten states (VecAdd, <<) the agent produces.
    expressions = [line.split(":")[0].strip() for line in expression_file.read_text().splitlines()
                   if line.split(":")[0].strip()]
    print(f"[generator] num expressions: {len(expressions)}", flush=True)
    if not expressions:
        print("[generator] ERROR: no expressions loaded", flush=True)
        sys.exit(1)
    write_compiler_inputs(expressions[0], GENERATION_FOLDER)
    print(f"[generator] wrote the compiler inputs to {GENERATION_FOLDER.resolve()}", flush=True)
