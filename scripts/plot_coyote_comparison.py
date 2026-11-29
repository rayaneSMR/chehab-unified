"""Plot the Coyote comparison figure of the paper (Lagrangian vs. Coyote).

Two panels, one bar pair per benchmark:
  1. execution time (s, log scale),
  2. compilation time (s, log scale).

The rotation key size is not plotted: Coyote's is the same on every benchmark (see below),
so the paper gives it in the text.

Our results come from the end-to-end evaluation (one row per benchmark, budget and
preference). Coyote results come from a CSV with the columns
`benchmark, exec_time, compile_time` (other columns are ignored).

Coyote always generates the complete set of rotation (Galois) keys with SEAL's
`create_galois_keys`, whatever rotations the benchmark needs, so its key size is the same
for every benchmark: 468.15 MiB at the evaluation parameters, measured once with
`scripts/measure_galois_key_set.cpp`.

Benchmarks for which Coyote exhausts the noise budget (`--coyote-failed`) are drawn as
hatched "N/A" bars in the execution time panel.

Usage:
  python scripts/plot_coyote_comparison.py \
      --ours RL/test_results/e2e_certified_2026-11-07/e2e_ALL.xlsx \
      --coyote RL/test_results/coyote_results.csv \
      --out <figures_dir>/exp_coyote
"""

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

COLOR_COYOTE = "#F39C12"
COLOR_OURS = "#1F77B4"
COLOR_NA = "#808080"

# Family order and display names, as in the previous version of the figure.
FAMILIES = [
    ("box_blur", "Box Blur", "square"),
    ("dot_product", "Dot Product", "plain"),
    ("hamming_dist", "Hamm. Dist.", "plain"),
    ("l2_distance", "L2 Distance", "plain"),
    ("lin_reg", "Linear Reg.", "plain"),
    ("poly_reg", "Poly. Reg.", "plain"),
    ("gx_kernel", "Gx", "square"),
    ("gy_kernel", "Gy", "square"),
    ("roberts_cross", "Rob. Cross", "square"),
    ("matrix_mul", "Mat. Mul.", "square"),
    ("max", "Max", "plain"),
    ("sort", "Sort", "plain"),
]

DEFAULT_FAILED = ["sort_4", "tree_100-50-10", "tree_100-100-10"]


COYOTE_RENAMES = {
    "hamming_distance": "hamming_dist",
    "linear_reg": "lin_reg",
    "matmul": "matrix_mul",
}


def canonical(name):
    """Map the benchmark names of all result files to one key, e.g. box_blur_3, tree_100-50-10."""
    name = str(name).strip()
    m = re.fullmatch(r"tree_(\d+)-(\d+)[_-](\d+)(?:_1|_poly)?", name)
    if m:
        return f"tree_{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # Coyote names: box_blur_3x3, dot_product_3x3_fully, max_3_packed_fully, matmul_3x3_fully, ...
    name = re.sub(r"_(packed_)?fully$", "", name)
    name = re.sub(r"_(\d+)x\1$", r"_\1", name)
    for old, new in COYOTE_RENAMES.items():
        if name.startswith(old + "_"):
            name = new + name[len(old):]
    return name


def label_and_order(key):
    m = re.fullmatch(r"tree_(\d+)-(\d+)-(\d+)", key)
    if m:
        a, b, d = m.groups()
        return f"Tree {a}-{b}-{d}", (len(FAMILIES), f"{a}-{b}-{d}")
    for i, (prefix, display, style) in enumerate(FAMILIES):
        m = re.fullmatch(rf"{prefix}_(\d+)", key)
        if m:
            size = m.group(1)
            label = f"{display} {size}×{size}" if style == "square" else f"{display} {size}"
            # String order on the size, as in the previous figure (16, 32, 4, 8).
            return label, (i, size)
    raise ValueError(f"unknown benchmark name: {key}")


def load_ours(path, budget, w_keys):
    df = pd.read_excel(path, sheet_name="all_runs") if str(path).endswith(".xlsx") else pd.read_csv(path)
    df = df[(df["budget"] == budget) & np.isclose(df["w_keys"], w_keys)].copy()
    df["key"] = df["benchmark"].map(canonical)
    df = df.rename(columns={
        "circuit_execution_time (s)": "exec_time",
        "compile_time (s)": "compile_time",
    })
    if df["key"].duplicated().any():
        raise ValueError("several runs per benchmark for this budget and preference")
    return df.set_index("key")[["exec_time", "compile_time"]]


def load_coyote(path):
    """Coyote results; failed runs (e.g. `ErrorV` execution time) become NaN."""
    df = pd.read_csv(path)
    df = df.rename(columns={"execution_time (s)": "exec_time", "compile_time (s)": "compile_time"})
    df["key"] = df["benchmark"].map(canonical)
    for col in ("exec_time", "compile_time"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.set_index("key")[["exec_time", "compile_time"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--coyote", required=True)
    ap.add_argument("--out", required=True, help="output path without extension (.png and .pdf are written)")
    ap.add_argument("--budget", type=float, default=369)
    ap.add_argument("--w-keys", type=float, default=0.1)
    ap.add_argument("--coyote-failed", nargs="*", default=DEFAULT_FAILED,
                    help="benchmarks on which Coyote exhausts the noise budget")
    ap.add_argument("--ours-label", default="Lagrangian")
    args = ap.parse_args()

    ours = load_ours(args.ours, args.budget, args.w_keys)
    coyote = load_coyote(args.coyote)
    failed = {canonical(b) for b in args.coyote_failed}

    missing = sorted(set(ours.index) - set(coyote.index) - failed)
    if missing:
        print("WARNING: no Coyote result and not marked as failed:", ", ".join(missing))

    keys = sorted(ours.index, key=lambda k: label_and_order(k)[1])
    labels = [label_and_order(k)[0] for k in keys]
    x = np.arange(len(keys))
    width = 0.4

    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    ax_exec, ax_comp = axes

    def coyote_values(col):
        return np.array([coyote.at[k, col] if (k in coyote.index and k not in failed) else np.nan for k in keys])

    # 1. Execution time.
    c_exec = coyote_values("exec_time")
    ax_exec.bar(x - width / 2, c_exec, width, color=COLOR_COYOTE)
    ax_exec.bar(x + width / 2, ours.loc[keys, "exec_time"], width, color=COLOR_OURS)
    top = 10 ** np.ceil(np.log10(np.nanmax(np.r_[c_exec, ours["exec_time"]]) * 2))
    for i, k in enumerate(keys):
        if k in failed:
            ax_exec.bar(x[i] - width / 2, top, width, fill=False, hatch="////",
                        edgecolor=COLOR_NA, linewidth=1.2)
    ax_exec.set_yscale("log")
    ax_exec.set_ylim(top=top)
    ax_exec.set_ylabel("Execution time (s)")

    # 2. Compilation time (Coyote also compiles the benchmarks it then fails to run).
    c_comp = np.array([coyote.at[k, "compile_time"] if k in coyote.index else np.nan for k in keys])
    ax_comp.bar(x - width / 2, c_comp, width, color=COLOR_COYOTE)
    ax_comp.bar(x + width / 2, ours.loc[keys, "compile_time"], width, color=COLOR_OURS)
    ax_comp.set_yscale("log")
    ax_comp.set_ylim(bottom=1)
    ax_comp.set_ylabel("Compile time (s)")

    for ax in axes:
        ax.grid(axis="y", linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.tick_params(axis="x", length=4)
    ax_comp.set_xticks(x)
    ax_comp.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor")

    handles = [Patch(color=COLOR_COYOTE, label="Coyote"),
               Patch(fill=False, hatch="////", edgecolor=COLOR_NA, label="N/A (noise budget exhaustion)"),
               Patch(color=COLOR_OURS, label=args.ours_label)]
    ax_exec.legend(handles=handles, loc="upper left", ncol=3, frameon=True)

    fig.tight_layout(h_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {args.out}.png and {args.out}.pdf ({len(keys)} benchmarks)")


if __name__ == "__main__":
    main()
