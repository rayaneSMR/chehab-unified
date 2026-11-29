"""Shared paths, loaders and helpers for the scripts that reproduce the paper's figures and tables.

All inputs are result files committed under RL/test_results/. Every script writes into an output
directory (default: paper_outputs/ at the repository root), never into the paper sources.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "RL" / "test_results"
DATASETS = ROOT / "RL" / "fhe_rl" / "datasets"
DEFAULT_OUT = ROOT / "paper_outputs"

# ---- Result files used by the paper -------------------------------------------------------------
E2E_JOINT = RESULTS / "e2e_certified_2026-11-07" / "e2e_ALL.xlsx"            # joint agent, 4 budgets x 10 prefs
E2E_SEPARATED = RESULTS / "e2e_separated_2026-11-08" / "e2e_separated_ALL.xlsx"  # separated pipeline, B = 230
E2E_CHEHAB_RL = RESULTS / "original_agent_e2e_2026-11-07" / "e2e_original_ALL.xlsx"  # CHEHAB RL, no key pass
COYOTE = RESULTS / "coyote_results.csv"
ABLATION = RESULTS / "ablation_e2e_2026-11-09"                                 # constraint mechanisms
THRESHOLD_AGENT = RESULTS / "threshold_w0.9_2026-11-08"                        # near-threshold, agent side
THRESHOLD_E2E = RESULTS / "threshold_e2e_w0.9" / "threshold_e2e_ALL.xlsx"      # near-threshold, SEAL times
BISECTION_43 = RESULTS / "hpc_done" / "bisection_unified_19038297.xlsx"         # MO metrics, 37 of the 46
BISECTION_9 = RESULTS / "bisection_unified_missing_19348949.xlsx"               # MO metrics, the other 9

# ---- Column names of the end-to-end CSVs (scripts/run_benchmarks_unified.py) -------------------
EXEC = "circuit_execution_time (s)"
KEYS = "rotation_keys_size (MB)"
COMPILE = "compile_time (s)"
NOISE_LEFT = "Remaining_noise_budget"

FRESH_NOISE_BITS = 369          # noise budget of a fresh ciphertext (N = 16384, 128-bit security)
COYOTE_FAILED = ["sort_4", "tree_100-50-10", "tree_100-100-10"]   # Coyote exhausts the noise budget

# ---- Benchmark names ----------------------------------------------------------------------------
_RENAMES = {"hamming_distance": "hamming_dist", "linear_reg": "lin_reg", "matmul": "matrix_mul"}


def canonical(name):
    """One key per benchmark across all result files, e.g. box_blur_3, tree_100-50-10.

    Handles e2e names (tree_100-50_10_1), bisection names (tree_100-50-10_poly) and Coyote names
    (box_blur_3x3, dot_product_4x4_fully, max_3_packed_fully, matmul_3x3_fully, ...).
    """
    name = str(name).strip()
    m = re.fullmatch(r"tree_(\d+)-(\d+)[_-](\d+)(?:_1|_poly)?", name)
    if m:
        return f"tree_{m.group(1)}-{m.group(2)}-{m.group(3)}"
    name = re.sub(r"_(packed_)?fully$", "", name)
    name = re.sub(r"_(\d+)x\1$", r"_\1", name)
    for old, new in _RENAMES.items():
        if name.startswith(old + "_"):
            name = new + name[len(old):]
    return name


# Families in the order of the paper's bar charts, with their display names and whether the size
# is an image side (drawn as NxN).
FAMILIES = [
    ("max", "Maximum", False), ("sort", "Sort", False), ("box_blur", "Box Blur", True),
    ("lin_reg", "Lin. Reg.", False), ("hamming_dist", "Hamm. Dist.", False),
    ("dot_product", "Dot Product", False), ("poly_reg", "Poly. Reg.", False),
    ("l2_distance", "L2 Distance", False), ("gx_kernel", r"Sobel G$_x$", True),
    ("gy_kernel", r"Sobel G$_y$", True), ("roberts_cross", "Roberts Cross", True),
    ("matrix_mul", "Mat. Mul.", True),
]
TREES = ["50-50-5", "50-50-10", "100-50-5", "100-50-10", "100-100-5", "100-100-10"]

_SIZES = {"box_blur": [3, 4, 5], "gx_kernel": [3, 4, 5], "gy_kernel": [3, 4, 5], "roberts_cross": [3, 4, 5],
          "matrix_mul": [3, 4, 5], "dot_product": [4, 8, 16, 32], "hamming_dist": [4, 8, 16, 32],
          "l2_distance": [4, 8, 16, 32], "lin_reg": [4, 8, 16, 32], "poly_reg": [4, 8, 16, 32],
          "max": [3, 4, 5], "sort": [3, 4]}
SUITE46 = [f"{f}_{n}" for f, *_ in FAMILIES for n in _SIZES[f]] + [f"tree_{t}" for t in TREES]
assert len(SUITE46) == 46


def bar_label(key):
    """Axis label of a benchmark in the bar charts (as in the current paper figures)."""
    m = re.fullmatch(r"tree_(\d+)-(\d+)-(\d+)", key)
    if m:
        a, b, d = m.groups()
        return f"Tree {a}/{b}, d={d}"
    fam, size = key.rsplit("_", 1)
    disp, square = next((d, s) for f, d, s in FAMILIES if f == fam)
    return f"{disp} {size}×{size}" if square else f"{disp} {size}"


def suite_order(keys):
    """Sort benchmark keys in the order of SUITE46."""
    pos = {k: i for i, k in enumerate(SUITE46)}
    return sorted(keys, key=lambda k: pos.get(k, len(pos)))


# ---- Loading ------------------------------------------------------------------------------------
def load_e2e(path, budget=None, w_keys=None):
    """Rows of an e2e workbook (sheet all_runs) or CSV, with a canonical `key` column."""
    path = Path(path)
    df = pd.read_excel(path, sheet_name="all_runs") if path.suffix == ".xlsx" else pd.read_csv(path)
    df = df.copy()
    df["key"] = df["benchmark"].map(canonical)
    if "w_keys" in df:
        df["w_keys"] = df["w_keys"].astype(float).round(2)
    if budget is not None:
        df = df[df["budget"] == budget]
    if w_keys is not None:
        df = df[np.isclose(df["w_keys"], w_keys)]
    return df


def one_per_benchmark(df):
    if df["key"].duplicated().any():
        raise ValueError("several runs per benchmark: filter on budget and preference first")
    return df.set_index("key")


def load_coyote(path=COYOTE):
    df = pd.read_csv(path).rename(columns={"execution_time (s)": EXEC})
    df["key"] = df["benchmark"].map(canonical)
    for c in (EXEC, COMPILE, NOISE_LEFT):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("key")


def require(path, hint=""):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing input: {path}\n{hint}".rstrip())
    return path


# ---- Statistics ---------------------------------------------------------------------------------
def gmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean()))


def pct(x):
    return f"{100 * x:.1f}%"


# ---- Output -------------------------------------------------------------------------------------
def out_dirs(out):
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    return out


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "savefig.dpi": 300})
    return plt


def add_out_arg(ap):
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output directory; figures/ and tables/ are created in it (default: %(default)s)")
