#!/usr/bin/env python3
"""Table tab:ablation-constraint (tables/ablation_constraint_no_rollback.tex) and the numbers of
Section evaluation:ablation-constraint-mechanisms.

Six agents (ablation_e2e_2026-11-09), without and with safety rollback, at B = 230, 236, 369 and
w_exec = 1.0, 0.9, 0.6. The rollback runs of Lagrangian (Lag-PID + NATO-SC) are those of
e2e_certified_2026-11-07.

Each cell: execution time (geometric mean, s) and rotation key size (mean, MB) over the benchmarks
that start within the budget and compile and run for every agent in both modes.

    python scripts/paper/tab_ablation_constraint.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

AGENTS = [("unconstrained", "No constraint"), ("v4_mb", "Margin barrier"), ("v4_nmask", "Noise masking"),
          ("v4_mb_film", "Margin barrier + FiLM"), ("v5_focops", "FOCOPS + NATO-SC"),
          ("cmorl", r"Lag-PID + NATO-SC (\ToolName{})")]
MODES = ["no_rollback", "rollback"]
W_KEYS = [0.0, 0.1, 0.4]
BUDGETS = [230, 236, 369]


def load(mode, agent):
    if mode == "rollback" and agent == "cmorl":
        d = C.load_e2e(C.require(C.E2E_JOINT))
        d = d[d.budget.isin(BUDGETS) & d.w_keys.isin(W_KEYS)]
    else:
        d = C.load_e2e(C.require(C.ABLATION / mode / agent / "e2e_ALL.xlsx"))
    return d.set_index(["budget", "w_keys", "key"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)
    data = {(m, a): load(m, a) for m in MODES for a, _ in AGENTS}

    # violations without rollback (agent's final program over the budget, programs that start within it)
    print("Runs over the budget without rollback (estimated noise of the agent's final program):")
    for a, label in AGENTS:
        d = data[("no_rollback", a)]
        within = d.initial_noise_est <= d.index.get_level_values("budget")
        violated = d.agent_violated.fillna(False).astype(bool)
        print(f"  {label:<34} {int((violated & within).sum())} / {int(within.sum())}")
    for a, label in AGENTS:
        d = data[("rollback", a)]
        b = d.index.get_level_values("budget")
        over = ((d.initial_noise_est <= b) & (d.safe_noise_est > b)).sum()
        print(f"  with rollback, {label:<20} {int(over)} over the budget")

    cells, counts = {}, {}
    for wk in W_KEYS:
        for b in BUDGETS:
            common = None
            for d in data.values():
                g = d.xs((b, wk), level=("budget", "w_keys"))
                ok = set(g.index[(g.status == "ok") & (g.initial_noise_est <= b)])
                common = ok if common is None else common & ok
            common = sorted(common)
            counts[(wk, b)] = len(common)
            for (m, a), d in data.items():
                g = d.xs((b, wk), level=("budget", "w_keys")).loc[common]
                cells[(m, a, wk, b)] = (C.gmean(g[C.EXEC]), g[C.KEYS].mean())
    print("\nBenchmarks per column: " + ", ".join(f"w_exec={1 - wk:.1f}/B={b}: {n}" for (wk, b), n in counts.items()))

    def row(a, label, i, fmt):
        vals = [f"{fmt(cells[('no_rollback', a, wk, b)][i])}/{fmt(cells[('rollback', a, wk, b)][i])}"
                for wk in W_KEYS for b in BUDGETS]
        return f"{label} & " + " & ".join(vals) + r" \\"

    lines = [r"\begin{table*}[!t]", r"\centering", r"\fontsizefortables", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Execution time (geometric mean, s) and rotation key size (average, MB) of the constraint "
             r"mechanisms, without/with safety rollback, for each preference $w_{\mathrm{exec}}$ and noise budget $B$ "
             r"(in bits), measured with SEAL. Each column averages over the benchmarks that start within the budget "
             rf"and compile for every mechanism ({min(counts.values())}--{max(counts.values())} of 46).}}",
             r"\label{tab:ablation-constraint}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lccccccccc}",
             r"\toprule",
             r"& \multicolumn{3}{c}{$w_{\mathrm{exec}} = 1.0$} & \multicolumn{3}{c}{$w_{\mathrm{exec}} = 0.9$} "
             r"& \multicolumn{3}{c}{$w_{\mathrm{exec}} = 0.6$} \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
             r"Mechanism & 230 & 236 & 369 & 230 & 236 & 369 & 230 & 236 & 369 \\", r"\midrule"]
    for i, title, fmt in ((0, "Execution time (s)", lambda v: f"{v:.3f}"), (1, "Rotation key size (MB)", lambda v: f"{v:.1f}")):
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{title}}}}} \\")
        for a, label in AGENTS:
            if a == "cmorl":
                lines.append(r"\cmidrule(lr){1-10}")
            lines.append(row(a, label, i, fmt))
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}", ""]
    path = out / "tables" / "ablation_constraint_no_rollback.tex"
    path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {path}")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    np.seterr(all="ignore")
    main()
