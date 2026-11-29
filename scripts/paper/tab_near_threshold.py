#!/usr/bin/env python3
"""Table tab:near-threshold (tables/near_threshold.tex) and the numbers of Section evaluation:threshold.

Near-threshold benchmarks at w = [0.9, 0.1], on the programs whose input is within the budget.
  * Violations of the unconstrained agent: its final program without rollback (agent at budget
    9,000,000). The table pools B = 230 and 236 (40 programs). Source of the timed rows:
    RL/test_results/threshold_e2e_w0.9/threshold_e2e_ALL.xlsx.
  * The abstract/conclusion macros \\ResUnconstrViol* come from the agent-only run
    RL/test_results/threshold_w0.9_2026-11-08 (same programs and agent).
Columns: execution time = measured SEAL circuit time, mean; key size = mean; compilation time =
geometric mean; time reduction = mean over programs of 1 - t / t_input (circuit time).

    python scripts/paper/tab_near_threshold.py [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def row(x, kind, budgets, noise_col):
    inp = x["input"].set_index("dataset_line")
    a = x[kind].set_index("dataset_line").join(inp[[C.EXEC, "status", "initial_noise_est"]], rsuffix="_in")
    a = a[a.B.isin(budgets) & (a.initial_noise_est_in <= a.B)]
    t = a[a.status.eq("ok") & a.status_in.eq("ok")]
    return {"programs": len(a), "timed": len(t), "violations": 100 * (a[noise_col] > a.B).mean(),
            "exec": t[C.EXEC].mean(), "reduction": 100 * (1 - t[C.EXEC] / t[C.EXEC + "_in"]).mean(),
            "keys": t[C.KEYS].mean(), "compile": C.gmean(t[C.COMPILE])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    agent = pd.read_excel(C.require(C.THRESHOLD_AGENT / "eval_threshold_benchmarks_agent9000000_ALL.xlsx"),
                          sheet_name="all_results")
    w = agent[agent["Initial Noise (bits)"] <= agent.Budget]
    print("Agent-only run, unconstrained agent over the budget (\\ResUnconstrViolLowBudget for 230/236, "
          "\\ResUnconstrViolHighBudget for 369):")
    for b, g in w.groupby("Budget"):
        print(f"  B = {b}: {g['Agent Violated'].mean():.1%} of {len(g)} programs")
    print()

    x = pd.read_excel(C.require(C.THRESHOLD_E2E), sheet_name=None)
    rows = [("Unconstrained", row(x, "unconstrained_norollback", [230, 236], "agent_noise_est"))]
    rows += [(rf"\ToolName{{}} ($B={b}$)", row(x, "cmorl", [b], "safe_noise_est")) for b in (230, 236, 369)]
    df = pd.DataFrame({n: r for n, r in rows}).T
    print(df.round(3).to_string())
    unc = rows[0][1]
    if unc["timed"] < unc["programs"]:
        print(f"\nNOTE: {unc['programs'] - unc['timed']} programs of the unconstrained agent did not compile "
              "(see the README of threshold_e2e_w0.9); its time, key size and compile time are over the "
              f"{unc['timed']} others.")

    body = []
    for i, (name, r) in enumerate(rows):
        body.append(f"{name:<24} & {r['violations']:.1f} & {r['exec']:.2f} & {r['keys']:.1f} & {r['compile']:.1f} \\\\")
        if i == 0:
            body.append(r"\midrule")
    lines = [r"\begin{wraptable}{r}{0.5\columnwidth}", r"\centering", r"\vspace{-10pt}", r"\fontsizefortables",
             r"\setlength{\tabcolsep}{2.5pt}", "",
             r"\caption{The unconstrained agent and \ToolName{} on near-threshold benchmarks at "
             r"$\vec{w}=[0.9,0.1]^{\top}$. Exec.\ time: measured SEAL execution time, mean. Key size: mean; "
             r"compilation time: geometric mean.}",
             r"\label{tab:near-threshold}", r"\vspace{2pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccc}",
             r"\toprule",
             r"Agent & \shortstack{Violations\\(\%)} & \shortstack{Execution\\time (s)} & "
             r"\shortstack{Key size\\(MB)} & \shortstack{Compile\\time (s)} \\", r"\midrule",
             *body, r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{-8pt}", r"\end{wraptable}", ""]
    path = out / "tables" / "near_threshold.tex"
    path.write_text("\n".join(lines))
    print("\nText: execution time reduction vs. the input program: " + ", ".join(
        f"{n.replace(chr(92) + 'ToolName{}', 'Lagrangian')} {r['reduction']:.1f}%" for n, r in rows))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
