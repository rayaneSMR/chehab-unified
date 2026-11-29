#!/usr/bin/env python3
"""Threshold stress test figure: CMO-RL vs. the same agent run unconstrained (budget 9M).

Reads the merged eval workbooks of RL/test_results/threshold_w0.9_2026-11-08/ and plots, for the
programs that start within the budget, at each budget:
  (a) share of programs whose raw agent output exceeds the budget (before rollback)
  (b) execution cost reduction after rollback (%)

Usage:
  python scripts/plot_threshold_results.py RL/test_results/threshold_w0.9_2026-11-08 \
      --out <paper>/figures/threshold_results.pdf
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AGENTS = [("CMO-RL", "eval_threshold_benchmarks_ALL.xlsx", "#2166ac", None),
          ("Unconstrained", "eval_threshold_benchmarks_agent9000000_ALL.xlsx", "#b2182b", "///")]


def summarize(path):
    d = pd.read_excel(path, "all_results")
    rows = {}
    for b, g in d.groupby("Budget"):
        w = g[g["Initial Noise (bits)"] <= b]
        rows[int(b)] = (100 * w["Agent Violated"].mean(), w["Safe Cost Reduction (%)"].mean(),
                        int(w["Safe Violated"].sum()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results_dir")
    p.add_argument("--out", default="threshold_results.pdf")
    args = p.parse_args()

    data = {name: summarize(os.path.join(args.results_dir, f)) for name, f, _, _ in AGENTS}
    budgets = sorted(next(iter(data.values())))
    for name, rows in data.items():
        for b in budgets:
            v, cr, after = rows[b]
            print(f"{name:14s} B={b}: over budget before rollback {v:.1f}%, after {after}, "
                  f"cost reduction after rollback {cr:.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    width = 0.36
    x = range(len(budgets))
    panels = [(0, "Over budget before rollback (%)"), (1, "Cost reduction after rollback (%)")]
    for ax, (k, ylabel) in zip(axes, panels):
        for i, (name, _, color, hatch) in enumerate(AGENTS):
            vals = [data[name][b][k] for b in budgets]
            pos = [xi + (i - 0.5) * width for xi in x]
            bars = ax.bar(pos, vals, width - 0.03, color=color, hatch=hatch,
                          edgecolor="white", linewidth=0.5, label=name)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7, color="#333333")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"B = {b}" for b in budgets])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(data[n][b][k] for n in data for b in budgets) * 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
