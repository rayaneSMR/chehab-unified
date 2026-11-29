#!/usr/bin/env python3
"""Tables tab:mo-quality (tables/mo_quality.tex), tab:mo-quality-full (tables/mo_quality_full.tex) and
tab:ablation-bisection (tables/ablation_bisection.tex), with the numbers of Sections
evaluation:mo-quality and appendix:bisection.

Inputs: two bisection runs of the joint agent with the same settings (10 grid preferences
w_ops = 0.1 ... 1.0, bisection depth 3, budgets 230, 236, 369, 9,000,000):
  * job 19038297 (RL/test_results/hpc_done/bisection_unified_19038297.xlsx), on
    RL/fhe_rl/datasets/benchmarks.txt; 37 of the 46 benchmarks (the synthetic programs and the
    sizes outside the suite are dropped);
  * job 19348949 (RL/test_results/bisection_unified_missing_19348949.xlsx), on the other 9:
    Gy 3-5, Roberts Cross 3-5, Mat. Mul. 5, Tree 100-50-10, Tree 100-100-10.
Without the second file, the tables are written for the 37 benchmarks and a warning is printed.

Indicators: functions of scripts/recompute_mo_metrics.py. Normalization per benchmark over its
feasible probes of all budgets and both phases: T = (C_exec - T_min) / (T_max - T_min), T_max = cost
of the input program; K = C_keys / K_max. Grid front: the 10 grid preferences; full front: grid +
bisection, with the same normalization.

    python scripts/paper/tab_mo_quality.py [--run9 <xlsx>] [--out paper_outputs]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402
from recompute_mo_metrics import expected_utility, hypervolume, pareto, sparsity  # noqa: E402

FAMILIES = [("dot_product", "Dot Product", "Dot Product"), ("l2_distance", "L2 Dist.", "L2 Dist."),
            ("hamming_dist", "Hamm. Dist.", "Hamm. Dist."), ("lin_reg", "Linear Reg.", "Linear Reg."),
            ("poly_reg", "Poly. Reg.", "Poly. Reg."), ("matrix_mul", "Mat. Mul.", "Mat. Mul."),
            ("box_blur", "Box Blur", "Box Blur"), ("gx_kernel", "Gx", "Gx"), ("gy_kernel", "Gy", "Gy"),
            ("roberts_cross", "Rob. Cross", "Rob. Cross"), ("max", "Max", "Max"), ("sort", "Sort", "Sort"),
            ("tree", "Tree", "Tree")]
REPORT_BUDGET = 369


def family(key):
    return next(i for i, (p, *_) in enumerate(FAMILIES) if key.startswith(p))


def appendix_label(key):
    if key.startswith("tree_"):
        return "Tree " + key[len("tree_"):]
    fam, n = key.rsplit("_", 1)
    return f"{FAMILIES[family(key)][2]} ($N{{=}}{n}$)"


def load_probes(run9):
    p = pd.read_excel(C.require(C.BISECTION_43), sheet_name="probes")
    exprs = [l.strip() for l in open(C.DATASETS / "benchmarks.txt") if l.strip()]
    names = pd.read_excel(C.DATASETS / "benchmarks_names.xlsx")
    by_expr = {str(e).strip(): n for n, e in zip(names["Name"], names["Expression"])}
    p["key"] = p["Expression"].map({f"expr_{i}": by_expr.get(e) for i, e in enumerate(exprs)})
    p = p[p["key"].notna()]
    p["key"] = p["key"].map(C.canonical)
    parts = [p]
    if run9:
        q = pd.read_excel(C.require(run9), sheet_name="probes")
        q["key"] = q["Expression"].map(C.canonical)
        dup = set(q.key) & set(p.key)
        if dup:
            raise SystemExit(f"benchmarks in both runs: {sorted(dup)}")
        parts.append(q)
    probes = pd.concat(parts, ignore_index=True)
    probes = probes[probes.key.isin(C.SUITE46)]
    missing = sorted(set(C.SUITE46) - set(probes.key))
    if missing:
        print(f"WARNING: {len(missing)} of the 46 benchmarks have no bisection result: {', '.join(missing)}\n"
              f"         Pass --run9 {C.BISECTION_9.relative_to(C.ROOT)} (job 19348949, on the HPC) to reproduce "
              "the paper's tables.\n")
    return probes


def front(g, t_min, t_max, k_max):
    span = max(t_max - t_min, 1e-9)
    pts = [((t - t_min) / span, k / k_max if k_max > 0 else 0.0)
           for t, k in zip(g["final_exec_cost"], g["final_keys_cost"])]
    f = pareto(pts)
    if not f:
        return dict(IC=0, HV=float("nan"), SP=float("nan"), EU=float("nan"))
    return dict(IC=len(f), HV=hypervolume(f), SP=sparsity(f), EU=expected_utility(f))


def compute(probes):
    rows = []
    for key, g_all in probes.groupby("key"):
        feas = g_all[g_all["feasible"].astype(bool)]
        if feas.empty:
            continue
        t_max = float(g_all["Initial Ops"].iloc[0])
        t_min = float(feas["final_exec_cost"].min())
        k_max = float(feas["final_keys_cost"].max())
        for budget, g in g_all.groupby("Budget"):
            f = g[g["feasible"].astype(bool)]
            row = {"Budget": int(budget), "key": key, "grid probes": int((g.phase == "grid").sum()),
                   "bisection probes": int((g.phase == "bisection").sum())}
            for tag, sub in (("grid", f[f.phase == "grid"]), ("full", f)):
                row.update({f"{k} {tag}": v for k, v in front(sub, t_min, t_max, k_max).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def tex_family(per, n):
    s = per[per.Budget == REPORT_BUDGET].assign(fam=lambda d: d.key.map(family))
    body = []
    for i, g in s.groupby("fam"):
        body.append(f"{FAMILIES[i][1]} & {len(g)} & {g['IC full'].mean():.1f} & {g['HV full'].mean():.2f} & "
                    f"{g['SP full'].mean():.2f} & {g['EU full'].mean():.2f} \\\\")
    body += [r"\midrule", f"All benchmarks & {n} & {s['IC full'].mean():.1f} & {s['HV full'].mean():.2f} & "
             f"{s['SP full'].mean():.2f} & {s['EU full'].mean():.2f} \\\\"]
    return "\n".join([
        r"\begin{wraptable}{r}{0.48\linewidth}", r"\vspace{-6pt}", r"\centering", r"\fontsizefortables",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.9}",
        rf"\caption{{Multi-objective metrics per benchmark family, for a noise budget of $B = {REPORT_BUDGET}$ bits. "
        r"IC: cardinality; HV: hypervolume; SP: sparsity; EU: expected utility. Per-benchmark values are in "
        r"Appendix~\ref{sec:appendix:mo-quality}.}",
        r"\label{tab:mo-quality}", r"\adjustbox{max width=\linewidth}{%", r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Benchmark family & \#Inst. & IC$\uparrow$ & HV$\uparrow$ & SP$\downarrow$ & EU$\downarrow$ \\", r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{-8pt}", r"\end{wraptable}", ""])


def tex_full(per):
    s = per[per.Budget == REPORT_BUDGET].set_index("key")
    keys = [k for k in C.SUITE46 if k in s.index]
    keys = sorted(keys, key=lambda k: (family(k), C.SUITE46.index(k)))
    half = (len(keys) + 1) // 2
    head = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r"Benchmark & IC$\uparrow$ & HV$\uparrow$ & SP$\downarrow$ & EU$\downarrow$ \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]

    def part(ks):
        return head + [f"{appendix_label(k)} & {int(s.at[k, 'IC full'])} & {s.at[k, 'HV full']:.4f} & "
                       f"{s.at[k, 'SP full']:.4f} & {s.at[k, 'EU full']:.4f} \\\\" for k in ks] + tail
    return "\n".join([
        r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}\frenchspacing",
        rf"\caption{{Multi-objective metrics for each benchmark, for a noise budget $B = {REPORT_BUDGET}$ bits. The "
        r"frontier of each benchmark contains the non-dominated circuits of the preference grid and of the bisection "
        r"search. IC: cardinality; HV: hypervolume; SP: sparsity; EU: expected utility.}",
        r"\label{tab:mo-quality-full}", *part(keys[:half]), r"\hfill", *part(keys[half:]), r"\end{table}",
        r"\shrink[0.5]", ""])


def ablation(per):
    g = per.groupby("Budget")
    a = pd.DataFrame({"n": g.size(), "grid probes": g["grid probes"].sum(), "bisection probes": g["bisection probes"].sum()})
    for m in ("IC", "HV", "SP", "EU"):
        for tag in ("grid", "full"):
            a[f"{m} {tag}"] = g[f"{m} {tag}"].mean()
    return a


def tex_ablation(a, n):
    body = []
    for i, (b, r) in enumerate(a.iterrows()):
        label = r"$\infty$" if b == 9000000 else str(b)
        if i:
            body.append(r"\midrule")
        body.append(rf"\multirow{{2}}{{*}}{{{label}}} & Grid      & {int(r['grid probes'])} & {r['IC grid']:.2f} & "
                    f"{r['HV grid']:.4f} & {r['SP grid']:.4f} & {r['EU grid']:.4f} \\\\")
        body.append(f"{'':<{len(label) + 16}} & + bisect. & {int(r['grid probes'] + r['bisection probes'])} & "
                    f"{r['IC full']:.2f} & {r['HV full']:.4f} & {r['SP full']:.4f} & {r['EU full']:.4f} \\\\")
    return "\n".join([
        r"\begin{wraptable}{r}{0.54\columnwidth}", r"\vspace{-10pt}", r"\centering", r"\fontsizefortables",
        r"\setlength{\tabcolsep}{0pt}", r"\renewcommand{\arraystretch}{0.95}",
        rf"\caption{{Metrics averaged over {n} benchmarks for grid alone vs.\ grid + bisection. Probes: runs per noise budget B.}}",
        r"\label{tab:ablation-bisection}", r"\vspace{2pt}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}clccccc}",
        r"\toprule", r"$B$ (bits) & Frontier & Probes & IC $\uparrow$ & HV $\uparrow$ & SP $\downarrow$ & EU $\downarrow$ \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tabular*}", r"\vspace{-8pt}", r"\end{wraptable}", ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_out_arg(ap)
    ap.add_argument("--run9", default=str(C.BISECTION_9) if C.BISECTION_9.exists() else None,
                    help="bisection run on the 9 benchmarks missing from job 19038297")
    args = ap.parse_args()
    out = C.out_dirs(args.out)

    per = compute(load_probes(args.run9))
    n = per.key.nunique()
    a = ablation(per)
    files = {"mo_quality.tex": tex_family(per, n), "mo_quality_full.tex": tex_full(per),
             "ablation_bisection.tex": tex_ablation(a, n)}
    for name, text in files.items():
        (out / "tables" / name).write_text(text)

    s = per[per.Budget == REPORT_BUDGET]
    print(f"{n} benchmarks. At B = {REPORT_BUDGET}: mean IC {s['IC full'].mean():.2f}, mean HV {s['HV full'].mean():.2f}")
    pd.set_option("display.width", 200)
    print("\nBisection ablation (means over benchmarks):")
    print(a.round(4).to_string())
    extra = 100 * a["bisection probes"] / a["grid probes"]
    sp = 100 * (1 - a["SP full"] / a["SP grid"])
    print(f"\nText of the bisection ablation: {extra.min():.0f}% to {extra.max():.0f}% more policy runs; "
          f"{(a['IC full'] - a['IC grid']).min():.2f} to {(a['IC full'] - a['IC grid']).max():.2f} more circuits per "
          f"benchmark; sparsity -{sp.min():.0f}% to -{sp.max():.0f}%; HV gain at most "
          f"{(a['HV full'] - a['HV grid']).max():.3f}; EU at B = 369: {a.at[369, 'EU grid']:.3f} -> {a.at[369, 'EU full']:.3f}")
    print(f"wrote {', '.join(str(out / 'tables' / f) for f in files)}")


if __name__ == "__main__":
    main()
