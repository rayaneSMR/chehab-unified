# Reproducing the paper's figures and tables

These scripts regenerate every data figure and table of the evaluation from the results committed under
`RL/test_results/`. They do not rerun any experiment. Each script also prints the numbers quoted in the text
(and the `\Res*` macros of `aggregated_results.tex`) that come from the same data.

```bash
conda activate chehabEnv            # pandas, numpy, matplotlib, openpyxl
scripts/paper/run_all.sh            # -> paper_outputs/{figures,tables}/ and paper_outputs/numbers.txt
python scripts/paper/<script>.py --out <dir>   # one item
```

Outputs go to `paper_outputs/` by default; copy them into the paper's `figures/` and `tables/` folders when needed.

| Paper item | Script | Data | Status |
|---|---|---|---|
| Fig. `exp-unified-vs-original` (`fig_keyselection.png`), Sec. 5.3.1 | `fig_keyselection.py` | `e2e_certified_2026-11-07` (B = 369, w = [0.9, 0.1]); `original_agent_e2e_2026-11-07` (CHEHAB RL, no pass) | **Partial:** the runs of CHEHAB RL with the pass (k = 1, 2, 3) are not in the repository. Pass them with `--pass k=<file>` |
| Fig. `exp-coyote` (`exp_coyote.pdf`), Sec. 5.3.2 | `fig_coyote.py` (draws with `scripts/plot_coyote_comparison.py`) | `e2e_certified_2026-11-07`, `coyote_results.csv` | Reproduced |
| Fig. `exp-joint-vs-separated` (`exp2_bench.png`), Sec. 5.3.3 | `fig_joint_vs_separated.py` | `e2e_certified_2026-11-07` (B = 230), `e2e_separated_2026-11-08` | Reproduced |
| Fig. `tradeoff-evolution` (`tradeoff-evolution.pdf`), Sec. 5.3.4 | `fig_tradeoff_evolution.py` (draws with `scripts/plot_tradeoff_evolution.py`) | `e2e_certified_2026-11-07` (B = 369) | Reproduced |
| Tab. `mo-quality`, `mo-quality-full` (appendix), `ablation-bisection` (appendix) | `tab_mo_quality.py` | `hpc_done/bisection_unified_19038297.xlsx` (37 of the 46) + `bisection_unified_missing_19348949.xlsx` (the other 9) | **Partial:** the second file (job 19348949, see `RL/test_results/mo_bisection_46_2026-11-11/README.md`) is only on the HPC. Without it the tables cover 37 benchmarks, whose per-benchmark rows match the paper |
| Fig. `threshold-noise` (`noise_distribution.png`) | `fig_noise_distribution.py` | `e2e_certified_2026-11-07`, `threshold_e2e_w0.9/threshold_e2e_ALL.xlsx` | Reproduced |
| Tab. `near-threshold`, Sec. 5.3.6 | `tab_near_threshold.py` | `threshold_e2e_w0.9/threshold_e2e_ALL.xlsx`; macros from `threshold_w0.9_2026-11-08` | Rows of Lagrangian reproduced. Unconstrained row: see below |
| Tab. `ablation-constraint`, Sec. 5.4.2 | `tab_ablation_constraint.py` | `ablation_e2e_2026-11-09` (+ `e2e_certified_2026-11-07` for Lagrangian with rollback) | Reproduced (identical .tex) |

The other tables (`table_motivation`, `motivation-l2`, `related_work`, `hyperparameters`) and figures (method diagrams)
are not computed from results.

## Known differences with the current paper

- **Unconstrained row of `tab:near-threshold`.** `threshold_e2e_ALL.xlsx` (commit `b259ebac`) has 5 programs that did not compile (`compile-failed`). The script gives 62.5 / 5.45 s / 16.6 MB / 20.1 s
  over the 35 others; the paper has 5.37 / 17.7 / 21.2. These values probably come from a rerun of the 5 programs after
  `55a2db2e` (constant folding), which is not committed. The violation rate (62.5%) and the 13.6% reduction match.
- **CHEHAB RL without the pass.** On the 45 benchmarks the data give 62% faster or as fast and 7% less execution time,
  as in the text, but 38% less rotation key size, against 40% in the text. The abstract macros (`\ResChehab*`: 63%, 9%, 35%)
  match the 46 benchmarks (63%, speedup 1.09x, 35%); `\ResChehabCompGeo` (14%) does not match: the data give a
  compilation time ratio of 0.40.
- **Joint vs. separated.** The rotation key size reduction (32%) is a ratio of means, not a geometric mean as the
  text says (a geometric mean of ratios is meaningless with 0-key circuits). The slowdown is 5.45%, which the text rounds to 6%.
