# Revision R2 (ACAGS-D-26-00297) — derived results

Aggregated over wells; no log value, depth, well name or per-interval statistic.

| folder / file | produced by | content |
|---|---|---|
| `metrics/supp_metrics_18wells.csv`, `metrics/supp_rank_agreement_18wells.csv` | `scripts/recompute_metrics_r2.py` (from `results/revision_r1/error_stats/`) | pooled per-log R2 vs per-well nRMSE, rank agreement, per-well error tails, per-fold averaging (Supplementary Tables S12–S14) |
| `positional/pos_catalogue.csv` | `scripts/run_blackout_pos.py` | observed intervals: absent-log combination, length (m), placement class (top / bottom / both / interior); same order as `missingness_real.json` |
| `positional/pos_by_info.csv`, `pos_tests.csv`, `pos_by_length.csv`, `pos_by_distance.csv`, `pos_consistency.csv` | analysis of the `run_blackout_pos.py` outputs (CPU methods; `pos_by_info.csv` and `pos_tests.csv` also include AE, run with `--methods ae`) | scenario `blackout_pos`: scores by information class, Holm-adjusted Wilcoxon tests, error by gap length and by distance to the nearest measured sample, density–neutron consistency |
| `tab_*.tex` | the above | LaTeX tables of the revised manuscript |

`run_blackout_pos.py` also writes `pos_records.csv` and `pos_distance.csv` (per-interval error statistics) and, with `--keep`, measured and imputed values; these stay local (`.gitignore`) unless BRGM approves their release.
