"""Revision R2 (ACAGS-D-26-00297): metric agreement, per-well error tails, per-fold averaging.

Reads only the released per-well sufficient statistics and writes Supplementary
Tables S12-S14 (tab_rankagree.tex, tab_tails.tex, tab_agg18.tex) plus a CSV of all cells.

Usage: python scripts/recompute_metrics_r2.py [results/revision_r1] [out_dir]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/revision_r1"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/revision_r2"
os.makedirs(OUT, exist_ok=True)

S = pd.read_csv(os.path.join(ROOT, "error_stats/wellwise_error_stats.csv"))
sig = pd.read_csv(os.path.join(ROOT, "error_stats/fold_train_sigma.csv"))
S = S.merge(sig[["well", "log", "sigma"]], on=["well", "log"])
S = S[(S.mask_seed == 0) & (S.n > 0)].copy()  # main tables: mask seed 0
K = ["method", "scenario", "init_seed"]

# pooled per-log R2, equal-weight mean over logs, mean over initialisation seeds (Eq. 2)
g = S.groupby(K + ["log"])[["n", "sum_y", "sum_y2", "sse"]].sum()
g["r2"] = 1 - g.sse / (g.sum_y2 - g.sum_y ** 2 / g.n)
r2bar = g.r2.groupby(K).mean().groupby(["method", "scenario"]).mean().rename("R2bar")

# per-fold (= per-well) R2bar
S["r2w"] = 1 - S.sse / (S.sum_y2 - S.sum_y ** 2 / S.n)
pf = S.groupby(K + ["well"]).r2w.mean().groupby(["method", "scenario", "well"]).mean()
pfs = pf.groupby(["method", "scenario"]).agg(perfold_mean="mean", perfold_median="median", perfold_min="min")

# per-well nRMSE (Eq. 3), mean over initialisation seeds
S["msen"] = S.sse / (S.n * S.sigma ** 2)
nr = np.sqrt(S.groupby(K + ["well"]).msen.mean()).groupby(["method", "scenario", "well"]).mean()
nq = nr.groupby(["method", "scenario"]).agg(
    nRMSE_med="median", nRMSE_p90=lambda x: x.quantile(0.9), nRMSE_max="max",
    n_gt1=lambda x: int((x > 1).sum()), n_wells="count")

T = pd.concat([r2bar, pfs, nq], axis=1).reset_index()
T.to_csv(os.path.join(OUT, "supp_metrics_18wells.csv"), index=False)

NM = {"mean": "MEAN", "locf": "LOCF", "rf": "RF", "xgb": "XGBoost", "mice": "MICE", "saits": "SAITS",
      "brits": "BRITS", "unet": "U-Net", "ae": "AE", "gnn": "GNN", "stgnn": "ST-GNN",
      "interp_linear": "Linear interp.", "ridge": "Ridge", "locf_win": "LOCF (window)",
      "gnn_noneigh": "GNN-noN", "stgnn_noneigh": "ST-GNN-noN"}
MAIN = ["mean", "locf", "rf", "xgb", "mice", "saits", "brits", "unet", "ae", "gnn", "stgnn"]
BASE = ["interp_linear", "ridge", "locf_win", "gnn_noneigh", "stgnn_noneigh"]
SC = ["single", "block", "profile", "blackout", "blackout_emp"]
tt = lambda s: r"\texttt{" + s.replace("_", r"\_") + "}"
num = lambda x: ("$-$" if x < 0 else "") + f"{abs(x):.2f}"

rows = [r"\begin{tabular}{@{}lccll@{}}", r"\toprule",
        r"Scenario & Methods & $\tau$ & Highest $\bar R^2$ & Lowest median nRMSE \\", r"\midrule"]
for sc in SC:
    for lab, ms in [("11 main", MAIN), ("11 main + 5", MAIN + BASE)]:
        t = T[(T.scenario == sc) & T.method.isin(ms)]
        tau = kendalltau(t.R2bar, -t.nRMSE_med).statistic
        rows.append(f"{tt(sc)} & {lab} & {tau:.2f} & {NM[t.loc[t.R2bar.idxmax(), 'method']]} & "
                    f"{NM[t.loc[t.nRMSE_med.idxmin(), 'method']]} \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_rankagree.tex"), "w").write("\n".join(rows) + "\n")

rows = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        "Method & " + " & ".join(tt(s) for s in SC) + r" \\", r"\midrule"]
for m in ["mean", "locf", "interp_linear", "mice", "saits", "unet", "ae", "stgnn_noneigh"]:
    cells = []
    for s in SC:
        r = T[(T.method == m) & (T.scenario == s)].iloc[0]
        cells.append(f"{r.nRMSE_med:.2f} / {r.nRMSE_p90:.2f} / {r.nRMSE_max:.2f} ({int(r.n_gt1)})")
    rows.append(NM[m] + " & " + " & ".join(cells) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_tails.tex"), "w").write("\n".join(rows) + "\n")

rows = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
        r"Method & Scenario & Per-fold mean & Per-fold median & Lowest fold & Pooled $\bar R^2$ \\", r"\midrule"]
for m, s in [("mean", "single"), ("mean", "block"), ("unet", "block"), ("mice", "block"),
             ("stgnn_noneigh", "block"), ("saits", "blackout"), ("interp_linear", "blackout"),
             ("mean", "blackout_emp")]:
    r = T[(T.method == m) & (T.scenario == s)].iloc[0]
    rows.append(f"{NM[m]} & {tt(s)} & {num(r.perfold_mean)} & {num(r.perfold_median)} & "
                f"{num(r.perfold_min)} & {num(r.R2bar)} \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_agg18.tex"), "w").write("\n".join(rows) + "\n")
print("written to", OUT)
