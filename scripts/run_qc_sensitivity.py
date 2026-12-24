"""Sensitivity of the benchmark scores to the physical-bounds QC rule (revision R2, R1 comment 12).

Builds the dataset twice from the same LAS files, with and without the physical-bounds
rule of ``data.pipeline.BOUNDS``, and evaluates the CPU methods with the harness of the
paper (same folds, seeds and scenarios) on both.  Writes ``qc_sensitivity.csv``: pooled
per-log R2 and their mean by method, scenario and dataset.  No log value is written.

Usage::

    python scripts/run_qc_sensitivity.py --las data/las --out results/revision_r2/qc
"""
import argparse
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import wellog_imputation.data.pipeline as P  # noqa: E402
from wellog_imputation.evaluation.harness import run_model  # noqa: E402
from wellog_imputation.models.factory import factory  # noqa: E402

LOGS = ["GR", "RHOB", "NPHI"]


def build(las, out, bounds):
    saved = dict(P.BOUNDS)
    if not bounds:
        P.BOUNDS.update({k: (-np.inf, np.inf) for k in P.BOUNDS})
    try:
        P.build_dataset(las_dir=las, out_dir=out, verbose=False)
    finally:
        P.BOUNDS.clear(); P.BOUNDS.update(saved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--las", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="where to build the two datasets (not released)")
    ap.add_argument("--methods", default="mean,locf,interp_linear,ridge,knn,mice,xgb,xgb_miss")
    ap.add_argument("--empirical-reps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    work = a.work or tempfile.mkdtemp()
    rows = []
    for tag, bounds in (("with_qc", True), ("without_bounds", False)):
        d = os.path.join(work, tag); build(a.las, d, bounds)
        for m in a.methods.split(","):
            res = run_model(factory(m), m, seed=0, verbose=False, data_dir=d,
                            empirical_reps=a.empirical_reps)
            for sc, lg_pool in res["pool"].items():
                r2 = {}
                for lg in LOGS:
                    p = np.concatenate(lg_pool[lg]["p"]); t = np.concatenate(lg_pool[lg]["t"])
                    r2[lg] = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
                rows.append(dict(dataset=tag, method=m, scenario=sc, **{f"R2_{k}": v for k, v in r2.items()},
                                 R2bar=float(np.mean(list(r2.values())))))
            print(tag, m, flush=True)
    with open(os.path.join(a.out, "qc_sensitivity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
