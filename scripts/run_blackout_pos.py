"""Run the position-preserving empirical blackout (revision R2) on the CPU methods.

Writes, into ``--out``:

* ``pos_records.csv``: one row per (method, mask seed, replicate, fold, segment, log) with
  the placement and information class, the masked length (m), the roughness of the
  measured log over the masked run, and the sufficient statistics of the errors
  (n, sum y, sum y^2, SSE, SAE).  No log value is written.
* ``pos_distance.csv``: the same statistics pooled by (method, fold, log, information
  class, distance to the nearest observed sample of the same log, binned).
* ``pos_catalogue.csv``: the observed intervals (combination, length, placement), no depth.

With ``--keep`` the true and predicted values of mask seed 0 are also saved (npz) for the
consistency figures; that file holds measured values and must NOT be released.

Usage::

    python scripts/run_blackout_pos.py --data data_clean --out results/revision_r2/positional
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wellog_imputation.evaluation.harness import ChannelScaler, load, training_mask  # noqa: E402
from wellog_imputation.evaluation.empirical import predict_segment  # noqa: E402
from wellog_imputation.evaluation.positional import (SEED_BASE, catalogue_with_position,  # noqa: E402
                                                     distance_to_observed, draw_positional,
                                                     info_class, intact_segments)
from wellog_imputation.models.factory import factory  # noqa: E402

STEP = 0.1524
LOGS = ["GR", "RHOB", "NPHI"]
DIST_EDGES_M = [0, 1, 10, 100, 1000, np.inf]
DIST_LABELS = ["<1", "1-10", "10-100", "100-1000", ">1000"]
WHOLE_WELL = {"locf", "interp_linear"}
#: Neural methods: trained as in the harness (mixed curriculum, seed 0) and evaluated through
#: overlapping windows of the segment (stride T/2), as in blackout_emp.
NEURAL = {"saits", "brits", "unet", "ae", "saits_mix", "brits_mix"}


def well_arrays(data_dir, wells):
    z = np.load(os.path.join(data_dir, "well_logs.npz"), allow_pickle=False)
    return [z[w][:, 1:4].astype(np.float64) for w in wells]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="mean,locf,interp_linear,ridge,knn,mice,xgb,xgb_miss")
    ap.add_argument("--mask-seeds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--keep", default="", help="npz path for seed-0 true/pred values")
    ap.add_argument("--epochs", type=int, default=100, help="neural methods only")
    ap.add_argument("--folds", default="", help="comma-separated fold indices (default: all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, wwin, folds = load(args.data)
    wells = folds["wells"]
    arrs = well_arrays(args.data, wells)
    cat = catalogue_with_position(arrs)
    with open(os.path.join(args.data, "missingness_real.json")) as fh:
        published = json.load(fh)["intervals"]
    assert [[c["key"], c["length"]] for c in cat] == published, "catalogue differs from missingness_real.json"
    with open(os.path.join(args.out, "pos_catalogue.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["combination", "length_m", "place"])
        for c in cat:
            w.writerow([c["key"], round(c["length"] * STEP, 2), c["place"]])

    methods = args.methods.split(",")
    rec_f = open(os.path.join(args.out, "pos_records.csv"), "w", newline="")
    rec = csv.writer(rec_f)
    rec.writerow(["method", "mask_seed", "rep", "fold", "well", "seg", "log", "place", "info",
                  "length_m", "roughness", "n", "sum_y", "sum_y2", "sse", "sae"])
    dist = {}
    keep = {}
    T = X.shape[1]
    fold_list = [int(x) for x in args.folds.split(",")] if args.folds else range(len(wells))
    for fk in fold_list:
        wid = f"W{fk + 1:02d}"
        tr = np.isin(wwin, folds["folds"][f"fold_{fk}"]["train"])
        sc = ChannelScaler().fit(X[tr])
        Ztr = sc.transform(X[tr])
        arr = arrs[fk]
        segs = intact_segments(arr, T)
        if not segs:
            continue
        # the same masks for every method: draw them once per fold
        draws = {}
        for ms in range(args.mask_seeds):
            rng = np.random.default_rng(SEED_BASE + ms * 100000 + fk)
            draws[ms] = [draw_positional(arr, segs, cat, rng) for _ in range(args.reps)]
        for meth in methods:
            t0 = time.time()
            if meth in NEURAL:
                model = factory(meth, epochs=args.epochs, seed=0)()
                Xin, Mtr = training_mask(Ztr, np.random.default_rng(0))
                model.fit(Xin, Ztr, Mtr)
            else:
                model = factory(meth)()
            if meth not in ("mean", "locf", "interp_linear") and meth not in NEURAL:
                Xin = Ztr
                if meth == "xgb_miss":
                    Xin, _ = training_mask(Ztr.copy(), np.random.default_rng(0))
                model.fit(Xin, Ztr, None)
            for ms, reps in draws.items():
                for r, items in enumerate(reps):
                    for si, ((a, b), Ain, m, iv) in enumerate(items):
                        Zin = sc.transform(Ain)
                        if meth in WHOLE_WELL:
                            pz = model.impute_well(Zin)[a:b]
                        elif meth in NEURAL:
                            pz = predict_segment(Zin[a:b].astype(np.float32), a,
                                                 lambda W, st: model.impute(W), T)
                        else:
                            pz = model.impute(Zin[a:b][None])[0]
                        pred = sc.inverse(pz)
                        true = arr[a:b]
                        for c in iv["chans"]:
                            mm = m[:, c]
                            y = true[mm, c]; e = pred[mm, c] - y
                            ic = info_class(Ain, a, iv["s"], iv["Lm"], c)
                            rough = (float(np.std(np.diff(y)) / sc.sd[c]) if y.size > 2 else np.nan)
                            rec.writerow([meth, ms, r, fk, wid, si, LOGS[c], iv["place"], ic,
                                          round(iv["Lm"] * STEP, 3), rough, int(y.size),
                                          float(y.sum()), float((y ** 2).sum()),
                                          float((e ** 2).sum()), float(np.abs(e).sum())])
                            idx = a + np.flatnonzero(mm)
                            dm = distance_to_observed(Ain[:, c], idx) * STEP
                            bins = np.digitize(dm, DIST_EDGES_M[1:-1])
                            for bi in np.unique(bins):
                                sel = bins == bi
                                lab = "none" if np.isinf(dm[sel]).all() else DIST_LABELS[bi]
                                k = (meth, fk, LOGS[c], ic, lab)
                                v = dist.setdefault(k, np.zeros(5))
                                v += [sel.sum(), y[sel].sum(), (y[sel] ** 2).sum(),
                                      (e[sel] ** 2).sum(), np.abs(e[sel]).sum()]
                            if args.keep and ms == 0:
                                kk = keep.setdefault(meth, {"true": [], "pred": [], "log": [], "fold": [],
                                                            "info": [], "rep": [], "seg": []})
                                kk["true"].append(y); kk["pred"].append(pred[mm, c])
                                kk["log"].append(np.full(y.size, c)); kk["fold"].append(np.full(y.size, fk))
                                kk["info"].append(np.full(y.size, ic)); kk["rep"].append(np.full(y.size, r))
                                kk["seg"].append(np.full(y.size, si))
            print(f"fold {fk:2d} {meth:14s} {time.time() - t0:6.1f}s", flush=True)
    rec_f.close()
    with open(os.path.join(args.out, "pos_distance.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "fold", "log", "info", "dist_m", "n", "sum_y", "sum_y2", "sse", "sae"])
        for (meth, fk, lg, ic, lab), v in sorted(dist.items()):
            w.writerow([meth, fk, lg, ic, lab, int(v[0])] + [float(x) for x in v[1:]])
    if args.keep:
        np.savez_compressed(args.keep, **{f"{m}__{k}": np.concatenate(v) for m, d in keep.items()
                                          for k, v in d.items()})


if __name__ == "__main__":
    main()
