"""Same-depth versus stratigraphically registered spatial baselines (revision R2, R1 comment 8).

The spatial models of the paper place every well on one grid of raw measured depth (MD), so
two wells are compared at the same MD whatever formation they cross there.  This script
re-runs the conventional spatial interpolators (IDW, nearest well, ordinary kriging) with
the SAME code, folds and masks, on a grid registered on a stratigraphic datum: each well's
depth axis is shifted so that its picked top of the Dogger falls on one common grid index
(relative depth = MD - MD_top).  Only the depth axis of the grid changes.

Inputs that are not redistributed (BRGM): the well-log data directory, the surface
coordinates (``--coords``: Name, Surf_LocX_L93, Surf_LocY_L93) and the datum picks
(``--tops``: well, top_md, one row per benchmark well).

Writes ``registered_spatial.csv`` (pooled per-log R2 by method, grid and scenario) and
``registered_spatial_wells.csv`` (per-well nRMSE), without any log value.

Usage::

    python scripts/run_registered_spatial.py --data data_clean --coords coords.csv \
        --tops tops_dogger.csv --sigma results/revision_r1/error_stats/fold_train_sigma.csv \
        --out results/revision_r2/registered
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import wellog_imputation.models.spatial as S  # noqa: E402

LOGS = ["GR", "RHOB", "NPHI"]
STEP = 0.1524


class RegisteredGrid(S.SpatialGrid):
    """SpatialGrid whose depth axis is MD minus each well's datum depth."""
    TOPS = {}

    def __init__(self, data_dir=None, coords_csv=None):
        data_dir = S.get_path("data_dir", data_dir)
        wl = np.load(os.path.join(data_dir, "well_logs.npz"), allow_pickle=True)
        with open(os.path.join(data_dir, "folds_loo.json")) as fh:
            folds = json.load(fh)
        self.wells = folds["wells"]
        arrs = {w: wl[w] for w in self.wells}
        rel0 = {w: arrs[w][0, 0] - self.TOPS[w] for w in self.wells}
        d0 = min(rel0.values())
        dmax = max(arrs[w][-1, 0] - self.TOPS[w] for w in self.wells)
        self.Dtot = int(round((dmax - d0) / STEP)) + 1
        self.d0 = d0
        G = np.full((len(self.wells), self.Dtot, 3), np.nan, np.float32)
        self.offset = {}
        for i, w in enumerate(self.wells):
            off = int(round((rel0[w] - d0) / STEP))
            self.offset[w] = off
            G[i, off:off + arrs[w].shape[0], :] = arrs[w][:, 1:4]
        self.G = G
        self.widx = {w: i for i, w in enumerate(self.wells)}
        self.P = S.load_coords(self.wells, coords_csv)
        self.A = S.build_adjacency(self.P)


def summarise(pool, scenarios, sigma):
    rows, wrows = [], []
    for sc in scenarios:
        r2 = {}
        msew = {}
        for lg in LOGS:
            p = np.concatenate(pool[sc][lg]["p"]); t = np.concatenate(pool[sc][lg]["t"])
            w = np.concatenate(pool[sc][lg]["w"])
            r2[lg] = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
            for wi in np.unique(w):
                s = w == wi
                msew.setdefault(int(wi), []).append(np.mean((p[s] - t[s]) ** 2) / sigma[(int(wi), lg)] ** 2)
        rows.append(dict(scenario=sc, **{f"R2_{k}": v for k, v in r2.items()}, R2bar=np.mean(list(r2.values()))))
        for wi, v in msew.items():
            wrows.append(dict(scenario=sc, fold=wi, nrmse=float(np.sqrt(np.mean(v)))))
    return rows, wrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--coords", required=True)
    ap.add_argument("--tops", required=True); ap.add_argument("--sigma", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="idw,nnwell,okrige")
    ap.add_argument("--empirical-reps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.tops) as fh:
        RegisteredGrid.TOPS = {r["well"]: float(r["top_md"]) for r in csv.DictReader(fh)}
    sigma = {}
    with open(a.sigma) as fh:
        for r in csv.DictReader(fh):
            sigma[(int(r["fold"]), r["log"])] = float(r["sigma"])
    original = S.SpatialGrid
    out, wout = [], []
    for kind in a.kinds.split(","):
        for reg in (False, True):
            S.SpatialGrid = RegisteredGrid if reg else original
            try:
                res = S.run_spatial(kind=kind, seed=0, verbose=False, data_dir=a.data,
                                    coords_csv=a.coords, empirical_reps=a.empirical_reps)
            finally:
                S.SpatialGrid = original
            scen = list(res["pool"])
            rows, wrows = summarise(res["pool"], scen, sigma)
            tag = "registered" if reg else "measured_depth"
            for r in rows:
                out.append(dict(method=kind, grid=tag, **r))
            for r in wrows:
                wout.append(dict(method=kind, grid=tag, **r))
            print(kind, tag, {r["scenario"]: round(r["R2bar"], 3) for r in rows}, flush=True)
    for name, data in (("registered_spatial.csv", out), ("registered_spatial_wells.csv", wout)):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()
