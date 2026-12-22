"""Position-preserving empirical blackout (revision R2; Reviewer 1 comments 3, 4, 7, 9, 11).

``blackout_emp`` (revision R1) draws observed gap intervals (absent-log combination and
length) and places them uniformly inside the intact segments of the held-out well, so the
POSITION of the observed gaps is not preserved, whereas 100 of the 116 per-log gaps of
the corpus touch the top or bottom of the logged section.

``blackout_pos`` keeps the position class of each observed interval:

* the catalogue is rebuilt from ``well_logs.npz`` with the exact interval definition of
  :func:`wellog_imputation.data.pipeline.missingness_stats` (maximal intervals of constant
  non-empty absent set), and each interval gets a placement class from the well it was
  observed in: ``top`` (none of its absent logs is observed above it), ``bottom`` (none
  observed below), ``both`` (neither) or ``interior``;
* in the held-out well, each intact segment (GR, RHOB, NPHI all measured, at least one
  window long) receives one drawn interval per replicate, placed at the segment top for
  ``top`` intervals, at the bottom for ``bottom`` ones, over the whole segment for
  ``both`` and uniformly inside for ``interior`` ones.  For ``top`` (``bottom``) intervals
  the masked logs are also removed from the input above (below) the segment, which
  reproduces a logging run that does not reach that part of the well; for ``both`` they
  are removed from the whole well;
* scoring is on the masked positions of the segment only (where the measured value is
  known).  Every masked (interval, log) is labelled with the information actually left
  in the input: ``two_sided`` (the same log observed above and below), ``top_open`` (not
  observed above), ``bottom_open`` (not observed below) or ``none``.

Only the methods that run on CPU without training a network are evaluated here: MEAN,
whole-well LOCF and linear interpolation, ridge, kNN, MICE, XGBoost and missingness-aware
XGBoost, with the configurations of the main benchmark (:mod:`..models.factory`).
Masks come from a seeded generator shared by all methods.
"""
import numpy as np

__all__ = ["CODE_NAMES", "catalogue_with_position", "intact_segments", "draw_positional",
           "info_class"]

CODE_NAMES = ["GR", "RHOB", "NPHI"]
SCENARIO = "blackout_pos"
SEED_BASE = 1005          # next free entry after EVAL_SEED['blackout_emp'] = 1004


def catalogue_with_position(arrs):
    """Observed intervals of the triplet wells with their placement class.

    ``arrs``: list of (L, 3) arrays (GR, RHOB, NPHI; NaN where absent), in fold order.
    Returns a list of dicts: chans, key, length (samples), place, well index, start.
    The order of the entries is the order of ``missingness_real.json['intervals']``.
    """
    out = []
    for wi, A in enumerate(arrs):
        M = ~np.isfinite(A)
        code = M[:, 0] * 1 + M[:, 1] * 2 + M[:, 2] * 4
        L = len(code)
        change = np.flatnonzero(np.diff(code)) + 1
        bounds = np.concatenate(([0], change, [L]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            c = int(code[a])
            if c == 0:
                continue
            chans = [i for i in range(3) if c & (1 << i)]
            above = [np.isfinite(A[:a, i]).any() for i in chans]
            below = [np.isfinite(A[b:, i]).any() for i in chans]
            top, bot = not any(above), not any(below)
            place = "both" if (top and bot) else "top" if top else "bottom" if bot else "interior"
            out.append(dict(chans=chans, key="+".join(CODE_NAMES[i] for i in chans),
                            length=int(b - a), place=place, well=wi, start=int(a)))
    return out


def intact_segments(arr, min_len):
    """(start, end) of runs where the three logs are all finite, length >= min_len."""
    ok = np.all(np.isfinite(arr), axis=1).astype(np.int8)
    idx = np.flatnonzero(np.diff(np.concatenate(([0], ok, [0]))))
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def draw_positional(arr, segments, catalogue, rng):
    """One replicate: list of (seg, input array, scored mask (n,3), interval dict).

    Each segment is handled independently (its own copy of the input), as in
    ``blackout_emp``.
    """
    out = []
    for a, b in segments:
        iv = catalogue[int(rng.integers(len(catalogue)))]
        n = b - a
        Lm = min(iv["length"], n)
        place = iv["place"]
        if place == "interior":
            s = int(rng.integers(0, n - Lm + 1))
        elif place == "top":
            s = 0
        elif place == "bottom":
            s = n - Lm
        else:                       # both: the log is absent from the whole well
            s, Lm = 0, n
        m = np.zeros((n, 3), bool)
        m[s:s + Lm, iv["chans"]] = True
        Ain = arr.copy()
        Ain[a:b][m] = np.nan
        for c in iv["chans"]:
            if place in ("top", "both"):
                Ain[:a, c] = np.nan
            if place in ("bottom", "both"):
                Ain[b:, c] = np.nan
        out.append(((a, b), Ain, m, dict(iv, s=s, Lm=Lm)))
    return out


def info_class(Ain, a, s, Lm, c):
    """Information left for log ``c`` around a masked run [a+s, a+s+Lm)."""
    up = np.isfinite(Ain[:a + s, c]).any()
    dn = np.isfinite(Ain[a + s + Lm:, c]).any()
    return {(True, True): "two_sided", (False, True): "top_open",
            (True, False): "bottom_open", (False, False): "none"}[(bool(up), bool(dn))]


def distance_to_observed(Ain_col, idx):
    """Distance, in samples, from each index in ``idx`` to the nearest finite sample."""
    obs = np.flatnonzero(np.isfinite(Ain_col))
    if obs.size == 0:
        return np.full(len(idx), np.inf)
    pos = np.searchsorted(obs, idx)
    left = np.where(pos > 0, idx - obs[np.clip(pos - 1, 0, None)], np.inf)
    right = np.where(pos < obs.size, obs[np.clip(pos, None, obs.size - 1)] - idx, np.inf)
    return np.minimum(left, right).astype(float)
