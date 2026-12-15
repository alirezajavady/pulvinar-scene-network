"""Loading helpers for thal_cortex_roi.py's results (imported by supp_table1_values.py and sigsubj_counts.py).

load(subj)   observed coupling of each thalamic source with each cortical area, and its shift null
lin(d, terms)  a weighted sum of area values (e.g. the equal-weight mean of a category's areas), observed and per shift
"""
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C

D = C.F1MM_OUT / "thal_cortex"
EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]


def load(s):
    d = np.load(D / f"{s}_a31.npz", allow_pickle=True)
    cols = [str(c) for c in d["cols"]]
    named = d["named"]
    return dict(cols=cols, seeds=[str(x) for x in d["seeds"]], obs=d["obs"], null=d["null_named"].astype(np.float64),
                ncols=[c for c, n in zip(cols, named) if n], nmean=d["null_mean"], nsd=d["null_sd"])


def lin(d, terms):
    """terms [(w, seed, col)] -> (obs, null[NPERM]) over named columns; None if a column is missing."""
    o, n = 0.0, 0.0
    for w, s, c in terms:
        if c not in d["ncols"]:
            return None
        i, j = d["seeds"].index(s), d["ncols"].index(c)
        o = o + w * d["obs"][i, d["cols"].index(c)]
        n = n + w * d["null"][:, i, j]
    return o, n
