"""Values of Supplementary Table 1, also used by Figure 1B-C.

    python analysis/2_correlation/supp_table1_values.py   -> {OUT}/paper_tables/supp_table1.json

Part a: coupling r of each thalamic region with each cortical area (early, faces, OFA, FFA, bodies, EBA, FBA, scene,
OPA, PPA, RSC; categories = the equal-weight mean of their areas), from thal_cortex_roi.py. Part b: unique coupling
(noise-corrected partial r), from partial_extra.py. For each value: mean of 8 participants with its 95 % CI, and t(7)
of the observed value minus each participant's null mean, BH-FDR within each part.
"""
import json
import numpy as np
from scipy import stats
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
import thal_cortex_roi_load as A

OUT = C.F1MM_OUT
SUBJ = list(C.F1MM_SESSIONS)
ST = ["LGN", "vPul", "dlPul", "dmPul"]
TC = stats.t.ppf(.975, 7)
AREAS = {"early": A.EARLY, "OFA": ["OFA"], "FFA": ["FFA-1", "FFA-2"], "EBA": ["EBA"], "FBA": ["FBA-1", "FBA-2"],
         "OPA": ["OPA"], "PPA": ["PPA"], "RSC": ["RSC"]}
GROUPS = {"faces": ["OFA", "FFA"], "bodies": ["EBA", "FBA"], "scene": ["OPA", "PPA", "RSC"]}
UNIQUE = [("u_early|scene", "early"), ("u_scene:scene", "scene"), ("u_scene:OPA", "OPA"), ("u_scene:PPA", "PPA"),
          ("u_scene:RSC", "RSC")]


def stat(o, n):
    o, n = np.asarray(o, float), np.asarray(n, float); d = o - n
    t, p = stats.ttest_1samp(d, 0); m = o.mean(); se = o.std(ddof=1) / np.sqrt(8)
    return [m, m - TC * se, m + TC * se, t, p, int((d > 0).sum())]


def bh(res, keys):
    p = np.array([res[k][4] for k in keys]); o = np.argsort(p); r = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty_like(p); q[o] = np.minimum(r, 1)
    return dict(zip(keys, q))


def main():
    D = {s: A.load(s) for s in SUBJ}
    RES = {}
    for g in ST:                                           # part a: coupling r (thal_cortex_roi.py)
        val = {}
        for nm, rois in AREAS.items():
            o, n = [], []
            for s in SUBJ:
                d = D[s]; pres = [r for r in rois if f"{r}/both" in d["ncols"]]
                if not pres:
                    o.append(np.nan); n.append(np.nan); continue
                ob, nl = A.lin(d, [(1 / len(pres), f"{g}_both", f"{r}/both") for r in pres])
                o.append(float(ob)); n.append(float(np.mean(nl)))
            val[nm] = (np.array(o), np.array(n))
        for nm in AREAS:
            RES[f"raw {g} {nm}"] = stat(*val[nm])
        for gn, members in GROUPS.items():                 # equal weight per area
            o = np.nanmean([val[a][0] for a in members], 0); n = np.nanmean([val[a][1] for a in members], 0)
            RES[f"raw {g} {gn}"] = stat(o, n)
    for g in ST:                                           # part b: unique (noise-corrected partial r)
        for meas, nm in UNIQUE:
            o, n = [], []
            for s in SUBJ:
                with np.load(OUT / "partial" / "extra" / f"{s}_extra.npz", allow_pickle=True) as z:
                    i, j = list(z["series"]).index(f"{g}_both"), list(z["measures"]).index(meas)
                    o.append(float(z["obs"][i, j])); n.append(float(z["null_mean"][i, j]))
            RES[f"uniq {g} {nm}"] = stat(o, n)
    Q = {}
    Q.update(bh(RES, [k for k in RES if k.startswith("raw")]))
    Q.update(bh(RES, [k for k in RES if k.startswith("uniq")]))
    (OUT / "paper_tables").mkdir(parents=True, exist_ok=True)
    json.dump({k: list(map(float, v)) + [float(Q[k])] for k, v in RES.items()},
              open(OUT / "paper_tables" / "supp_table1.json", "w"))
    for k in ("raw LGN faces", "raw LGN bodies", "raw LGN scene", "raw vPul faces", "raw dlPul bodies"):
        print(k, [round(x, 4) for x in RES[k]])
    print("->", OUT / "paper_tables" / "supp_table1.json")


if __name__ == "__main__":
    main()
