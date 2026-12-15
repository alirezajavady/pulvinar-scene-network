"""The n/8 of the text: how many participants are significant on their own for each effect.

    python analysis/5_participant_significance/sigsubj_counts.py [fig1 fig1c fig1d fig2 cf net]   -> {OUT}/sigsubj/

n/8 = the participants whose observed value is significantly above their own null distribution: one-sided
p = (1 + #{null >= observed}) / (1 + number of shifts) < 0.05.
    fig1   Figure 1B, coupling with categories and areas (thal_cortex_roi.py null, 10,000 shifts)
    fig1c  Figure 1C, unique coupling (partial_extra.py, 1,000 shifts)
    fig1d  Figure 1D, drop from r to partial r (partial_early.py, 1,000 shifts)
    fig2   Figure 2, mean voxel r / partial r of each region and of each 2-mm z bin, recomputed with 1,000 shifts of the
           voxels' image order (observed values checked against partial_early_maps.py)
    cf     Figure 3, share of each region's voxels won by each category vs the 100 shifts
    net    Figure 4, drop after removing each thalamic region (cc_partial_thal.py null) or the third scene area (its
           signal shifted in the same way, 1,000 shifts)
"""
import csv, itertools, sys, time
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT
SD = OUT / "sigsubj"
SUBJ = list(C.F1MM_SESSIONS)
ST = ["LGN", "vPul", "dlPul", "dmPul"]
ALPHA = 0.05


def pone(obs, null):
    """one-sided permutation p of obs against a null sample (larger = more extreme)."""
    null = np.asarray(null, float)
    return (1 + int((null >= obs).sum())) / (1 + null.size)


def write(name, rows):
    SD.mkdir(parents=True, exist_ok=True)
    with open(SD / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"-> {SD / (name + '.csv')} ({len(rows)} rows)", flush=True)


def summarize(rows, keys):
    """-> list of dict: keys + n_sig (p < .05), n_pos (obs > null mean) over participants."""
    out = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        o = out.setdefault(k, dict(zip(keys, k), n_sig=0, n_pos=0, n=0, subj_sig=[]))
        o["n"] += 1; o["n_sig"] += int(r["p"] < ALPHA); o["n_pos"] += int(r["obs"] > r["null_mean"])
        if r["p"] < ALPHA:
            o["subj_sig"].append(r["subj"][-2:])
    res = []
    for o in out.values():
        o["subj_sig"] = " ".join(o["subj_sig"]); res.append(o)
    return res


# ------------------------------------------------------------------------------------------------ Fig 1B
def fig1():
    import thal_cortex_roi_load as A
    AREAS = {"early": A.EARLY, "OFA": ["OFA"], "FFA": ["FFA-1", "FFA-2"], "EBA": ["EBA"], "FBA": ["FBA-1", "FBA-2"],
             "OPA": ["OPA"], "PPA": ["PPA"], "RSC": ["RSC"]}
    GROUPS = {"faces": ["OFA", "FFA"], "bodies": ["EBA", "FBA"], "scene": ["OPA", "PPA", "RSC"]}
    rows = []
    for s in SUBJ:
        d = A.load(s)
        for g in ST:
            val = {}
            for nm, rois in AREAS.items():
                pres = [r for r in rois if f"{r}/both" in d["ncols"]]
                if not pres:
                    continue
                ob, nl = A.lin(d, [(1 / len(pres), f"{g}_both", f"{r}/both") for r in pres])
                val[nm] = (float(ob), np.asarray(nl, float))
            groups = dict(val)
            for gn, mem in GROUPS.items():
                mem = [m for m in mem if m in val]
                groups[gn] = (float(np.mean([val[m][0] for m in mem])), np.mean([val[m][1] for m in mem], 0))
            for nm, (o, nl) in groups.items():
                rows.append(dict(subj=s, structure=g, region=nm, obs=o, null_mean=float(nl.mean()), p=pone(o, nl),
                                 nperm=nl.size))
    write("fig1_subject", rows)
    write("fig1", summarize(rows, ["structure", "region"]))


def fig1c():
    rows = []
    meas = {"early": "u_early|scene", "scene": "u_scene:scene", "OPA": "u_scene:OPA", "PPA": "u_scene:PPA",
            "RSC": "u_scene:RSC"}
    for s in SUBJ:
        with np.load(OUT / "partial" / "extra" / f"{s}_extra.npz", allow_pickle=True) as z:
            for g in ST:
                i = list(z["series"]).index(f"{g}_both")
                for nm, m in meas.items():
                    j = list(z["measures"]).index(m)
                    rows.append(dict(subj=s, structure=g, region=nm, obs=float(z["obs"][i, j]),
                                     null_mean=float(z["null_mean"][i, j]), p=float(z["p"][i, j]), nperm=1000))
    write("fig1c_subject", rows)
    write("fig1c", summarize(rows, ["structure", "region"]))


def fig1d():
    A = np.load(OUT / "partial" / "a42_results.npz")
    REG = {"LGN": 0, "vPul": 1, "dlPul": 2, "dmPul": 3}
    AREA = {"OPA": [0], "PPA": [1], "RSC": [2], "scene": [0, 1, 2]}
    rows = []
    for s in SUBJ:
        raw, c7 = A[f"{s}_raw_obs"], A[f"{s}_corr7_obs"]
        rn, cn = A[f"{s}_raw_null"], A[f"{s}_corr7_null"]
        for g, i in REG.items():
            for nm, ix in AREA.items():
                o_raw, o_c7 = raw[i, ix].mean(), c7[i, ix].mean()
                n_raw, n_c7 = rn[:, i, ix].mean(1), cn[:, i, ix].mean(1)
                drop, ndrop = o_raw - o_c7, n_raw - n_c7
                rows.append(dict(subj=s, structure=g, region=nm, raw=o_raw, partial=o_c7, obs=drop,
                                 null_mean=float(ndrop.mean()), p=pone(drop, ndrop), nperm=ndrop.size,
                                 raw_p=pone(o_raw, n_raw), partial_p=pone(o_c7, n_c7)))
    write("fig1d_subject", rows)
    write("fig1d", summarize(rows, ["structure", "region"]))


# ------------------------------------------------------------------------------------------------ Fig 2
def zn(x):
    x = x - x.mean(0)
    return x / np.linalg.norm(x, axis=0)


def fig2(nperm=1000):
    SCENE = ["OPA", "PPA", "RSC"]
    EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]
    ASSIGN = list(itertools.permutations(range(3)))
    rows = []
    for s in SUBJ:
        t0 = time.time()
        T = F.trials(s)
        keep, rows_ = F.complete_rows(T)
        K = rows_.shape[0]
        cols = [F.roi_series(s, "floc-places", [x], "both")[0] for x in SCENE]
        cols += [F.roi_series(s, "prf-visualrois", EARLY, "both")[0]]
        cols += [F.roi_series(s, "prf-visualrois", [e], "both")[0] for e in EARLY]
        X = np.stack(cols, 1)[rows_].astype(np.float64)                      # [K, 3, 11]: 3 scene, E, 7 early
        iE, iE7 = 3, list(range(4, 11))
        Xn = np.stack([zn(X[:, p, :]) for p in range(3)], 1)
        pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
        relE = float(np.mean([Xn[:, i, iE] @ Xn[:, j, iE] for i, j in pairs]))
        Sig = np.mean([Xn[:, i][:, iE7].T @ Xn[:, j][:, iE7] for i, j in pairs], 0); Sig = (Sig + Sig.T) / 2
        w, V = np.linalg.eigh(Sig); kw = w > 0.02
        Sinv = (V[:, kw] / w[kw]) @ V[:, kw].T
        Z = F.thal_z(s)[0]
        Zr = Z[rows_].astype(np.float64)                                      # [K, 3, nv]
        Zn = np.stack([zn(Zr[:, a, :]) for a in range(3)], 1)                 # [K, 3, nv]
        with np.load(OUT / "gradient" / f"a52_voxels_{s}.npz") as g:
            xyz, lab = g["coords"], g["label"]
        PM = F.shift_perms(T, rows_, nperm, np.random.default_rng(0))         # [3, nperm, K]
        INV = np.argsort(PM, axis=2)

        def stat(perm_inv):
            """raw / corr7 scene-mean voxel maps [2, nv]; perm_inv [3, K] (None = observed)."""
            res = np.zeros((2, Zn.shape[2]))
            for a, b, c in ASSIGN:
                Tn = Zn[:, a, :]
                xb = Xn[:, b, :3] if perm_inv is None else Xn[perm_inv[a], b, :3]
                xc = Xn[:, c, :] if perm_inv is None else Xn[perm_inv[a], c, :]
                rts = xb.T @ Tn                                                  # [3, nv] (seed b vs T_a)
                rte = xc[:, iE] @ Tn                                             # [nv]
                rte7 = xc[:, iE7].T @ Tn                                         # [7, nv]
                # r_SE terms do not involve T: observed values
                sb, ec, e7c = Xn[:, b, :3], Xn[:, c, iE], Xn[:, c][:, iE7]
                rse7 = sb.T @ e7c                                                # [3, 7]
                res[0] += rts.mean(0) / 6
                res[1] += (rts - (rse7 @ Sinv) @ rte7).mean(0) / 6
            return res
        # NOTE: permuting T_a's image labels == permuting the ROWS of every X column paired with it (inverse permutation)
        obs = stat(None)
        chk = None
        try:
            with np.load(OUT / "partial_maps" / f"{s}_partial_box.npz", allow_pickle=True) as zb:
                seeds = [str(x) for x in zb["seeds"]]; tc = zb["thal_cols"]
                ref = {k: np.mean([zb[k][seeds.index(f"{x}_both")][tc] for x in SCENE], 0) for k in ("raw", "corr7")}
            chk = max(np.abs(obs[0] - ref["raw"]).max(), np.abs(obs[1] - ref["corr7"]).max())
        except Exception as e:                                                   # noqa
            print("check skipped", e)
        zbin = np.floor(xyz[:, 2] / 2) * 2 + 1
        pul = np.isin(lab, [2, 3, 4])
        bins = sorted(np.unique(zbin[pul]))
        sets = {f"region:{g}": lab == k for k, g in enumerate(ST, 1)}
        sets.update({f"bin:{int(b):+d}": pul & (zbin == b) for b in bins})
        agg = lambda m: np.array([[m[0][v].mean(), m[1][v].mean()] for v in sets.values()])   # [nset, 2]
        o = agg(obs)
        nl = np.empty((nperm,) + o.shape)
        for p in range(nperm):
            nl[p] = agg(stat(INV[:, p, :]))
        for i, nm in enumerate(sets):
            for j, kind in enumerate(("r", "partial r")):
                rows.append(dict(subj=s, set=nm, kind=kind, obs=o[i, j], null_mean=float(nl[:, i, j].mean()),
                                 p=pone(o[i, j], nl[:, i, j]), nperm=nperm))
        print(f"{s}: {len(sets)} sets, check vs partial_box {chk if chk is None else f'{chk:.1e}'}, {time.time() - t0:.0f} s",
              flush=True)
    write("fig2_subject", rows)
    write("fig2", summarize(rows, ["set", "kind"]))


# ------------------------------------------------------------------------------------------------ Fig 3 (CF)
def cf():
    import anat_results as AR
    cats = AR.CATS4
    rois = [r for c in cats.values() for r in c]
    cat_of = {r: c for c, v in cats.items() for r in v}
    rows = []
    for s in SUBJ:
        wins = []
        for d in ("c2t", "c2t_anat"):
            A_, have = [], []
            for r in rois:
                z = np.load(OUT / "connective_field" / d / s / f"{r}.npz")
                if "absent" in z.files:
                    continue
                A_.append(z["cv_r"]); have.append(r)
            wins.append(np.array([cat_of[r] for r in have])[np.stack(A_).argmax(0)])
        win = np.concatenate(wins, 1)                                           # [P1, q]; row 0 observed
        lab = AR.labels(s)
        for k, g in ((1, "LGN"), (2, "vPul"), (3, "dlPul"), (4, "dmPul")):
            m = lab == k
            for c in cats:
                share = (win[:, m] == c).mean(1)                                 # [P1]
                rows.append(dict(subj=s, structure=g, region=c, obs=share[0], null_mean=float(share[1:].mean()),
                                 p=pone(share[0], share[1:]), nperm=share.size - 1))
    write("cf_subject", rows)
    write("cf", summarize(rows, ["structure", "region"]))


# ------------------------------------------------------------------------------------------------ Fig 4
def net(nperm=1000):
    CT = ["OPA", "PPA", "RSC"]
    PAIRS = [("PPA", "RSC"), ("OPA", "PPA"), ("OPA", "RSC")]
    rows = []
    for s in SUBJ:
        with np.load(OUT / "cc_partial" / f"{s}.npz", allow_pickle=True) as z:
            names = list(z["names"]); Sd = z["Sd"]; ti = list(z["thal_index"]); Sdn = z["Sd_null"].astype(np.float64)
        ix = {n: i for i, n in enumerate(names)}
        for a, b in PAIRS:
            i1, i2 = ix[f"ctx:{a}:both"], ix[f"ctx:{b}:both"]
            for t in ST:
                it = ix[f"thal:{t}:both"]; j = ti.index(it)
                def carried(c1t, c2t):
                    return c1t * c2t / (Sd[it, it] * np.sqrt(Sd[i1, i1] * Sd[i2, i2]))
                obs = carried(Sd[i1, it], Sd[i2, it])
                null = carried(Sdn[:, j, i1], Sdn[:, j, i2])
                rows.append(dict(subj=s, pair=f"{a}-{b}", removed=t, obs=obs, null_mean=float(null.mean()),
                                 p=pone(obs, null), nperm=null.size, before=Sd[i1, i2] / np.sqrt(Sd[i1, i1] * Sd[i2, i2])))
        # third scene area: shift its image labels in the same way
        T = F.trials(s)
        keep, rows_ = F.complete_rows(T)
        K = rows_.shape[0]
        Xs = np.stack([F.roi_series(s, "floc-places", [x], "both")[0] for x in CT], 1)[rows_]   # [K, 3, 3]
        Xc = Xs - Xs.mean(0)                                                                      # centred per presentation
        prs = [(a_, b_) for a_ in range(3) for b_ in range(3) if a_ != b_]
        cov = lambda i, j, perm=None: np.mean([(Xc[:, a_, i] @ (Xc[:, b_, j] if perm is None else Xc[perm[b_], b_, j])) / K
                                               for a_, b_ in prs])
        PM = F.shift_perms(T, rows_, nperm, np.random.default_rng(0))
        for a, b in PAIRS:
            third = [x for x in CT if x not in (a, b)][0]
            i, j, c = CT.index(a), CT.index(b), CT.index(third)
            v = lambda k: cov(k, k)
            den = np.sqrt(v(i) * v(j)) * v(c)
            obs = cov(i, c) * cov(j, c) / den
            null = np.array([cov(i, c, PM[:, p]) * cov(j, c, PM[:, p]) / den for p in range(nperm)])
            rows.append(dict(subj=s, pair=f"{a}-{b}", removed=f"third ({third})", obs=obs, null_mean=float(null.mean()),
                             p=pone(obs, null), nperm=nperm, before=cov(i, j) / np.sqrt(v(i) * v(j))))
        print(s, flush=True)
    write("net_subject", rows)
    write("net", summarize(rows, ["pair", "removed"]))


if __name__ == "__main__":
    for a in sys.argv[1:] or ["fig1", "fig1c", "fig1d", "cf", "net", "fig2"]:
        {"fig1": fig1, "fig1c": fig1c, "fig1d": fig1d, "fig2": fig2, "cf": cf, "net": net}[a]()
