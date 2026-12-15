"""Unique coupling of each thalamic region with early visual cortex and with the scene-selective areas (Figure 1C,
Supplementary Table 1b).

    python analysis/2_correlation/partial_extra.py compute     all 8 participants (env NPERM, default 1000)
    python analysis/2_correlation/partial_extra.py group

Noise-corrected partial correlation, with T (thalamic region), S (cortical area) and E (controls) taken from three
different presentations of each image, averaged over the 6 assignments of the presentations:
    r(T, S) - r(T, E)' inv(Sigma_E) r(E, S)
Sigma_E = the controls' correlation matrix between different presentations (averaged over the 6 ordered pairs, made
symmetric) = the correlation matrix of their image-driven parts; directions with eigenvalue < 0.02 are dropped.
    unique scene   S = one scene area (OPA, PPA, RSC), E = the 7 early visual areas (V1v, V1d, V2v, V2d, V3v, V3d, hV4);
                   the value for the scene-selective areas together = the mean of the three areas
    unique early   S = the mean signal of V1v-hV4, E = the 3 scene areas (each one column)
The value is linear in T, so the null (1,000 session-preserving shifts of T) costs one product per shift.
Output  {OUT}/partial/extra/{subj}_extra.npz (observed, null mean, one-sided p), partial_extra_{subject,group}.csv
"""
import csv, os, sys, time
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
from partial_early import zn, ASSIGN, SCENE, EARLY, REG
import fs_nuclei_map as N51

NPERM = int(os.environ.get("NPERM", 1000))
OUT = C.F1MM_OUT / "partial" / "extra"
PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
NUCLEI = ["PuA", "PuI", "PuL", "PuM", "LP", "LGN", "MD"]
AREAS = SCENE + ["early"]


def sig_inv(X):
    """X [K, 3, n] -> pseudo-inverse of the controls' between-presentation correlation matrix (eig > 0.02)."""
    S = np.mean([zn(X[:, i, :]).T @ zn(X[:, j, :]) for i, j in PAIRS], 0)
    S = (S + S.T) / 2
    w, V = np.linalg.eigh(np.atleast_2d(S))
    k = w > 0.02
    return (V[:, k] / w[k]) @ V[:, k].T, int(k.sum())


def weights(Y, Cx):
    """Y [K, 3], controls Cx [K, 3, n] -> per presentation a of T, the summed weight vector w_a [K] (2 assignments
    each), so that the partial = sum_a zn(T_a)' w_a / 6."""
    Si, _ = sig_inv(Cx)
    W = np.zeros((Y.shape[0], 3))
    for a, b, c in ASSIGN:
        y, cc = zn(Y[:, b]), zn(Cx[:, c, :])
        W[:, a] += y - cc @ (Si @ (cc.T @ y))
    return W


def group_means(subj, groups):
    X = np.load(F.path(subj, "box_raw.npy"), mmap_mode="r")
    with np.load(F.path(subj, "stats.npz")) as st:
        mu, sd = st["box_mu"], st["box_sd"]
    cc = np.unique(np.concatenate(groups))
    pos = {c: i for i, c in enumerate(cc)}
    idx = [np.array([pos[c] for c in g]) for g in groups]
    tps = C.TRIALS_PER_SESSION
    out = np.empty((X.shape[0], len(groups)))
    for s in range(mu.shape[0]):
        blk = np.asarray(X[s * tps:(s + 1) * tps])[:, cc]
        sds = np.where(sd[s, cc] > 0, sd[s, cc], 1.0)
        z = ((blk - mu[s, cc].astype(np.float64)) / sds).astype(np.float32)
        out[s * tps:(s + 1) * tps] = np.stack([z[:, i].mean(1) for i in idx], 1)
    return out


def series(subj, rows):
    """thalamic series T [K, 3, nT] + names, targets/controls dict (each [K, 3])."""
    Z, lab, side = F.thal_z(subj)
    names, cols = [], []
    for k in sorted(C.THAL_NAMES):
        nm = C.THAL_NAMES[k]
        names.append(f"{nm}_both"); cols.append(Z[:, lab == k].mean(1))
        for s, sv in (("L", -1), ("R", 1)):
            m = (lab == k) & (side == sv)
            names.append(f"{nm}_{s}"); cols.append(Z[:, m].mean(1) if m.any() else np.full(Z.shape[0], np.nan))
    G = N51.groups(subj)
    need = [g for g in (f"{n}_both" for n in NUCLEI) if g in G]
    if need:
        for g, v in zip(need, group_means(subj, [G[g] for g in need]).T):
            names.append(f"nuc:{g}"); cols.append(v)
    T = np.stack(cols, 1)[rows].astype(np.float64)
    R = {}
    for h in ("both", "lh", "rh"):
        for a in SCENE:
            R[(a, h)] = F.roi_series(subj, "floc-places", [a], h)[0][rows]
        R[("early", h)] = F.roi_series(subj, "prf-visualrois", EARLY, h)[0][rows]
    E7 = np.stack([F.roi_series(subj, "prf-visualrois", [e], "both")[0] for e in EARLY], 1)[rows]
    return T, names, R, E7.astype(np.float64)


def run(subj):
    t0 = time.time()
    T_tr = F.trials(subj)
    _, rows = F.complete_rows(T_tr)
    T, names, R, E7 = series(subj, rows)
    S3 = np.stack([R[(a, "both")] for a in SCENE], 2)
    meas, Ws = [], []
    for a in SCENE:
        meas.append(f"u_scene:{a}"); Ws.append(weights(R[(a, "both")], E7))
    meas.append("u_scene:scene"); Ws.append(np.mean(Ws[-3:], 0))       # pooled = mean of the three (linear)
    for a in SCENE:
        meas.append(f"u_early|{a}"); Ws.append(weights(R[("early", "both")], R[(a, "both")][:, :, None]))
    meas.append("u_early|scene"); Ws.append(weights(R[("early", "both")], S3))
    for a in AREAS:
        for h, o in (("lh", "rh"), ("rh", "lh")):
            meas.append(f"hemi:{a}:{h}|{o}"); Ws.append(weights(R[(a, h)], R[(a, o)][:, :, None]))
    W = np.stack(Ws, 2)                                                   # [K, 3 (T presentation), nM]
    ok = np.isfinite(T).all((0, 1))
    Tz = np.full(T.shape, np.nan)
    for a in range(3):
        Tz[:, a, ok] = zn(T[:, a, ok])
    val = lambda Tq: sum(Tq[:, a, :].T @ W[:, a, :] for a in range(3)) / len(ASSIGN)   # [nT, nM]
    obs = val(np.nan_to_num(Tz))
    rng = np.random.default_rng(0)
    null = np.empty((NPERM,) + obs.shape)
    for p0 in range(0, NPERM, 100):
        nb = min(100, NPERM - p0)
        perms = F.shift_perms(T_tr, rows, nb, rng)                        # [3, nb, K]
        for q in range(nb):
            null[p0 + q] = val(np.stack([np.nan_to_num(Tz[perms[a, q], a, :]) for a in range(3)], 1))
    obs[~ok] = np.nan
    p = (1 + (null >= obs[None]).sum(0)) / (NPERM + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{subj}_extra.npz", series=np.array(names), measures=np.array(meas), obs=obs,
             null_mean=null.mean(0), null_sd=null.std(0), p=p, K=rows.shape[0])
    print(f"{subj}: {len(names)} series x {len(meas)} measures  [{time.time() - t0:.0f} s]", flush=True)


def check(subj):
    """u_scene must reproduce partial_early.py's corr7 (observed exactly)."""
    z = np.load(OUT / f"{subj}_extra.npz")
    s, m = list(z["series"]), list(z["measures"])
    R = np.load(C.F1MM_OUT / "partial" / "a42_results.npz")
    c7 = R[f"{subj}_corr7_obs"]                                         # [5 REG, 3]
    mine = np.array([[z["obs"][s.index(f"{g}_both"), m.index(f"u_scene:{a}")] for a in SCENE] for g in REG])
    return float(np.nanmax(np.abs(mine - c7)))


def group():
    rows = []
    for subj in C.F1MM_SESSIONS:
        z = np.load(OUT / f"{subj}_extra.npz")
        s, m = list(z["series"]), list(z["measures"])
        d, p = z["obs"] - z["null_mean"], z["p"]
        get = lambda ser, me: (d[s.index(ser), m.index(me)], p[s.index(ser), m.index(me)]) if ser in s else (np.nan, np.nan)
        bases = [C.THAL_NAMES[k] for k in sorted(C.THAL_NAMES)] + [f"nuc:{n}" for n in NUCLEI]
        for b in bases:
            ser = f"{b}_both" if not b.startswith("nuc:") else f"{b}_both"
            for me in m:
                if me.startswith("hemi:"):
                    continue
                v, pp = get(ser, me)
                rows.append(dict(subj=subj, structure=b.replace("nuc:", "FS-"), measure=me, value=v, p=pp))
            if not b.startswith("nuc:"):
                for a in AREAS:                                          # laterality: unique ipsi / contra
                    ip = np.nanmean([get(f"{b}_L", f"hemi:{a}:lh|rh")[0], get(f"{b}_R", f"hemi:{a}:rh|lh")[0]])
                    co = np.nanmean([get(f"{b}_L", f"hemi:{a}:rh|lh")[0], get(f"{b}_R", f"hemi:{a}:lh|rh")[0]])
                    rows.append(dict(subj=subj, structure=b, measure=f"ipsi:{a}", value=ip, p=np.nan))
                    rows.append(dict(subj=subj, structure=b, measure=f"contra:{a}", value=co, p=np.nan))
                for kind in ("ipsi", "contra"):
                    v = np.nanmean([r["value"] for r in rows[-8:] if r["measure"] in [f"{kind}:{a}" for a in SCENE]])
                    rows.append(dict(subj=subj, structure=b, measure=f"{kind}:scene", value=v, p=np.nan))
    with open(OUT / "partial_extra_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    from scipy import stats
    G = []
    for key in sorted({(r["structure"], r["measure"]) for r in rows}):
        v = np.array([r["value"] for r in rows if (r["structure"], r["measure"]) == key], float)
        v = v[np.isfinite(v)]
        if v.size > 2:
            t, pp = stats.ttest_1samp(v, 0)
            G.append(dict(structure=key[0], measure=key[1], n=v.size, mean=v.mean(), t=t, p=pp, npos=int((v > 0).sum())))
    with open(OUT / "partial_extra_group.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(G[0])); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in G])
    for r in G:
        if r["structure"] in ("LGN", "vPul", "dlPul", "dmPul") or r["measure"] in ("u_scene:scene", "u_early|scene"):
            print(f"{r['structure']:8s} {r['measure']:22s} {r['mean']:+.4f}  t {r['t']:+.2f}  {r['npos']}/{r['n']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        for subj in (sys.argv[2:] or C.F1MM_SESSIONS):
            run(subj)
            print(f"  check vs partial_early corr7: max |diff| {check(subj):.2e}", flush=True)
    else:
        group()
