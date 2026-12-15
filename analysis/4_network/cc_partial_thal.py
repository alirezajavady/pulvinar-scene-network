"""Coupling between the scene-selective areas and the part of it shared with each thalamic region (Figure 4).

    python analysis/4_network/cc_partial_thal.py compute [--nperm 1000] [--subjects ...]
    python analysis/4_network/cc_partial_thal.py group

Signals: the mean signals of OPA, PPA and RSC (both hemispheres) and of each thalamic region. For every pair of signals
the covariance across images between different presentations of the same image, averaged over the 6 ordered pairs
(Sd), and the single-presentation covariance (Sm). The correlation of two areas between different presentations is
r12 = Sd12 / sqrt(Sm11 Sm22). The part shared with a third region C, corrected for C's measurement noise, is
r1C r2C / rel_C = Sd1C Sd2C / (SdCC sqrt(Sm11 Sm22)), with rel_C the correlation of C between different presentations
(figures/fig4.py and figS_network_other_structures.py compute both from Sd and Sm).
Null: 1,000 session-preserving shifts of the thalamic region's signal (the same shifts for every region), kept as the
cross terms Sd_null.
Output  {OUT}/cc_partial/{subj}.npz (Sd, Sm, Sd_null), cc_partial_{subject,group}.csv
"""
import argparse, time
import numpy as np, pandas as pd
from scipy import stats

import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT / "cc_partial"
CORTEX = {"V1": ("prf-visualrois", ["V1v", "V1d"]), "V2": ("prf-visualrois", ["V2v", "V2d"]),
          "V3": ("prf-visualrois", ["V3v", "V3d"]), "hV4": ("prf-visualrois", ["hV4"]),
          "OPA": ("floc-places", ["OPA"]), "PPA": ("floc-places", ["PPA"]), "RSC": ("floc-places", ["RSC"]),
          "EBA": ("floc-bodies", ["EBA"]), "OFA": ("floc-faces", ["OFA"]), "FFA": ("floc-faces", ["FFA-1", "FFA-2"]),
          "IPS": ("Kastner2015", ["IPS0", "IPS1", "IPS2", "IPS3", "IPS4", "IPS5"])}
THAL = {"LGN": [1], "vPul": [2], "dlPul": [3], "dmPul": [4], "SC": [5], "pulvinar": [2, 3, 4]}
SIDE = {"both": None, "L": -1, "R": 1}


def series(subj):
    T = F.trials(subj)
    keep, rows = F.complete_rows(T)
    names, cols = [], []
    for r, (atlas, labs) in CORTEX.items():
        for h in ("both", "lh", "rh"):
            s, nv = F.roi_series(subj, atlas, labs, h)
            if s is None:
                continue
            names.append(f"ctx:{r}:{h}"); cols.append(s)
    for h in ("both", "lh", "rh"):                         # pooled scene = equal-weight mean of OPA, PPA, RSC (as A3 / A4)
        names.append(f"ctx:scene:{h}"); cols.append(np.mean([cols[names.index(f"ctx:{r}:{h}")] for r in ("OPA", "PPA", "RSC")], 0))
    Z, lab, side = F.thal_z(subj)
    for t, labs in THAL.items():
        for h, sd in SIDE.items():
            m = np.isin(lab, labs) & (True if sd is None else side == sd)
            names.append(f"thal:{t}:{h}"); cols.append(Z[:, m].mean(1).astype(np.float64))
    del Z
    nu = np.load(F.path(subj, "nuisance.npy")).astype(np.float64)                 # raw PSC per trial
    for s in np.unique(T["session"]):                                              # per-session z-score, as the betas
        k = T["session"] == s
        nu[k] = (nu[k] - nu[k].mean(0)) / nu[k].std(0)
    X = np.stack(cols, 1)[rows]                                                    # [K, 3, P]
    return T, rows, names, X, nu[rows]                                             # nuisance [K, 3, 3]


def compute(subj, nperm):
    out = OUT / f"{subj}.npz"
    if out.exists():
        print(f"{subj}: done - skip", flush=True); return
    t0 = time.time()
    T, rows, names, X, NU = series(subj)
    K, _, P = X.shape
    X = X - X.mean(0, keepdims=True)
    NU = NU - NU.mean(0, keepdims=True)
    tot = X.sum(1)
    Sd = (tot.T @ tot - sum(X[:, a].T @ X[:, a] for a in range(3))) / (6 * K)    # sum over a != b
    Sm = sum(X[:, a].T @ X[:, a] for a in range(3)) / (3 * K)                     # same-trial (single presentation)
    E = np.empty_like(X)
    for a in range(3):
        e = X[:, a] - (tot - X[:, a]) / 2
        n = NU[:, a] - (NU.sum(1) - NU[:, a]) / 2
        beta = np.linalg.lstsq(n, e, rcond=None)[0]
        E[:, a] = e - n @ beta
    N = sum(E[:, a].T @ E[:, a] for a in range(3)) / (3 * K)
    ti = [i for i, s in enumerate(names) if s.startswith("thal:")]
    perms = F.shift_perms(T, rows, nperm, np.random.default_rng(3))
    Sd_null = np.zeros((nperm, len(ti), P)); N_null = np.zeros((nperm, len(ti), P))
    for j, i in enumerate(ti):
        for B in range(3):
            R = (tot[:, i] - X[:, B, i])[perms[B]]                                # [nperm, K] T on the other two
            Sd_null[:, j] += R @ X[:, B] / (6 * K)
            N_null[:, j] += E[:, B, i][perms[B]] @ E[:, B] / (3 * K)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez(fh, names=np.array(names), Sd=Sd, Sm=Sm, N=N, thal_index=np.array(ti),
                 Sd_null=Sd_null.astype(np.float32), N_null=N_null.astype(np.float32), n_images=K, nperm=nperm)
    tmp.replace(out)
    i1, i2, it = names.index("ctx:PPA:both"), names.index("ctx:RSC:both"), names.index("thal:dlPul:both")
    sh = Sd[i1, it] * Sd[i2, it] / (Sd[it, it] * Sd[i1, i2])
    print(f"{subj}: K {K}, P {P}, {time.time() - t0:.0f} s; PPA-RSC signal r "
          f"{Sd[i1, i2] / np.sqrt(Sd[i1, i1] * Sd[i2, i2]):.3f}, shared with dlPul {sh:.3f}", flush=True)


def metrics(C12, C1T, C2T, CTT, C11, C22):
    share = C1T * C2T / (CTT * C12)
    r = C12 / np.sqrt(C11 * C22)
    v1, v2 = C11 - C1T ** 2 / CTT, C22 - C2T ** 2 / CTT
    # a noisy estimate of T's signal variance can leave a non-positive residual variance: partial r is undefined
    ok = (v1 > 0) & (v2 > 0) & (CTT > 0)
    rp = np.where(ok, (C12 - C1T * C2T / CTT) / np.sqrt(np.where(ok, v1 * v2, 1.0)), np.nan)
    return share, r, rp


def pair_list(rois):
    return [(a, b) for i, a in enumerate(rois) for b in rois[i + 1:]]


def group():
    rows = []
    rois = list(CORTEX) + ["scene"]
    for subj in C.F1MM_SESSIONS:
        p = OUT / f"{subj}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=True) as z:
            names = list(z["names"]); Sd, Sm, N = z["Sd"], z["Sm"], z["N"]
            ti = list(z["thal_index"]); Sdn, Nn = z["Sd_null"].astype(np.float64), z["N_null"].astype(np.float64)
        ix = {s: i for i, s in enumerate(names)}
        for a, b in pair_list(rois):
            for cfg in ("both", "ipsi", "contra"):
                sides = [("both", "both")] if cfg == "both" else \
                        [("lh", "L" if cfg == "ipsi" else "R"), ("rh", "R" if cfg == "ipsi" else "L")]
                for t in THAL:
                    acc = {}
                    for hc, ht in sides:
                        i1, i2, it = ix[f"ctx:{a}:{hc}"], ix[f"ctx:{b}:{hc}"], ix[f"thal:{t}:{ht}"]
                        j = ti.index(it)
                        res = {}
                        # SIGNAL, noise-corrected
                        s, r, rp = metrics(Sd[i1, i2], Sd[i1, it], Sd[i2, it], Sd[it, it], Sd[i1, i1], Sd[i2, i2])
                        sn, _, rpn = metrics(Sd[i1, i2], Sdn[:, j, i1], Sdn[:, j, i2], Sd[it, it], Sd[i1, i1], Sd[i2, i2])
                        res.update(sig_r=r, sig_rp=rp, sig_share=s, sig_share_null=sn.mean(), sig_rp_null=np.nanmean(rpn))
                        # part of the pair's correlation carried by T, in correlation units (= rho_1T * rho_2T):
                        # defined for negative pairs too, where a share is meaningless
                        res.update(sig_carried=s * r, sig_carried_null=sn.mean() * r)
                        # SIGNAL, naive (single-presentation variances in the denominators)
                        s, r, rp = metrics(Sd[i1, i2], Sd[i1, it], Sd[i2, it], Sm[it, it], Sm[i1, i1], Sm[i2, i2])
                        sn, _, rpn = metrics(Sd[i1, i2], Sdn[:, j, i1], Sdn[:, j, i2], Sm[it, it], Sm[i1, i1], Sm[i2, i2])
                        res.update(naive_r=r, naive_rp=rp, naive_share=s, naive_share_null=sn.mean(), naive_rp_null=rpn.mean())
                        # NOISE (trial-to-trial, image response and nuisance removed)
                        s, r, rp = metrics(N[i1, i2], N[i1, it], N[i2, it], N[it, it], N[i1, i1], N[i2, i2])
                        sn, _, rpn = metrics(N[i1, i2], Nn[:, j, i1], Nn[:, j, i2], N[it, it], N[i1, i1], N[i2, i2])
                        res.update(noise_r=r, noise_rp=rp, noise_share=s, noise_share_null=sn.mean(), noise_rp_null=rpn.mean(),
                                   noise_carried=s * r, noise_carried_null=sn.mean() * r)
                        # SAME-trial betas (artifact-prone, comparison only)
                        s, r, rp = metrics(Sm[i1, i2], Sm[i1, it], Sm[i2, it], Sm[it, it], Sm[i1, i1], Sm[i2, i2])
                        res.update(same_r=r, same_rp=rp, same_share=s)
                        for k, v in res.items():
                            acc.setdefault(k, []).append(v)
                    rows.append(dict(subj=subj, pair=f"{a}-{b}", cfg=cfg, thal=t, **{k: np.mean(v) for k, v in acc.items()}))
    d = pd.DataFrame(rows)
    for m in ("sig", "naive", "noise"):
        d[f"{m}_share_d"] = d[f"{m}_share"] - d[f"{m}_share_null"]
    for m in ("sig", "noise"):
        d[f"{m}_carried_d"] = d[f"{m}_carried"] - d[f"{m}_carried_null"]
    d.to_csv(OUT / "cc_partial_subject.csv", index=False, float_format="%.6g")
    g = []
    for (pair, cfg, t), x in d.groupby(["pair", "cfg", "thal"], sort=False):
        row = dict(pair=pair, cfg=cfg, thal=t, n=len(x))
        for c in ("sig_r", "sig_rp", "sig_share", "sig_share_d", "naive_rp", "naive_share_d", "noise_r", "noise_rp",
                  "noise_share", "noise_share_d", "same_r", "same_rp"):
            row[c] = x[c].mean()
        for c in ("sig_share_d", "noise_share_d", "naive_share_d"):
            tt = stats.ttest_1samp(x[c], 0)
            row[f"{c}_t"] = tt.statistic; row[f"{c}_p"] = tt.pvalue; row[f"{c}_npos"] = int((x[c] > 0).sum())
        g.append(row)
    G = pd.DataFrame(g)
    G.to_csv(OUT / "cc_partial_group.csv", index=False, float_format="%.6g")
    show = ["PPA-RSC", "OPA-PPA", "OPA-RSC", "OPA-EBA", "PPA-EBA", "V1-V2", "V2-V3", "V1-OPA", "OFA-FFA", "EBA-FFA"]
    for cfg in ("both",):
        print(f"\n=== {cfg}: SIGNAL (image-driven) coupling, noise-corrected; share of S1-S2 covariance carried by T (minus null)")
        for pr in show:
            x = G[(G.pair == pr) & (G.cfg == cfg)]
            print(f"  {pr:8s} r {x.sig_r.iloc[0]:.2f} | " + "  ".join(
                f"{r.thal} {r.sig_share_d:+.2f} (t {r.sig_share_d_t:+.1f}, {r.sig_share_d_npos}/8)" for r in x.itertuples()))
        print(f"\n=== {cfg}: NAIVE partial (single-presentation T) - share removed (minus null)")
        for pr in show[:3] + ["V1-V2"]:
            x = G[(G.pair == pr) & (G.cfg == cfg)]
            print(f"  {pr:8s} " + "  ".join(f"{r.thal} {r.naive_share_d:+.3f}" for r in x.itertuples()))
        print(f"\n=== {cfg}: NOISE (trial-to-trial) coupling; share carried by T's same-trial fluctuation (minus null)")
        for pr in show:
            x = G[(G.pair == pr) & (G.cfg == cfg)]
            print(f"  {pr:8s} r {x.noise_r.iloc[0]:.2f} | " + "  ".join(
                f"{r.thal} {r.noise_share_d:+.3f} (t {r.noise_share_d_t:+.1f})" for r in x.itertuples()))
        print(f"\n=== {cfg}: SAME-trial betas (artifact-prone): r and partial r")
        for pr in show[:3] + ["V1-V2"]:
            x = G[(G.pair == pr) & (G.cfg == cfg)]
            print(f"  {pr:8s} r {x.same_r.iloc[0]:.3f} | " + "  ".join(f"{r.thal} {r.same_rp:.3f}" for r in x.itertuples()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compute", "group"])
    ap.add_argument("--nperm", type=int, default=1000)
    ap.add_argument("--subjects", default=",".join(C.F1MM_SESSIONS))
    a = ap.parse_args()
    if a.step == "compute":
        for s in a.subjects.split(","):
            compute(s, a.nperm)
    group()
