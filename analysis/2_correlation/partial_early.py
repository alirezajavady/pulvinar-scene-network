"""dlPul's coupling with the scene-selective areas before and after removing early visual cortex (Figure 1D).

    python analysis/2_correlation/partial_early.py            all 8 participants (env NPERM, default 1000)

T = a thalamic region's mean signal, S = a scene area's mean signal, E = early visual cortex, each from a different
presentation of the image; every value is averaged over the 6 assignments of the presentations to (T, S, E).
    raw    r(T, S)
    corr7  r(T, S) - r(T, E)' inv(Sigma_E) r(E, S), E = the 7 early visual areas (the noise-corrected partial
           correlation of the Methods; Sigma_E between different presentations, eigenvalues < 0.02 dropped)
    corr1  the same with E = the mean of V1v-hV4 (one column)
The share kept is the group mean of corr7 divided by the group mean of raw. Null: 1,000 session-preserving shifts of T,
the whole computation repeated per shift. Group: observed minus null mean, t(7).
Output  {OUT}/partial/a42_results.npz, a42_subject.csv, a42_group.csv
"""
import os, csv, itertools, time
import numpy as np
from scipy import stats
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

NPERM = int(os.environ.get("NPERM", 1000))
OUT = C.F1MM_OUT / "partial"
SCENE = ["OPA", "PPA", "RSC"]
EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]
REG = [C.THAL_NAMES[k] for k in sorted(C.THAL_NAMES)]
ASSIGN = list(itertools.permutations(range(3)))             # (a, b, c): T from a, S from b, E from c
KINDS = ["raw", "uni", "multi", "rev", "corr1", "corr7"]


def zn(x):
    x = x - x.mean(0)
    return x / np.linalg.norm(x, axis=0)


def series(subj, rows):
    """T [K, 3, 5], S [K, 3, 3], E [K, 3], Emulti [K, 3, 7] for images seen 3 times."""
    Z, lab, _ = F.thal_z(subj)
    T = np.stack([Z[:, lab == k].mean(1) for k in sorted(C.THAL_NAMES)], 1)[rows]
    S = np.stack([F.roi_series(subj, "floc-places", [s], "both")[0] for s in SCENE], 1)[rows]
    E = F.roi_series(subj, "prf-visualrois", EARLY, "both")[0][rows]
    Em = np.stack([F.roi_series(subj, "prf-visualrois", [e], "both")[0] for e in EARLY], 1)[rows]
    return T.astype(np.float64), S.astype(np.float64), E.astype(np.float64), Em.astype(np.float64)


def stats_one(Tp, prep):
    """All four statistics, averaged over the 6 assignments. Tp(a) gives T at presentation a, [K, 5]."""
    out = {k: np.zeros((len(REG), len(SCENE))) for k in KINDS}
    for (a, b, c), P in zip(ASSIGN, prep):
        t = zn(Tp(a))
        rts = t.T @ P["s"]                                  # [5, 3]
        rte = t.T @ P["e"]                                  # [5]
        rse = P["rse"]                                      # [3]
        out["raw"] += rts
        out["uni"] += (rts - rte[:, None] * rse[None, :]) / np.sqrt((1 - rte[:, None] ** 2) * (1 - rse[None, :] ** 2))
        out["rev"] += (rte[:, None] - rts * rse[None, :]) / np.sqrt((1 - rts ** 2) * (1 - rse[None, :] ** 2))
        tr = Tp(a) - P["Q"] @ (P["Q"].T @ Tp(a))            # residualise on intercept + 7 early areas
        out["multi"] += zn(tr).T @ P["sres"]
        out["corr1"] += rts - rte[:, None] * rse[None, :] / P["relE"]
        out["corr7"] += rts - (t.T @ P["e7"]) @ P["Sinv"] @ P["rse7"].T
    return {k: v / len(ASSIGN) for k, v in out.items()}


def run(subj, say):
    t0 = time.time()
    T_tr = F.trials(subj)
    keep, rows = F.complete_rows(T_tr)
    T, S, E, Em = series(subj, rows)
    K = rows.shape[0]
    # noise-free early-visual structure from DIFFERENT presentations: reliability of the mean, and the
    # 7-area between-presentation correlation matrix (its noise-free covariance in observed-SD units)
    pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
    relE0 = float(np.mean([zn(E[:, i]) @ zn(E[:, j]) for i, j in pairs]))
    Sig = np.mean([zn(Em[:, i, :]).T @ zn(Em[:, j, :]) for i, j in pairs], 0)
    Sig = (Sig + Sig.T) / 2
    w, V = np.linalg.eigh(Sig)
    keepw = w > 0.02
    Sinv = (V[:, keepw] / w[keepw]) @ V[:, keepw].T
    prep = []
    for a, b, c in ASSIGN:                                  # everything that does not involve T
        Q, _ = np.linalg.qr(np.column_stack([np.ones(K), Em[:, c, :]]))
        sres = zn(S[:, b, :] - Q @ (Q.T @ S[:, b, :]))
        s, e = zn(S[:, b, :]), zn(E[:, c])
        e7 = zn(Em[:, c, :])
        prep.append(dict(s=s, e=e, rse=s.T @ e, Q=Q, sres=sres, e7=e7, rse7=s.T @ e7, relE=relE0, Sinv=Sinv))
    obs = stats_one(lambda a: T[:, a, :], prep)
    # reliabilities (mean correlation between presentations) and the disattenuated partial
    rel = lambda X: np.mean([np.sum(zn(X[:, i]) * zn(X[:, j]), 0) for i, j in ((0, 1), (0, 2), (1, 2))], 0)
    relT, relS, relE = rel(T), rel(S), float(rel(E[:, :, None])[0])
    rte_bar = np.mean([zn(T[:, a, :]).T @ zn(E[:, c]) for a, b, c in ASSIGN], 0)
    rse_bar = np.mean([P["rse"] for P in prep], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_ts = obs["raw"] / np.sqrt(np.outer(relT, relS))
        rho_te = rte_bar / np.sqrt(relT * relE)
        rho_se = rse_bar / np.sqrt(relS * relE)
        disatt = (rho_ts - rho_te[:, None] * rho_se[None, :]) / np.sqrt(
            (1 - rho_te[:, None] ** 2) * (1 - rho_se[None, :] ** 2))
    # session-preserving null: shift T's image labels at T's own presentation
    rng = np.random.default_rng(0)
    null = {k: np.empty((NPERM, len(REG), len(SCENE))) for k in KINDS}
    for p0 in range(0, NPERM, 100):
        nb = min(100, NPERM - p0)
        perms = F.shift_perms(T_tr, rows, nb, rng)          # [3, nb, K]
        for q in range(nb):
            r = stats_one(lambda a: T[perms[a, q], a, :], prep)
            for k in KINDS:
                null[k][p0 + q] = r[k]
    say(f"{subj}: K={K}, rel E {relE:.3f}, early dims kept {int(keepw.sum())}/7, rel S {np.round(relS, 3).tolist()}, rel T {np.round(relT, 3).tolist()} "
        f"[{(time.time() - t0) / 60:.1f} min]")
    return dict(obs=obs, null=null, disatt=disatt, relT=relT, relS=relS, relE=relE, K=K)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(C.F1MM_LOGS / "partial_early.log", "a", buffering=1)
    say = lambda m: (log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}\n"), print(m, flush=True))
    res = {s: run(s, say) for s in C.F1MM_SESSIONS}
    np.savez(OUT / "a42_results.npz", **{f"{s}_{k}_{part}": v for s, R in res.items()
                                          for part in ("obs", "null") for k, v in R[part].items()},
             **{f"{s}_{x}": np.asarray(R[x]) for s, R in res.items() for x in ("disatt", "relT", "relS", "relE")})
    rows = []
    for s, R in res.items():
        for i, reg in enumerate(REG):
            for j, sc in enumerate(SCENE):
                row = dict(subj=s, subdivision=reg, scene=sc, relT=R["relT"][i], relS=R["relS"][j], relE=R["relE"])
                for k in KINDS:
                    o, n = R["obs"][k][i, j], R["null"][k][:, i, j]
                    row[k] = o; row[f"{k}_delta"] = o - n.mean(); row[f"{k}_z"] = (o - n.mean()) / n.std()
                row["disatt"] = R["disatt"][i, j]
                rows.append(row)
    fmt = lambda r: {k: (f"{v:+.5f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
    with open(OUT / "a42_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows([fmt(r) for r in rows])
    grp = []
    for reg in REG:
        for sc in SCENE:
            rr = [r for r in rows if r["subdivision"] == reg and r["scene"] == sc]
            g = dict(subdivision=reg, scene=sc)
            for k in KINDS:
                d = np.array([r[f"{k}_delta"] for r in rr])
                t, p = stats.ttest_1samp(d, 0.0)
                g[f"{k}_mean"] = float(np.mean([r[k] for r in rr])); g[f"{k}_t"] = float(t); g[f"{k}_p"] = float(p)
                g[f"{k}_npos"] = int((d > 0).sum())
            dis = np.array([r["disatt"] for r in rr], float)
            g["disatt_mean"] = float(np.nanmean(dis)); g["disatt_n"] = int(np.isfinite(dis).sum())
            g["uni_retained_pct"] = 100 * g["uni_mean"] / g["raw_mean"] if g["raw_mean"] else np.nan
            g["multi_retained_pct"] = 100 * g["multi_mean"] / g["raw_mean"] if g["raw_mean"] else np.nan
            grp.append(g)
    with open(OUT / "a42_group.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grp[0])); w.writeheader(); w.writerows([fmt(r) for r in grp])
    print("\nscene area -> subdivision, 3-presentation design, 8 subjects (t(7) on delta vs session-preserving null)")
    print(f"{'pair':14s} {'raw r':>8s} {'t':>6s} {'n>0':>4s} | {'corr1':>8s} {'t':>6s} {'n>0':>4s} {'kept':>5s} | "
          f"{'corr7':>8s} {'t':>6s} {'n>0':>4s} {'kept':>5s} | {'uni kept':>8s}")
    for g in grp:
        kept = lambda k: 100 * g[f"{k}_mean"] / g["raw_mean"] if g["raw_mean"] else float("nan")
        print(f"{g['scene'] + '-' + g['subdivision']:14s} {g['raw_mean']:+8.4f} {g['raw_t']:+6.2f} {g['raw_npos']:>3d}/8 | "
              f"{g['corr1_mean']:+8.4f} {g['corr1_t']:+6.2f} {g['corr1_npos']:>3d}/8 {kept('corr1'):4.0f}% | "
              f"{g['corr7_mean']:+8.4f} {g['corr7_t']:+6.2f} {g['corr7_npos']:>3d}/8 {kept('corr7'):4.0f}% | "
              f"{kept('uni'):7.0f}%")


if __name__ == "__main__":
    main()
