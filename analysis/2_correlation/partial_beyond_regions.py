"""Coupling of dlPul with the cortex beyond the other thalamic regions, and theirs beyond dlPul (Supplementary
Figure 2).

    python analysis/2_correlation/partial_beyond_regions.py compute     group maps (from thal_seed_guest_fsavg.py's maps)

"dlPul beyond X" = dlPul's coupling with a vertex after removing what dlPul shares with X's image-driven signal, the
noise-corrected partial correlation of the Methods:  r(D, v) - r(X, v) r(D, X) / rel_X, with r(D, v), r(X, v) the
different-trial vertex maps, r(D, X) the different-trial correlation of the two regions and rel_X the correlation of
X's signal between different presentations. With several controls (X = vPul, LGN and dmPul together):
r(D, v) - r(X, v)' inv(Sigma_X) r(X, D). A single presentation of a thalamic region is almost all noise, so the
coefficients come from the 8-participant average and are applied to each participant's maps.
Maps (figures/figS_dlpul_beyond_others.py): group mean, shown where at least 7 of 8 participants agree in sign.
Output  {OUT}/guest_fsavg/s05_partial_maps.npz
"""
import csv
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import paper_style as P

OUT = P.C.F1MM_OUT
GF = OUT / "guest_fsavg"
SUBS = list(P.C.F1MM_SESSIONS)
S4 = ["LGN", "vPul", "dlPul", "dmPul"]
PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
# (name, seed of interest, controls, title)
MAPS = [("dl_vPul", "dlPul", ["vPul"], "dlPul beyond vPul"), ("dl_LGN", "dlPul", ["LGN"], "dlPul beyond LGN"),
        ("dl_dmPul", "dlPul", ["dmPul"], "dlPul beyond dmPul"),
        ("dl_all", "dlPul", ["vPul", "LGN", "dmPul"], "dlPul beyond vPul + LGN + dmPul"),
        ("vPul_dl", "vPul", ["dlPul"], "vPul beyond dlPul"), ("LGN_dl", "LGN", ["dlPul"], "LGN beyond dlPul"),
        ("dmPul_dl", "dmPul", ["dlPul"], "dmPul beyond dlPul")]
ROIS = [("early", ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]), ("OPA", ["OPA"]), ("PPA", ["PPA"]),
        ("RSC", ["RSC"]), ("EBA", ["EBA"]), ("IPS", ["IPS"]), ("FFA", ["FFA-1", "FFA-2"])]
EIG_CUT = 0.01


def zn(x):
    x = x - x.mean(0)
    return x / np.linalg.norm(x, axis=0)


def seed_matrix(subj):
    """between-presentation correlation matrix of the four seeds (diagonal = reliability), averaged over the 6 pairs."""
    z = np.load(GF / f"{subj}_seeds.npz", allow_pickle=True)
    lab = list(z["labels"])
    X = z["S"][[lab.index(f"{s}_both") for s in S4]].astype(np.float64)          # [4, K, 3]
    R = np.mean([zn(X[:, :, a].T).T @ zn(X[:, :, b].T) for a, b in PAIRS], 0)
    return (R + R.T) / 2


def coefficients(G):
    """group seed matrix -> {map: (seed index, [control indices], weights)}."""
    out = {}
    for name, s, ctl, _ in MAPS:
        i, cj = S4.index(s), [S4.index(c) for c in ctl]
        Sig = G[np.ix_(cj, cj)]
        w, V = np.linalg.eigh(Sig)
        k = w > EIG_CUT
        out[name] = (i, cj, (V[:, k] / w[k]) @ V[:, k].T @ G[cj, i], int(k.sum()))
    return out


def compute():
    G = np.mean([seed_matrix(s) for s in SUBS], 0)
    co = coefficients(G)
    for name, (i, cj, b, k) in co.items():
        print(f"  {name:9s} controls {[S4[j] for j in cj]} weights {np.round(b, 3).tolist()} (dims kept {k})")
    acc = {n: 0.0 for n in co}; npos = {n: 0 for n in co}; rows = []
    for subj in SUBS:
        with np.load(GF / f"{subj}_guest.npz", allow_pickle=True) as z:
            seeds, kinds = list(z["seeds"]), list(z["kinds"])
            R = z["r"][kinds.index("diff")][[seeds.index(f"{s}_both") for s in S4]].astype(np.float64)   # [4, V]
        a31 = np.load(OUT / "thal_cortex" / f"{subj}_a31.npz", allow_pickle=True)
        cols, aseeds = list(a31["cols"]), list(a31["seeds"])
        ii = [aseeds.index(f"{s}_both") for s in S4]
        obs, nm = a31["obs"][ii], a31["null_mean"][ii]                              # [4, 620]
        for name, (i, cj, b, _) in co.items():
            m = R[i] - b @ R[cj]
            acc[name] = acc[name] + np.nan_to_num(m) / len(SUBS)
            npos[name] = npos[name] + (m > 0).astype(np.int8)
            for roi, parts in ROIS:
                jj = [cols.index(f"{p}/both") for p in parts if f"{p}/both" in cols]
                f = lambda A: A[:, jj].mean(1)
                o_, n_ = f(obs)[i] - b @ f(obs)[cj], f(nm)[i] - b @ f(nm)[cj]
                rows.append(dict(subj=subj, map=name, roi=roi, value=o_ - n_, obs=o_, null=n_))
        print(subj, flush=True)
    np.savez(GF / "s05_partial_maps.npz", **{f"mean__{n}": v.astype(np.float32) for n, v in acc.items()},
             **{f"npos__{n}": v for n, v in npos.items()}, group_seed_matrix=G, seeds=np.array(S4))
    with open(GF / "s05_partial_roi_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    from scipy import stats
    for name, *_ in MAPS:
        print(f"{name:9s} " + "  ".join(
            f"{roi} {np.mean(v):+.4f}({stats.ttest_1samp(v, 0)[0]:+.1f})" for roi, _ in ROIS
            for v in [[r['value'] for r in rows if r['map'] == name and r['roi'] == roi]]))
    print(f"-> {GF}")


if __name__ == "__main__":
    compute()
