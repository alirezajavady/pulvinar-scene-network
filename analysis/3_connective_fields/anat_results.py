"""Winner-take-all of the connective fields over the whole pulvinar and LGN (Figure 3A, Supplementary Figure 5).

    python analysis/3_connective_fields/anat_results.py cat4         maps and region tests
    python analysis/3_connective_fields/anat_results.py cat4_tests   the region tests again, from the saved shares

Voxels = NSD's thalamic regions (cf_c2t.py) and the anatomical pulvinar / LGN outside them (cf_c2t.py --targets anat). Each voxel
is assigned to the cortical area with the highest cross-validated best-spot correlation among the early visual (V1,
V2, V3, hV4), scene-selective (OPA, PPA, RSC), body-selective (EBA, FBA) and face-selective (OFA, FFA) areas, and then
to that area's category. The share of a region's voxels won by each category is compared with the share after the
same analysis on each of the 100 shifted datasets (chance). Region test: t(7) across participants of share minus
chance, BH-FDR over the 16 region x category tests (LGN, vPul, dlPul, dmPul x 4 categories).
Maps: each participant's one-hot winner minus its chance, moved to MNI with NSD's transform (linear), mean of the
participants where at least 5 of 8 have a value.
Output  {OUT}/connective_field/c2t_group/mni/cat4_corr_{category}_group_wholepul.nii.gz,
        {OUT}/anat_results/cat4_class.csv (with p_fdr), cat4_class_subject.csv
"""
import csv, sys, warnings
import numpy as np, nibabel as nib
from scipy import sparse, stats
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
import thal_mni_maps as TM

OUT = C.F1MM_OUT
RES = OUT / "anat_results"
SUBS = list(C.F1MM_SESSIONS)
CLS = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul", 5: "SC", 11: "PuA", 12: "PuI", 13: "PuL", 14: "PuM", 15: "LGN-FS"}
CATS = {"early": ["V1", "V2", "V3", "hV4"], "scene": ["OPA", "PPA", "RSC"], "body": ["EBA", "FBA"],
        "face": ["OFA", "FFA"]}                                  # Figure 3's four categories


def warp_whole(subj):
    """-> (Wt [brick x (thal + anat)], wsum, lo, shape, MNI affine, MNI shape), columns = thal_z order then anat_z order."""
    with np.load(OUT / "warp" / f"{subj}_box_to_mni_W.npz", allow_pickle=True) as z:
        W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    with np.load(OUT / "warp" / f"{subj}_box_to_mni_meta.npz", allow_pickle=True) as m:
        lo, hi, aff, mshape = m["brick_lo"], m["brick_hi"], m["mni_affine"], tuple(m["mni_shape"])
    with np.load(F.path(subj, "anat_meta.npz")) as a:
        acols = a["box_cols"]
    Wt = W.tocsc()[:, np.r_[F.meta(subj)["thal_cols"], acols]].tocsr()
    return Wt, np.asarray(Wt.sum(1)).ravel(), lo, tuple(hi - lo + 1), aff, mshape


def labels(subj):
    with np.load(F.path(subj, "anat_meta.npz")) as a:
        return np.r_[F.meta(subj)["thal_label"].astype(int), 10 + a["cls"].astype(int)]


def group_volume(per, warps, name, min_n=None):
    subs = list(per)
    lo, shp, aff, mshape = [warps[subs[0]][i] for i in (2, 3, 4, 5)]
    V = np.array([TM.to_brick(*warps[s][:2], np.nan_to_num(per[s]), shp) for s in subs])
    ok = np.isfinite(V).sum(0) >= (min_n or max(1, int(np.ceil(len(subs) / 2))))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g = np.where(ok, np.nanmean(V, 0), np.nan)
    crop = tuple(slice(int(x), int(x) + n) for x, n in zip(lo, shp))
    vol = np.zeros(mshape, np.float32); vol[crop] = np.nan_to_num(g)
    nib.save(nib.Nifti1Image(vol, aff), str(name))
    return g


# ------------------------------------------------------------------------------------------------ Fig 3a
CATS4 = CATS


def cat4():
    """the same winner-take-all with only early, scene, body and face competing (VWFA and IPS left out of the
    competition) -> cat4_{raw,corr}_{category}_group_wholepul.nii.gz, cat4_class.csv, cat4_class_subject.csv."""
    return cat(CATS4, "cat4", min_n=5)          # Figure 3A: at least five participants


def cat(cats=None, prefix="cat", min_n=None):
    cats = cats or CATS
    RES.mkdir(parents=True, exist_ok=True)
    rois = [r for c in cats.values() for r in c]
    cat_of = {r: c for c, v in cats.items() for r in v}
    maps, rows, warps = {}, [], {}
    for s in SUBS:
        wins = []
        for d in ("c2t", "c2t_anat"):
            A, have = [], []
            for r in rois:
                z = np.load(OUT / "connective_field" / d / s / f"{r}.npz")
                if "absent" in z.files:
                    continue
                A.append(z["cv_r"]); have.append(r)
            wins.append(np.array([cat_of[r] for r in have])[np.stack(A).argmax(0)])   # [P1, q]
        win = np.concatenate(wins, 1)
        lab = labels(s)
        assert win.shape[1] == lab.size
        for c in cats:
            w = (win == c).astype(float)
            obs, null = w[0], w[1:].mean(0)
            maps.setdefault(("raw", c), {})[s] = obs
            maps.setdefault(("corr", c), {})[s] = obs - null
            for k, nm in CLS.items():
                m = lab == k
                if m.any():
                    rows.append(dict(subj=s, cls=nm, category=c, obs=obs[m].mean(), null=null[m].mean()))
        warps[s] = warp_whole(s)
        print(s, flush=True)
    md = OUT / "connective_field" / "c2t_group" / "mni"
    for (meas, c), per in maps.items():
        group_volume(per, warps, md / f"{prefix}_{meas}_{c}_group_wholepul.nii.gz", min_n=min_n)
    with open(RES / f"{prefix}_class_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    class_tests(rows, cats, prefix)


REPORTED = ("LGN", "vPul", "dlPul", "dmPul")          # the regions whose winner-take-all tests the paper reports


def class_tests(rows, cats, prefix):
    """group test per class x category: share won minus chance share, t(7) across participants -> {prefix}_class.csv.
    p is uncorrected. p_fdr is Benjamini-Hochberg-corrected over the tests of the four regions the paper reports (LGN,
    vPul, dlPul, dmPul; for cat4 the 16 region x category tests of the Results); empty for the other classes."""
    grp = []
    for nm in CLS.values():
        for c in cats:
            sel = [r for r in rows if r["cls"] == nm and r["category"] == c]
            if len(sel) < 3:
                continue
            d = np.array([r["obs"] - r["null"] for r in sel])
            t, p = stats.ttest_1samp(d, 0)
            grp.append(dict(cls=nm, category=c, share=np.mean([r["obs"] for r in sel]),
                            chance=np.mean([r["null"] for r in sel]), t=t, p=p, npos=int((d > 0).sum()), n=d.size))
    rep = [r for r in grp if r["cls"] in REPORTED]
    q = stats.false_discovery_control([r["p"] for r in rep], method="bh")
    for r in grp:
        r["p_fdr"] = np.nan
    for r, qi in zip(rep, q):
        r["p_fdr"] = float(qi)
    fmt = lambda v: ("" if np.isnan(v) else f"{v:.4g}") if isinstance(v, float) else v
    with open(RES / f"{prefix}_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grp[0])); w.writeheader()
        w.writerows([{k: fmt(v) for k, v in r.items()} for r in grp])
    print("\nshare of a class's voxels won by each category: observed / chance (t(7), subjects above chance)")
    for nm in CLS.values():
        print(f"  {nm:7s} " + "  ".join(f"{r['category']} {r['share']:.2f}/{r['chance']:.2f} ({r['t']:+.1f}, {r['npos']}/8)"
                                         for r in grp if r["cls"] == nm))
    print(f"\nreported tests, p FDR-corrected over {len(rep)}:")
    for r in rep:
        print(f"  {r['cls']:6s} {r['category']:6s} share {r['share']:.2f} vs chance {r['chance']:.2f}  "
              f"t(7) = {r['t']:.2f}, p = {r['p_fdr']:.2g}")


def cat4_tests():
    """the group tests of cat4 again, from its saved per-participant shares (no connective-field data needed)."""
    with open(RES / "cat4_class_subject.csv", newline="") as f:
        rows = [dict(r, obs=float(r["obs"]), null=float(r["null"])) for r in csv.DictReader(f)]
    class_tests(rows, CATS4, "cat4")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["cat4"]):
        {"cat4": cat4, "cat4_tests": cat4_tests}[step]()
