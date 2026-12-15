"""LAION-fMRI: each participant's FreeSurfer thalamic nuclei on the 1.8-mm beta grid (Supplementary Figure 6).

    LAION_ROOT=... LAION_OUT=... bash analysis/6_laion/laion_fs_nuclei_run.sh       segment_subregions thalamus
    python analysis/6_laion/laion_fs_nuclei.py [sub-01 ...]                          -> {LAION_OUT}/fs_nuclei/{sub}_fs_frac.npz

FreeSurfer 7.4.1's thalamic nuclei (Iglesias et al., 2018) are segmented on the dataset's own anatomical reconstruction
(mri/norm.mgz + aseg.mgz, 0.8 mm), which shares the world space of the T1w-space betas (checked per participant). Each
1.8-mm voxel of the thalamic box gets, per nucleus and side, the fraction of 5 x 5 x 5 sub-points that fall in that
nucleus. laion_cf.py uses as targets the voxels in which PuA + PuI + PuL + PuM + LGN make up at least half.
"""
import json, sys, time
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import laion_prep as LF                                           # reads LAION_ROOT / LAION_OUT from the environment

R, PAIRS, EARLY, SCENE = LF.R, LF.PAIRS, LF.EARLY, LF.SCENE
SUBJ = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
OUTD = LF.OUT / "fs_nuclei"
FSDIR = LF.ROOT / "derivatives" / "freesurfer"
NUC = {"LGN": [9], "MGN": [15], "PuA": [20], "PuI": [21], "PuL": [22], "PuM": [23], "LP": [10], "MD": [12, 13]}
CLS = list(NUC) + ["other thalamus"]
PRES = ["LGN", "vPul", "dlPul", "dmPul"]                           # = laion_common.THAL order (columns of W)
NSUB = 5


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------------- mapping
def label_img(s):
    return nib.load(str(OUTD / s / "ThalamicNuclei.mgz"))


def align_check(s):
    """intensity r between FreeSurfer's norm.mgz and the dataset's T1w (0.8 mm) around the thalamus, at zero shift and
    at +-1 mm along each axis: zero shift must be the best if the two share world space."""
    t1 = nib.load(str(LF.p_t1_orig(s)))
    nm = nib.load(str(FSDIR / s / "mri" / "norm.mgz"))
    aseg = nib.load(str(FSDIR / s / "mri" / "aseg.mgz"))
    th = np.argwhere(np.isin(np.asarray(aseg.dataobj), [10, 49]))
    w = th @ aseg.affine[:3, :3].T + aseg.affine[:3, 3]
    lo, hi = w.min(0) - 10, w.max(0) + 10
    inv = np.linalg.inv(t1.affine)
    cor = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    v = cor @ inv[:3, :3].T + inv[:3, 3]
    a, b = np.floor(v.min(0)).astype(int).clip(0), np.ceil(v.max(0)).astype(int)
    b = np.minimum(b, np.array(t1.shape[:3]) - 1)
    ii = np.indices(tuple(b - a + 1)).reshape(3, -1).T + a
    wt = ii @ t1.affine[:3, :3].T + t1.affine[:3, 3]
    keep = np.all((wt >= lo) & (wt <= hi), 1)
    ii, wt = ii[keep], wt[keep]
    y = np.asarray(t1.dataobj, np.float32)[tuple(ii.T)]
    ninv = np.linalg.inv(nm.affine)
    ndat = np.asarray(nm.dataobj, np.float32)
    out = {}
    for name, sh in [("0", (0, 0, 0))] + [(f"{ax}{sg:+d}", tuple(sg * (np.arange(3) == i)))
                                          for i, ax in enumerate("xyz") for sg in (-1, 1)]:
        q = (wt + np.array(sh, float)) @ ninv[:3, :3].T + ninv[:3, 3]
        x = map_coordinates(ndat, q.T, order=1, mode="constant", cval=0.0)
        m = x > 0
        out[name] = float(np.corrcoef(x[m], y[m])[0, 1])
    return out


def fs_frac(s, ijk, aff):
    """[n_vox, 2 sides, len(CLS)] fraction of each 1.8 mm voxel in each FreeSurfer nucleus (5^3 sub-points)."""
    im = label_img(s)
    lab = np.asarray(im.dataobj).astype(np.int32)
    inv = np.linalg.inv(im.affine)
    o = (np.arange(NSUB) - (NSUB - 1) / 2) / NSUB
    off = np.array(np.meshgrid(o, o, o, indexing="ij")).reshape(3, -1).T
    code = {}
    for c in np.unique(lab):
        if 8100 <= c < 8300:
            k = next((i for i, cc in enumerate(NUC.values()) if c % 100 in cc), len(CLS) - 1)
            code[int(c)] = (0 if c < 8200 else 1, k)
    frac = np.zeros((len(ijk), 2, len(CLS)), np.float32)
    for i0 in range(0, len(ijk), 2000):
        q = (ijk[i0:i0 + 2000, None, :] + off[None]).reshape(-1, 3)
        w = q @ aff[:3, :3].T + aff[:3, 3]
        v = np.rint(w @ inv[:3, :3].T + inv[:3, 3]).astype(np.int64)
        ok = np.all((v >= 0) & (v < np.array(lab.shape)), 1)
        L = np.zeros(len(v), np.int32)
        L[ok] = lab[v[ok, 0], v[ok, 1], v[ok, 2]]
        L = L.reshape(-1, len(off))
        for c, (side, k) in code.items():
            frac[i0:i0 + 2000, side, k] += (L == c).mean(1)
    return frac, code


def fs_volumes(s):
    d = {}
    for line in open(OUTD / s / "ThalamicNuclei.volumes.txt"):
        p = line.split()
        if len(p) == 2:
            d[p[0]] = float(p[1])
    return d


def map_one(s):
    t0 = time.time()
    shp, aff = LF.beta_grid(s)
    th = np.load(LF.OUT / f"{s}_thal_weights.npz")
    ijk, mni, W = th["ijk"], th["mni"], th["W"]
    world = ijk @ aff[:3, :3].T + aff[:3, 3]
    al = align_check(s)
    log(f"{s}: norm.mgz vs dataset T1w around the thalamus, r at zero shift {al['0']:.4f}; best +-1 mm shift "
        f"{max(v for k, v in al.items() if k != '0'):.4f}")
    frac, code = fs_frac(s, ijk, aff)
    vox = abs(np.linalg.det(aff[:3, :3]))
    vol = fs_volumes(s)
    cover = {f"{nm}_{sd}": float(frac[:, i, CLS.index(nm)].sum() * vox / vol[f"{'Left' if i == 0 else 'Right'}-{nm}"])
             for nm in ("LGN", "PuI", "PuL", "PuM") for i, sd in enumerate("LR")}
    log(f"  share of each FreeSurfer nucleus volume inside the box (1.8 mm sampling): "
        + ", ".join(f"{k} {v:.2f}" for k, v in cover.items()))
    fr = frac.sum(1)                                                  # both sides
    outside = 1 - fr.sum(1)
    comp = np.zeros((len(PRES), len(CLS) + 1))
    for k in range(len(PRES)):
        w = W[:, k] * (W[:, k] >= 0.1)
        comp[k] = np.r_[(w[:, None] * fr).sum(0), (w * outside).sum()] / w.sum()
    rev = np.zeros((len(CLS) - 1, len(PRES) + 1))
    for c in range(len(CLS) - 1):
        f = fr[:, c]
        rev[c] = np.r_[(f[:, None] * W).sum(0), (f * (1 - W.sum(1))).sum()] / max(f.sum(), 1e-9)
    # LGN: centroids (native and MNI), distance, binary Dice (FS fraction >= .5 vs atlas probability >= .5), volumes
    cen = lambda w, p: (w[:, None] * p).sum(0) / w.sum()
    lgn = {}
    for i, sd in enumerate("LR"):
        m = np.sign(mni[:, 0]) == (-1 if sd == "L" else 1)
        wa = W[:, 0] * (W[:, 0] >= 0.1) * m
        wf = frac[:, i, 0]
        a, b = (W[:, 0] >= 0.5) & m, wf >= 0.5
        pul_a = W[:, 1:4].sum(1) * (W[:, 1:4].sum(1) >= 0.1) * m
        pul_f = frac[:, i, 2:6].sum(1)
        lgn[sd] = dict(atlas_nat=cen(wa, world), fs_nat=cen(wf, world), atlas_mni=cen(wa, mni), fs_mni=cen(wf, mni),
                       dist=float(np.linalg.norm(cen(wa, world) - cen(wf, world))),
                       dice=float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1)),
                       vol_atlas=float(wa.sum() * vox), vol_fs=float(wf.sum() * vox),
                       pul_atlas_mni=cen(pul_a, mni), pul_fs_mni=cen(pul_f, mni),
                       pul_dist=float(np.linalg.norm(cen(pul_a, world) - cen(pul_f, world))),
                       pul_dice=float(2 * ((pul_f >= 0.5) & (W[:, 1:4].sum(1) >= 0.5) & m).sum()
                                      / max((pul_f >= 0.5).sum() + ((W[:, 1:4].sum(1) >= 0.5) & m).sum(), 1)))
        log(f"  {sd} LGN: atlas MNI {np.round(lgn[sd]['atlas_mni'], 1).tolist()} vs FreeSurfer "
            f"{np.round(lgn[sd]['fs_mni'], 1).tolist()} ({lgn[sd]['dist']:.1f} mm apart), Dice {lgn[sd]['dice']:.2f}; "
            f"pulvinar centroids {lgn[sd]['pul_dist']:.1f} mm apart, Dice {lgn[sd]['pul_dice']:.2f}")
    for k, nm in enumerate(PRES):
        log(f"  atlas {nm:5s} -> FreeSurfer: " + ", ".join(f"{c} {comp[k, j]:.2f}" for j, c in enumerate(CLS + ["outside"])
                                                          if comp[k, j] >= 0.02))
    np.savez_compressed(OUTD / f"{s}_fs_frac.npz", frac=frac, cls=np.array(CLS), comp=comp, rev=rev,
                        comp_cols=np.array(CLS + ["outside thalamus"]), rev_cols=np.array(PRES + ["none"]),
                        align=json.dumps(al), cover=json.dumps(cover), lgn=json.dumps({k: {a: np.asarray(b).tolist()
                        for a, b in v.items()} for k, v in lgn.items()}), vol=json.dumps(vol))
    log(f"{s}: map done [{time.time() - t0:.0f} s]")


# ---------------------------------------------------------------------------------------------------- statistics
if __name__ == "__main__":
    subs = [a for a in sys.argv[1:] if a.startswith("sub-")] or SUBJ
    OUTD.mkdir(parents=True, exist_ok=True)
    for s in subs:
        map_one(s)
