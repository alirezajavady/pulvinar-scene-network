"""LAION-fMRI: group maps and tests of Figure 3 on the LAION web images (Supplementary Figure 6).

    python analysis/6_laion/laion_cf_sets_group.py --tag _p1000

From laion_cf_sets.py refit (and the run on all images, laion_cf.py, for the nucleus labels):
  per participant  region table and MNI maps (laion_cf.group on the LAION-image folder)
  group            cf_group.make: one-sample t(4) of the share of a nucleus's voxels won by each category minus chance,
                   two-sided, BH-FDR over the 20 nucleus x category tests (LGN, PuA, PuI, PuL, PuM x early, scene,
                   body, face); n/5 = participants significant against their own null (one-sided permutation p < .05);
                   group maps = mean of the participants where at least 3 of 5 have a value
Output  {LAION_OUT}/cf_sets_p1000/refit/LAION/group_mni.npz        (read by figures/figS_laion_fig3.py)
        {LAION_OUT}/cf_sets_p1000/group_T1_mni.nii.gz             participants' mean T1 in MNI (figure background)
        {OUT}/figures/laion/cf_sets/group_cf_sets_p1000.csv       every number
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import laion_cf as LC
import laion_prep as LF
import laion_cf_sets as CS
import cf_group as CG

SUBS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
C4, TCLS, ATLAS = LC.C4, LC.TCLS, LC.ATLAS
FIGD = LC.FIGD / "cf_sets"


# ------------------------------------------------------------------------------------------------ cached warp
_FIELD = {}


def warp_cached(s, native_vals, ijk, nearest=False):
    """= laion_prep.warp_to_mni, with the participant's field and MNI -> native sample points computed once."""
    if s not in _FIELD:
        shp, aff = LF.beta_grid(s)
        f_m2n = LF.load_field(LF.OUT / f"{s}_def_nat2mni.nii.gz")
        inv = np.linalg.inv(LF.CF.MNI_AFF)
        B = LF.CF.BOX
        lo = np.floor(np.array([B["x"][0], B["y"][0], B["z"][0]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) - 2
        hi = np.ceil(np.array([B["x"][1], B["y"][1], B["z"][1]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) + 3
        sub = np.indices(hi - lo).reshape(3, -1).T + lo
        q = LF.apply_field(f_m2n, sub @ LF.CF.MNI_AFF[:3, :3].T + LF.CF.MNI_AFF[:3, 3])
        ninv = np.linalg.inv(aff)
        _FIELD[s] = (shp, sub, (q @ ninv[:3, :3].T + ninv[:3, 3]).T)
    shp, sub, vi = _FIELD[s]
    vol = np.full(shp, np.nan, np.float32)
    vol[tuple(ijk.T)] = native_vals
    ok = np.isfinite(vol)
    if nearest:
        v = map_coordinates(np.nan_to_num(vol), vi, order=0, mode="constant", cval=0.0)
        m = map_coordinates(ok.astype(np.float32), vi, order=0, mode="constant", cval=0.0)
        val = np.where(m > 0.5, v, np.nan)
    else:
        num = map_coordinates(np.where(ok, vol, 0).astype(np.float32), vi, order=1, mode="constant", cval=0.0)
        den = map_coordinates(ok.astype(np.float32), vi, order=1, mode="constant", cval=0.0)
        val = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
    out = np.full(LF.CF.MNI_SHAPE, np.nan, np.float32)
    out[tuple(sub.T)] = val
    return out


# ------------------------------------------------------------------------------------------------ per participant
def complete(d, s):
    return (d / s / "targets.npz").exists() and all((d / s / f"{r}.npz").exists() for r in LC.ROIS)


def per_subject(mode, st, s, tag, root):
    d = root / mode / st
    csv_p, mni_p = FIGD / mode / st / f"{s}_cf_regions{tag}.csv", d / f"{s}_mni.npz"
    newest = max(p.stat().st_mtime for p in [d / s / "targets.npz"] + [d / s / f"{r}.npz" for r in LC.ROIS])
    if csv_p.exists() and mni_p.exists() and min(csv_p.stat().st_mtime, mni_p.stat().st_mtime) > newest:
        return
    fs = np.load(LC.cfd(tag) / f"{s}_mni.npz")["fs"]
    LC.group(s, tag, root=d, csv_path=csv_p, mni_path=mni_p, fs=fs, quiet=True)


def n_images(mode, st, subs, root, tag):
    if st == "all":
        return int(round(np.mean([int(np.load(LC.cfd(tag) / s / "targets.npz")["K"]) for s in subs])))
    return int(round(np.mean([int(np.load(root / mode / st / s / "targets.npz")["K"]) for s in subs])))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_p1000")
    ap.add_argument("--subs", default=",".join(SUBS))
    ap.add_argument("--root", default=None, help="tests only: the laion_cf_sets.py output folder")
    ap.add_argument("--figd", default=None, help="tests only: figure folder instead of figures/laion/cf_sets")
    a = ap.parse_args()
    global FIGD
    if a.figd:
        FIGD = Path(a.figd)
    t0 = time.time()
    LF.warp_to_mni = warp_cached                     # laion_cf.group looks it up at call time
    root = CS.root_of(a.tag, a.root)
    mode, st = "refit", CS.FIT
    d = root / mode / st
    subs_all = [s for s in a.subs.split(",") if s]
    subs = [s for s in subs_all if complete(d, s)]
    if len(subs) < len(subs_all):
        raise SystemExit(f"{d}: not complete for {sorted(set(subs_all) - set(subs))} (laion_cf_sets.py refit)")
    for s in subs:
        per_subject(mode, st, s, a.tag, root)
    # background: the participants' mean T1 in MNI, always written next to the outputs that the figure reads
    D_t1 = CG.dataset("laion")
    D_t1["subs"] = subs
    z = np.load(LC.cfd(a.tag) / f"{subs[0]}_mni.npz")
    root.mkdir(parents=True, exist_ok=True)
    t1 = CG.group_t1(D_t1, root / "group_T1_mni.nii.gz", z["lo"], z["shp"])
    N = len(subs)
    nimg = n_images(mode, st, subs, root, a.tag)
    D = dict(M=LC, subs=subs, figd=FIGD / mode / st, cfd=(lambda tag, d=d: d), label="LAION-fMRI",
             t1=lambda s: LF.OUT / f"{s}_moved_nat2mni.nii.gz")
    title = (f"LAION-fMRI, LAION web images ({nimg:,} per participant), {N} participants: winning cortical category "
             f"per voxel (>= {N // 2 + 1} of {N} per voxel)")
    G = CG.make(D, a.tag, title=title, t1=t1, show=False)
    FIGD.mkdir(parents=True, exist_ok=True)
    A = G.assign(option=mode, image_set=st, n_img=nimg)
    lead = ["option", "image_set", "n_img"]
    A = A[lead + [c for c in A.columns if c not in lead]]
    A.to_csv(FIGD / f"group_cf_sets{a.tag}.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    key = A[(A.kind == "FreeSurfer")]
    cols = ["region", "category", "share", "chance", "t", "pfdr_share", "n_sig"]
    print(key[cols].round(3).to_string(index=False))
    print(f"-> {FIGD / f'group_cf_sets{a.tag}.csv'}  [{(time.time() - t0) / 60:.1f} min]")

if __name__ == "__main__":
    main()
