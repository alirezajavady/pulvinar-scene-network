"""Preference of each pulvinar / LGN voxel for each cortical category (Figure 3B).

    python analysis/3_connective_fields/cf_category_hotspots.py compute   -> {OUT}/connective_field/c2t_group/hotspots/

Category value at a voxel = the cross-validated best-spot correlation (cf_c2t.py, both target sets) averaged over the
category's areas (early V1-hV4, scene OPA/PPA/RSC, body EBA/FBA, face OFA/FFA). Each participant's map is moved to MNI with NSD's transform; group = mean where at least 5 of
8 participants have a value. figures/fig3.py divides each category's value by the mean over the four categories (where
that mean > 0.01). The hotspots in the text are computed per participant by cf_hotspot_subjects.py.
Output  hotspots.npz: obs [category, MNI brick voxel] group map, good (>= 5 participants), grp (NSD region or 10 +
        FreeSurfer class of each voxel), brick position (lo, shp, aff), cats
"""
import numpy as np, nibabel as nib
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
import anat_results as AR
import cf_targets as BP
import thal_mni_maps as TM

OUT = C.F1MM_OUT / "connective_field" / "c2t_group" / "hotspots"
SUBS = BP.SUBS
CATS = AR.CATS


def compute():
    OUT.mkdir(parents=True, exist_ok=True)
    acc, cnt, meta = None, None, None
    for subj in SUBS:
        T = BP.targets(subj)
        keep = T["lab"] != 5                                                    # no SC
        Wt, _, lo, shp, aff, mshape = AR.warp_whole(subj)
        Wk = Wt[:, np.flatnonzero(keep)]
        wsum = np.asarray(Wk.sum(1)).ravel()
        ok = wsum >= 0.5
        meta = (lo, shp, aff)
        if acc is None:
            acc = np.zeros((len(CATS), ok.size), np.float64); cnt = np.zeros(ok.size, np.int16)
        cnt += ok
        for ci, rr in enumerate(CATS.values()):
            v = np.mean([BP.cvr(subj, r)[0] for r in rr], 0)[keep]               # observed, per voxel
            b = np.asarray(Wk @ v).ravel()                                       # -> MNI brick
            b[ok] /= wsum[ok]
            b[~ok] = 0
            acc[ci] += b
        print(subj, "done", flush=True)
    lo, shp, aff = meta
    good = cnt >= 5                     # at least five participants (Figure 3B)
    obs = np.where(good, acc / np.maximum(cnt, 1), np.nan)                      # [cat, brick]
    # voxel class: NSD majority region, else FreeSurfer group class (>= 3 of 8 participants)
    lab = TM.atlas_majority(lo, shp).reshape(-1, order="F")
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    fs = np.asarray(nib.load(str(C.F1MM_OUT / "pulvinar_anat" / "group_fs_nuclei_mni.nii.gz")).dataobj)[crop]
    fs = fs.reshape(-1, order="F")
    grp = np.where(np.isin(lab, [1, 2, 3, 4]), lab, np.where(np.isin(fs, [1, 2, 3, 4, 5]), 10 + fs, 0))
    np.savez_compressed(OUT / "hotspots.npz", obs=obs.astype(np.float32), grp=grp, good=good, lo=lo, shp=np.array(shp),
                        aff=aff, cats=np.array(list(CATS)))
    print("->", OUT / "hotspots.npz")


if __name__ == "__main__":
    compute()
