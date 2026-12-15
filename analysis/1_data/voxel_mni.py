"""MNI position of every thalamic voxel of the 1.0-mm functional grid, used for the dorsoventral profile of Figure 2B.

    python analysis/1_data/voxel_mni.py       -> out/gradient/a52_voxels_{subj}.npz  (coords [n_vox, 3] in MNI mm,
                                                 label = NSD thalamic region, side)

The maps of the paper are moved to MNI with NSD's transform from the 1.0-mm functional space (func1pt0-to-MNI), held as
a sparse matrix W [MNI voxels x functional voxels] (analysis/1_data/warp_check.py). The MNI position of a functional
voxel is the W-weighted mean of the MNI voxels it contributes to. As a check, the script reports, per participant, the
share of voxels that land in the same region of Guest et al.'s MNI thalamus atlas and in the correct hemisphere.
"""
import numpy as np, nibabel as nib
from scipy import sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT / "gradient"
SUBS = list(C.F1MM_SESSIONS)


def native_mni(subj):
    """MNI world coordinate (mm) of every cached thalamic voxel, via NSD's func1pt0-to-MNI transform (warp_check.py)."""
    with np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_W.npz", allow_pickle=True) as z:
        W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    with np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_meta.npz", allow_pickle=True) as m:
        lo, hi, aff = m["brick_lo"], m["brick_hi"], m["mni_affine"]
    shp = tuple(hi - lo + 1)
    ijk = np.stack(np.unravel_index(np.arange(W.shape[0]), shp, order="F"), 1) + lo
    xyz = nib.affines.apply_affine(aff, ijk)                                   # [brick voxels, 3]
    meta = F.meta(subj)
    Wt = W.tocsc()[:, meta["thal_cols"]]                                       # [brick, thal]
    wsum = np.asarray(Wt.sum(0)).ravel()
    coords = (Wt.T @ xyz) / np.maximum(wsum, 1e-12)[:, None]
    return coords, wsum, meta["thal_label"], meta["thal_side"]


def check(subj, coords, wsum, lab, side):
    atl = nib.load(str(C.GUEST / subj / "mni" / "thalamus.nii.gz"))
    A = np.asarray(atl.dataobj).astype(int)
    ijk = np.round(nib.affines.apply_affine(np.linalg.inv(atl.affine), coords)).astype(int)
    ok = (wsum > 0) & np.all((ijk >= 0) & (ijk < np.array(A.shape)), 1)
    lab_mni = np.zeros(lab.size, int)
    lab_mni[ok] = A[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    same = float(np.mean(lab_mni[ok] == lab[ok]))
    in_thal = float(np.mean(lab_mni[ok] > 0))
    side_ok = float(np.mean(np.sign(coords[ok & (side != 0), 0]) == side[ok & (side != 0)]))
    return dict(mapped=float(ok.mean()), same_label=same, in_thalamus=in_thal, side_ok=side_ok)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SUBS:
        coords, wsum, lab, side = native_mni(s)
        c = check(s, coords, wsum, lab, side)
        np.savez(OUT / f"a52_voxels_{s}.npz", coords=coords, label=lab, side=side)
        print(f"{s}: mapped {c['mapped']:.3f}, inside the MNI thalamus atlas {c['in_thalamus']:.3f}, same region "
              f"{c['same_label']:.3f}, correct hemisphere {c['side_ok']:.3f}")


if __name__ == "__main__":
    main()
