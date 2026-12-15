"""Helpers for moving thalamic maps to MNI space (imported by the figure and analysis scripts).

to_brick() applies NSD's transform from the 1.0-mm functional space to MNI (the sparse matrix of
analysis/1_data/warp_check.py, linear interpolation), normalised by the weight that comes from the voxels with data
and kept where that weight is >= 0.5. atlas_majority() gives each MNI voxel the thalamic region most participants'
warped NSD labels give it (the outlines of the figures).
"""
import numpy as np, nibabel as nib

import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C

SUBS = list(C.F1MM_SESSIONS)


def to_brick(Wt, wsum, v, shp):
    out = np.full(Wt.shape[0], np.nan, np.float32)
    ok = wsum >= 0.5
    out[ok] = (Wt @ v.astype(np.float64))[ok] / wsum[ok]
    return out.reshape(shp, order="F")                            # rows are Fortran order over brick_lo..brick_hi


def atlas_majority(lo, shp):
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    st = np.array([np.asarray(nib.load(str(C.GUEST / s / "mni" / "thalamus.nii.gz")).dataobj[crop]).astype(np.int8)
                   for s in SUBS])
    cnt = np.array([(st == k).sum(0) for k in range(1, 6)])
    return np.where((st > 0).mean(0) >= 0.5, cnt.argmax(0) + 1, 0)
