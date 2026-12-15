"""Helpers shared by the LAION-fMRI scripts (imported by laion_prep.py as CF).

MNI grid of NSD's template (MNI_SHAPE, MNI_AFF) and the window around both thalami (BOX); NSD's group thalamus atlas
(group_prob: probability of LGN, vPul, dlPul, dmPul over the 8 NSD participants' MNI atlases); Benjamini-Hochberg FDR;
a sequential .npy writer.
"""
import time
import numpy as np
import nibabel as nib
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C

GUEST = C.BASE / "Guestetal2021_data"
NSD_SUBJ = [f"subj0{i}" for i in range(1, 9)]
MNI_SHAPE = (182, 218, 182)
MNI_AFF = np.array([[1., 0, 0, -91], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])
THAL = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul"}
BOX = dict(x=(-32, 32), y=(-42, -4), z=(-16, 26))           # MNI window around both thalami (mm)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def group_prob():
    """[4, 182, 218, 182] probability of LGN, vPul, dlPul, dmPul over the 8 NSD participants' MNI atlases."""
    st = np.stack([np.asarray(nib.load(str(GUEST / s / "mni" / "thalamus.nii.gz")).dataobj).astype(np.int8)
                   for s in NSD_SUBJ])
    return np.stack([(st == k).mean(0) for k in THAL]).astype(np.float32)


def _npy_writer(path, shape, dtype):
    """sequential .npy writer (header + appended rows; avoids a memmap of the whole file)."""
    f = open(path, "wb")
    np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
                                             "fortran_order": False, "shape": tuple(shape)})
    return f






def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out
