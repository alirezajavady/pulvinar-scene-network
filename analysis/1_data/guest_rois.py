"""Cortical area labels on fsaverage for each participant and hemisphere.

    python analysis/1_data/guest_rois.py

Each participant's native-surface area labels (prf-visualrois, floc-faces, floc-bodies, floc-places, floc-words,
Kastner2015) are moved to fsaverage by NSD's nearest-vertex mapping (orig_to_fsaverage), as in Guest et al.'s code.
The connective fields (cf_lib.py) use the same mapping to give a participant's native vertex its fsaverage betas.
Output  {OUT}/guest_rois/{subj}_compiled_rois.npz, guest_rois_counts.csv
"""
import csv
import numpy as np, nibabel as nib, scipy.io as sio, h5py
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C

NV = 163842
OUT = C.F1MM_OUT / "guest_rois"
NAMES = ["V1", "V2", "V3", "hV4", "OFA", "FFA", "aTL-faces", "EBA", "FBA", "PPA", "VWFA", "MT", "IPS", "FEF",
         "OPA", "RSC"]
TVAL = {"faces": "flocfacestval", "bodies": "flocbodiestval", "places": "flocplacestval", "words": "flocwordtval"}


def validix(subj, hemi):
    p = C.NSD / "nsddata" / "freesurfer" / subj / "surf" / f"{hemi}.orig_to_fsaverage.mat"
    try:
        ix = sio.loadmat(str(p))["validix"].ravel()
    except NotImplementedError:                                   # MATLAB v7.3
        with h5py.File(p, "r") as f:
            ix = np.array(f["validix"]).ravel()
    ix = ix.astype(np.int64) - 1                                  # ALWAYS 1-based
    assert ix.size == NV and ix.min() >= 0
    return ix


def native(subj, hemi, name):
    return np.asarray(nib.load(str(C.fs_label_dir(subj) / f"{hemi}.{name}.mgz")).dataobj).ravel()


def compile_subject(subj):
    rois = np.zeros((NV, 2, len(NAMES)), bool)
    checks = []
    for h, hemi in enumerate(("lh", "rh")):
        ix = validix(subj, hemi)
        m = lambda name: native(subj, hemi, name)[ix]
        prf, fa, bo, pl, wo, ka = (m(n) for n in ("prf-visualrois", "floc-faces", "floc-bodies",
                                                   "floc-places", "floc-words", "Kastner2015"))
        t = {k: m(v).astype(np.float64) for k, v in TVAL.items()}
        cols = [(prf == 1) | (prf == 2), (prf == 3) | (prf == 4), (prf == 5) | (prf == 6), prf == 7,
                fa == 1, (fa == 2) | (fa == 3), fa == 5, bo == 1, (bo == 2) | (bo == 3), pl == 2,
                (wo == 2) | (wo == 3), (ka == 12) | (ka == 13), (ka >= 19) & (ka <= 23), ka == 25,
                pl == 1, pl == 3]                                     # OPA, RSC (our additions)
        for j, c in enumerate(cols):
            rois[:, h, j] = c
        beaten = {k: np.any([t[k] < t[o] for o in TVAL if o != k], axis=0) for k in TVAL}
        for j in (4, 5, 6):
            rois[beaten["faces"], h, j] = False
        for j in (7, 8):
            rois[beaten["bodies"], h, j] = False
        for j in (9, 14, 15):                                         # PPA (Guest), OPA, RSC
            rois[beaten["places"], h, j] = False
        rois[beaten["words"], h, 10] = False
        # cross-check 1: NSD's fsaverage label_{subj} files (made by the same gather) must agree exactly
        pl_dir = C.FSAVG_DIR / f"label_{subj}"
        for name, arr in (("prf-visualrois", prf), ("floc-faces", fa), ("floc-places", pl)):
            f = pl_dir / f"{hemi}.{name}.mgz"
            if f.exists():
                ref = np.asarray(nib.load(str(f)).dataobj).ravel()
                checks.append(f"{hemi}.{name} vs NSD label: {'identical' if np.array_equal(ref, arr) else 'DIFFERENT'}")
        # cross-check 2: NSD's own white-to-fsaverage index, where it is on disk (subj05)
        f = C.transforms_dir(subj) / f"{hemi}.white-to-fsaverage.mgz"
        if f.exists():
            nsd_ix = np.asarray(nib.load(str(f)).dataobj).ravel().astype(np.int64) - 1
            checks.append(f"{hemi} validix vs NSD {f.name}: {'identical' if np.array_equal(nsd_ix, ix) else 'DIFFERENT'}")
    return rois, checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for subj in C.F1MM_SESSIONS:
        rois, checks = compile_subject(subj)
        np.savez_compressed(OUT / f"{subj}_compiled_rois.npz", rois=rois, names=np.array(NAMES),
                            hemis=np.array(["lh", "rh"]), source="Guest compile_ROIs.m via validix gather")
        n = rois.sum(0)                                            # [2, 14]
        missing = [f"{NAMES[j]}-{'lr'[h]}h" for h in range(2) for j in range(len(NAMES)) if n[h, j] == 0]
        for h, hemi in enumerate(("lh", "rh")):
            rows.append(dict(subj=subj, hemi=hemi, **{NAMES[j]: int(n[h, j]) for j in range(len(NAMES))}))
        print(f"{subj}: lh " + " ".join(f"{NAMES[j]}={n[0, j]}" for j in range(len(NAMES))))
        print(f"        rh " + " ".join(f"{NAMES[j]}={n[1, j]}" for j in range(len(NAMES))))
        print(f"        missing: {', '.join(missing) if missing else 'none'} | " + "; ".join(checks), flush=True)
    with open(OUT / "guest_rois_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
