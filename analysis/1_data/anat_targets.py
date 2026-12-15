"""The anatomical pulvinar and LGN outside NSD's thalamic regions, as extra targets for the connective fields.

    python analysis/1_data/anat_targets.py [subj01 ...]

NSD's regions (LGN, vPul, dlPul, dmPul) cover only part of the anatomical pulvinar. The voxels of the 1.0-mm grid
whose FreeSurfer nucleus (fs_nuclei_map.py) is PuA, PuI, PuL, PuM or LGN and that carry no NSD label are added as
targets, so that Figure 3 covers the whole pulvinar.
Output  {OUT}/cache/{subj}_anat_z.npy    [n_trials, n_voxels] z-scored within each session (same layout as thal_z)
        {OUT}/cache/{subj}_anat_meta.npz nucleus class (1 PuA, 2 PuI, 3 PuL, 4 PuM, 5 LGN), side, MNI position
Check: the same code reproduces the cache's z-scored values at NSD's own thalamic voxels.
"""
import sys
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
from guest_peak_voxels import box_mni

CLS = {20: 1, 21: 2, 22: 3, 23: 4, 35: 4, 36: 4, 9: 5}          # FreeSurfer code % 100 -> class
CLS_NAMES = {1: "PuA", 2: "PuI", 3: "PuL", 4: "PuM", 5: "LGN"}


def load_z_fast(subj, part, cols):
    path = F.path(subj, f"{part}_raw.npy")
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
        off = f.tell()
    assert not fortran and len(shape) == 2
    with np.load(F.path(subj, "stats.npz")) as st:
        mu, sd = st[f"{part}_mu"][:, cols], st[f"{part}_sd"][:, cols]
    tps, nc = C.TRIALS_PER_SESSION, shape[1]
    out = np.empty((shape[0], cols.size), np.float32)
    buf = np.empty((tps, nc), dtype)
    with open(path, "rb", buffering=0) as f:
        for s in range(mu.shape[0]):
            f.seek(off + s * tps * nc * dtype.itemsize)
            f.readinto(memoryview(buf).cast("B"))
            sds = np.where(sd[s] > 0, sd[s], 1.0)
            out[s * tps:(s + 1) * tps] = (buf[:, cols] - mu[s].astype(np.float64)) / sds
    return out


def run(subj):
    m = F.meta(subj)
    bl = m["box_thal_label"]
    with np.load(C.F1MM_OUT / "thal_nuclei" / f"{subj}_box_nuclei.npz") as z:
        nuc = z["nucleus"].astype(int)
    code = np.where(nuc > 8000, nuc % 100, 0)
    cls = np.array([CLS.get(int(c), 0) for c in code])
    cols = np.flatnonzero((cls > 0) & (bl == 0))
    side = np.where(nuc[cols] // 100 == 81, -1, np.where(nuc[cols] // 100 == 82, 1, 0)).astype(np.int8)
    assert np.all(side != 0)
    chk = m["thal_cols"][:50]                                       # NSD voxels: must equal thal_z
    Z = load_z_fast(subj, "box", np.r_[chk, cols])
    Zt = np.load(F.path(subj, "thal_z.npy"), mmap_mode="r")[:, :50]
    err = float(np.abs(Z[:, :50] - Zt).max())
    assert err < 1e-4, err
    Z = np.ascontiguousarray(Z[:, 50:])
    mni, wsum = box_mni(subj, cols)
    mni[wsum <= 0] = np.nan
    np.save(F.path(subj, "anat_z.npy"), Z)
    np.savez(F.path(subj, "anat_meta.npz"), box_cols=cols, fs_code=nuc[cols], cls=cls[cols].astype(np.int8), side=side,
             mni=mni.astype(np.float32), box_ijk=m["box_ijk"][cols])
    cnt = {CLS_NAMES[k]: int(np.sum(cls[cols] == k)) for k in CLS_NAMES}
    print(f"{subj}: {cols.size} voxels {cnt}, L {int((side < 0).sum())} / R {int((side > 0).sum())}; "
          f"z path = thal_z to {err:.1e}; {Z.nbytes / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    for s in [a for a in sys.argv[1:] if a.startswith("subj")] or list(C.F1MM_SESSIONS):
        run(s)
