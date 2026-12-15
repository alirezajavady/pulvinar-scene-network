"""Loading helpers for the connective-field results (imported by cf_hotspot_subjects.py, cf_category_hotspots.py and
figures/figS_participants_fig3.py): targets() gives a participant's voxels from NSD's regions and the anatomical
pulvinar / LGN together (labels, sides, MNI positions), cvr() the cross-validated best-spot correlation of one area at
those voxels (observed and every shift), from cf_c2t.py's two runs (--targets nsd, --targets anat).
"""
import numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

CF = C.F1MM_OUT / "connective_field"
SUBS = [f"subj0{i}" for i in range(1, 9)]
PUL = [2, 3, 4, 11, 12, 13, 14]                      # NSD vPul / dlPul / dmPul, FreeSurfer PuA / PuI / PuL / PuM
LGN = [1, 15]                                        # NSD LGN, FreeSurfer LGN (outside NSD labels)
SEARCH = {"postthal": PUL + LGN, "pul": PUL}
LABEL = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul", 5: "SC", 11: "PuA", 12: "PuI", 13: "PuL", 14: "PuM", 15: "FS-LGN"}
HEMI = {"lh": -1, "rh": 1}




def targets(subj):
    """combined NSD + anatomical targets: label, side, native ijk, MNI."""
    m = F.meta(subj)
    with np.load(CF / "c2t" / subj / "targets.npz") as z:
        lab0, side0, mni0 = z["label"].astype(int), z["side"].astype(int), z["mni"].astype(float)
    with np.load(CF / "c2t_anat" / subj / "targets.npz") as z:
        lab1, side1, mni1 = z["label"].astype(int), z["side"].astype(int), z["mni"].astype(float)
    with np.load(F.path(subj, "anat_meta.npz")) as z:
        ijk1 = z["box_ijk"].astype(int)
    ijk0 = m["box_ijk"][m["thal_cols"]].astype(int)
    assert len(ijk0) == len(lab0) and len(ijk1) == len(lab1)
    vs = np.sqrt((m["affine"][:3, :3] ** 2).sum(0))
    return dict(lab=np.r_[lab0, lab1], side=np.r_[side0, side1], ijk=np.vstack([ijk0, ijk1]),
                mni=np.vstack([mni0, mni1]), vs=vs, n0=len(lab0))


def cvr(subj, roi, key="cv_r"):
    with np.load(CF / "c2t" / subj / f"{roi}.npz") as a, np.load(CF / "c2t_anat" / subj / f"{roi}.npz") as b:
        return np.concatenate([a[key], b[key]], 1).astype(np.float64)










