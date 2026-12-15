"""FreeSurfer thalamic nuclei on the 1.0-mm functional grid, and the share of each NSD thalamic region in each nucleus.

    segment_subregions thalamus --cross subjNN --sd {NSD}/nsddata/freesurfer --out-dir {OUT}/thal_nuclei/subjNN
                                                   (FreeSurfer 7.4.1, Linux / WSL; Iglesias et al., 2018)
    python analysis/1_data/fs_nuclei_map.py map      -> out/thal_nuclei/{subj}_box_nuclei.npz  (nucleus code per voxel)
    python analysis/1_data/fs_nuclei_map.py overlap  -> out/thal_nuclei/a51_overlap.csv        (composition table)

The nuclei are segmented on NSD's anatomical reconstruction (0.8 mm). Every voxel of the 1.0-mm functional grid around
the thalamus takes the nucleus of the nearest FreeSurfer voxel (nearest-neighbor). NSD's 1.0-mm functional affine is
generic, so the correspondence between the functional and anatomical spaces is taken from NSD's two transforms to MNI
(func1pt0-to-MNI and anat0pt8-to-MNI), which give the functional and the anatomical coordinate of every MNI point.
Nuclei used: PuA, PuI, PuL, PuM (pulvinar), LGN, LP, MD. These voxels define the anatomical pulvinar outside NSD's
regions (analysis/1_data/anat_targets.py), and the composition table gives the share of each NSD region in each nucleus
(e.g. dlPul: 76 % PuM, 18 % PuL).
"""
import sys, csv
import numpy as np, nibabel as nib
from scipy.spatial import cKDTree
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT / "thal_nuclei"
SUBS = list(C.F1MM_SESSIONS)
NUC = {"PuA": [20], "PuI": [21], "PuL": [22], "PuM": [23], "LGN": [9], "LP": [10], "MD": [12, 13]}   # code % 100
NSDSUB = {"vPul": 2, "dlPul": 3, "dmPul": 4, "LGN_nsd": 1}
# ------------------------------------------------------------------------------------------ mapping
def box_to_fs(subj):
    meta = F.meta(subj)
    box = meta["box_ijk"].astype(np.float64)                                   # 0-based func1mm indices
    tf = np.asarray(nib.load(str(C.transforms_dir(subj) / "func1pt0-to-MNI.nii.gz")).dataobj, np.float64)
    ta = np.asarray(nib.load(str(C.transforms_dir(subj) / "anat0pt8-to-MNI.nii.gz")).dataobj, np.float64)
    fc, ac = tf.reshape(-1, 3) - 1.0, ta.reshape(-1, 3) - 1.0
    lo, hi = box.min(0) - 3, box.max(0) + 3
    ok = np.all(np.isfinite(fc) & np.isfinite(ac), 1) & np.all(fc >= lo, 1) & np.all(fc <= hi, 1) & (ac.min(1) > 0)
    fc, ac = fc[ok], ac[ok]
    d, j = cKDTree(fc).query(box, k=8)
    w = 1.0 / np.maximum(d, 1e-3)
    anat = (ac[j] * w[..., None]).sum(1) / w.sum(1, keepdims=True)              # anat0pt8 voxel coords
    an = nib.load(str(C.NSD / "nsddata" / "ppdata" / subj / "anat" / "roi" / "thalamus.nii.gz"))
    fsdir = C.NSD / "nsddata" / "freesurfer" / subj / "mri"
    aseg = nib.load(str(fsdir / "aseg.mgz"))
    nuc = nib.load(str(OUT / subj / "ThalamicNuclei.FSvoxelSpace.mgz"))
    assert np.allclose(nuc.affine, aseg.affine)
    world = nib.affines.apply_affine(an.affine, anat)
    v = np.round(nib.affines.apply_affine(np.linalg.inv(aseg.affine), world)).astype(int)
    A, N = np.asarray(aseg.dataobj), np.asarray(nuc.dataobj)
    inb = np.all((v >= 0) & (v < np.array(A.shape)), 1)
    lab_aseg, lab_nuc = np.zeros(len(box), int), np.zeros(len(box), int)
    lab_aseg[inb] = A[v[inb, 0], v[inb, 1], v[inb, 2]]
    lab_nuc[inb] = N[v[inb, 0], v[inb, 1], v[inb, 2]]
    # also NSD's anat0pt8 ROI label at the mapped point (func ROI vs anat ROI agreement)
    AR = np.asarray(an.dataobj).astype(int)
    va = np.round(anat).astype(int)
    inb2 = np.all((va >= 0) & (va < np.array(AR.shape)), 1)
    lab_anatroi = np.zeros(len(box), int); lab_anatroi[inb2] = AR[va[inb2, 0], va[inb2, 1], va[inb2, 2]]
    bl = meta["box_thal_label"]
    chk = dict(pulv_in_fs_thal=float(np.isin(lab_aseg[np.isin(bl, [2, 3, 4])], [10, 49]).mean()),
               lgn_on_fs_lgn=float((lab_nuc[bl == 1] % 100 == 9).mean()),
               func_vs_anat_roi=float(np.mean(lab_anatroi[bl > 0] == bl[bl > 0])),
               interp_dist_mm=float(np.median(d[:, 0])))
    np.savez(OUT / f"{subj}_box_nuclei.npz", nucleus=lab_nuc, aseg=lab_aseg, anat_roi=lab_anatroi, **chk)
    return chk


# ------------------------------------------------------------------------------------------ coupling
def groups(subj):
    meta = F.meta(subj)
    with np.load(OUT / f"{subj}_box_nuclei.npz") as z:
        nuc = z["nucleus"]
    bl = meta["box_thal_label"]
    bs = meta["box_thal_side"]
    G = {}
    for nm, codes in NUC.items():
        for side, base in (("L", 8100), ("R", 8200)):
            G[f"{nm}_{side}"] = np.flatnonzero(np.isin(nuc, [base + c for c in codes]))
        G[f"{nm}_both"] = np.concatenate([G[f"{nm}_L"], G[f"{nm}_R"]])
    for nm, k in NSDSUB.items():
        G[f"{nm}_both"] = np.flatnonzero(bl == k)
        for side, sv in (("L", -1), ("R", 1)):
            G[f"{nm}_{side}"] = np.flatnonzero((bl == k) & (bs == sv))
    return {k: v for k, v in G.items() if v.size >= 10}


def overlap():
    """share of each NSD thalamic region's voxels in each FreeSurfer nucleus, per participant -> a51_overlap.csv"""
    ov = []
    for s in SUBS:
        meta = F.meta(s)
        with np.load(OUT / f"{s}_box_nuclei.npz") as z:
            nuc = z["nucleus"] % 100 * (z["nucleus"] > 0)
        bl = meta["box_thal_label"]
        for nm, k in (("vPul", 2), ("dlPul", 3), ("dmPul", 4), ("LGN", 1)):
            m = bl == k
            row = dict(subj=s, nsd=nm, n=int(m.sum()))
            for fn, codes in NUC.items():
                row[fn] = float(np.isin(nuc[m], codes).mean())
            row["other_or_none"] = 1 - sum(row[fn] for fn in NUC)
            ov.append(row)
    with open(OUT / "a51_overlap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ov[0])); w.writeheader()
        w.writerows([{k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()} for r in ov])
    print("composition of the NSD regions by FreeSurfer nuclei (mean of 8 participants):")
    for nm in ("vPul", "dlPul", "dmPul", "LGN"):
        rr = [r for r in ov if r["nsd"] == nm]
        print(f"  {nm:5s} " + "  ".join(f"{fn} {np.mean([r[fn] for r in rr]):.2f}" for fn in list(NUC) + ["other_or_none"]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "map" in sys.argv:
        for s in SUBS:
            if not (OUT / s / "ThalamicNuclei.FSvoxelSpace.mgz").exists():
                print(f"{s}: segmentation missing"); continue
            c = box_to_fs(s)
            print(f"{s}: NSD pulvinar in FS thalamus {c['pulv_in_fs_thal']:.3f}, NSD LGN on FS LGN {c['lgn_on_fs_lgn']:.3f}, "
                  f"func ROI = anat ROI at mapped point {c['func_vs_anat_roi']:.3f}, median sample distance "
                  f"{c['interp_dist_mm']:.2f} mm")
    if "overlap" in sys.argv:
        overlap()
