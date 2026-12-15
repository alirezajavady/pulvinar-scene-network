"""NSD's transform from the 1.0-mm functional space to MNI, as a sparse matrix, and checks of it.

    python analysis/1_data/warp_check.py [subj01 ...]          default: all 8 participants

Every map of the paper is computed in the participant's own space and only the result is moved to MNI with NSD's
func1pt0-to-MNI transform (linear interpolation). This script builds that transform as a matrix W [MNI voxels x
functional voxels of the thalamic box] and checks it per participant:
  1. W reproduces NSD's own nsd_mapdata linear warp of the same map;
  2. NSD's thalamus regions warped to MNI agree with Guest et al.'s MNI thalamus atlas, and the left thalamus lands at
     negative x. NSD's Python nsd_mapdata returns MNI arrays mirrored in x relative to the MNI files of NSD and
     Guest et al., so every MNI array from it (and the transform volume) is flipped along x here.
Output  {OUT}/warp/{subj}_box_to_mni_W.npz, {subj}_box_to_mni_meta.npz, warp_check.csv
"""
import sys, csv, time
import numpy as np, nibabel as nib
from scipy import sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
from build_cache import voxel_sets, vol
from nsdcode.nsd_mapdata import NSDmapdata
import warnings; warnings.filterwarnings("ignore")

OUT = C.F1MM_OUT / "warp"


def trilinear(coords, lo, hi):
    """Sparse [n_points, n_box] trilinear weights; coords are 0-based func1mm voxel coordinates,
    the box is the inclusive bbox lo..hi in Fortran column order (the cache's box layout)."""
    n = np.array(hi) - np.array(lo) + 1
    ok = np.all((coords > -1) & (coords < 9000), 1)
    f = np.floor(coords).astype(np.int64)
    d = coords - f
    rows, cols, vals = [], [], []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (d[:, 0] if dx else 1 - d[:, 0]) * (d[:, 1] if dy else 1 - d[:, 1]) * (d[:, 2] if dz else 1 - d[:, 2])
                q = f + [dx, dy, dz] - lo
                inside = ok & np.all((q >= 0) & (q < n), 1) & (w > 0)
                r = np.flatnonzero(inside)
                rows.append(r)
                cols.append(q[r, 0] + n[0] * (q[r, 1] + n[1] * q[r, 2]))
                vals.append(w[r])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(coords.shape[0], int(np.prod(n)))), ok


def main(subs):
    OUT.mkdir(parents=True, exist_ok=True)
    nsd = NSDmapdata(str(C.NSD))
    rows = []
    for subj in subs:
        t0 = time.time()
        s = int(subj[-2:])
        R = C.f1mm_roi_dir(subj)
        g = nib.load(str(C.GUEST / subj / "mni" / "thalamus.nii.gz"))
        G = np.asanyarray(g.dataobj).astype(int)
        th = vol(R / "thalamus.nii.gz").astype(float)
        W_ = np.asarray(nsd.fit(s, "func1pt0", "MNI", th, interptype="nearest", badval=0)).astype(int)[::-1]
        assert W_.shape == G.shape, (W_.shape, G.shape)
        for k, nm in C.THAL_NAMES.items():
            a, b = W_ == k, G == k
            dice = 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
            shift = np.linalg.norm(np.argwhere(a).mean(0) - np.argwhere(b).mean(0)) if a.any() and b.any() else np.nan
            rows.append(dict(subj=subj, label=nm, n_warped=int(a.sum()), n_guest=int(b.sum()),
                             dice=round(float(dice), 4), centroid_shift_mm=round(float(shift), 3)))
        # orientation: left thalamus must sit at negative RAS x in Guest's header
        lhw = np.asarray(nsd.fit(s, "func1pt0", "MNI", (vol(R / "lh.thalamus.nii.gz") > 0).astype(float),
                                 interptype="nearest", badval=0))[::-1] > 0
        xL = nib.affines.apply_affine(g.affine, np.argwhere(lhw).mean(0))[0]
        # continuous map, linear: range check, then our sparse matrix vs nsd_mapdata
        mean_epi = vol(C.f1mm_dir(subj) / "mean.nii.gz").astype(np.float64)
        lin = np.asarray(nsd.fit(s, "func1pt0", "MNI", mean_epi, interptype="linear", badval=np.nan))[::-1]
        inrange = np.nanmin(lin) >= mean_epi.min() - 1e-6 and np.nanmax(lin) <= mean_epi.max() + 1e-6
        V = voxel_sets(subj)
        m0, m1 = V["mni_lo"], V["mni_hi"]
        T = vol(C.transforms_dir(subj) / "func1pt0-to-MNI.nii.gz")[::-1][m0[0]:m1[0] + 1, m0[1]:m1[1] + 1, m0[2]:m1[2] + 1]
        coords = T.reshape(-1, 3, order="F").astype(np.float64) - 1.0
        W, ok = trilinear(coords, V["box_lo"], V["box_hi"])
        bijk = np.stack(np.unravel_index(V["idx"]["box"], V["shape"], order="F"), 1)
        mine = W @ mean_epi[bijk[:, 0], bijk[:, 1], bijk[:, 2]]
        ref = lin[m0[0]:m1[0] + 1, m0[1]:m1[1] + 1, m0[2]:m1[2] + 1].ravel(order="F")
        full = np.asarray(W.sum(1)).ravel() > 1 - 1e-9                 # all 8 neighbours inside the box
        diff = np.nanmax(np.abs(mine[full] - ref[full])) if full.any() else np.nan
        # coverage of the brick core (the atlas bbox itself, without the 4 mm pad) by the cached box
        core = np.zeros(tuple(m1 - m0 + 1), bool)
        core[4:-4, 4:-4, 4:-4] = True
        core_cov = full[core.ravel(order="F")].mean()
        # 5. Guest's own route must reproduce their atlas
        anat = vol(C.NSD / "nsddata" / "ppdata" / subj / "anat" / "roi" / "thalamus.nii.gz").astype(float)
        rep = np.asarray(nsd.fit(s, "anat0pt8", "MNI", anat, interptype="wta", badval=0)).astype(int)[::-1]
        same = float((rep == G).mean())
        sparse.save_npz(OUT / f"{subj}_box_to_mni_W.npz", W)
        np.savez(OUT / f"{subj}_box_to_mni_meta.npz", brick_lo=m0, brick_hi=m1, box_lo=V["box_lo"],
                 box_hi=V["box_hi"], mni_shape=np.array(G.shape), mni_affine=g.affine, valid=ok, full=full,
                 note="rows: LPI brick voxels (NSD/Guest MNI file order, origin [92 127 73]) in Fortran order "
                      "over brick_lo..brick_hi; columns: cache box voxels")
        d = [r for r in rows if r["subj"] == subj]
        print(f"{subj}: Dice " + " ".join(f"{r['label']} {r['dice']:.2f}" for r in d) +
              f" | max centroid shift {max(r['centroid_shift_mm'] for r in d):.2f} mm | lh x = {xL:+.1f} mm"
              f" | linear in range {inrange} | W vs nsd_mapdata max|diff| {diff:.2e} | box covers {full.mean():.1%} of"
              f" the padded brick, {core_cov:.1%} of its core | Guest route reproduces atlas: {same:.6%} of voxels"
              f" | {time.time() - t0:.0f} s", flush=True)
        rows[-1]["guest_route_identical_frac"] = same
    for r in rows:
        r.setdefault("guest_route_identical_frac", "")
    with open(OUT / "warp_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a.startswith("subj")] or list(C.F1MM_SESSIONS))
