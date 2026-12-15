"""Guest et al.'s pulvinar seed voxels (contrast peak and body peak) for each participant and hemisphere.

    python analysis/1_data/guest_peak_voxels.py

Guest et al.'s published code (code/figs_gen/fig_corr_sub_to_cor.py) lists, for every participant and hemisphere,
the voxel with the highest variance explained by their contrast model and by their body model, as indices of their
1.0-mm thalamic brick. This script converts them to our 1.0-mm grid and to MNI (W-weighted MNI position, as
voxel_mni.py). Figure 3 compares the category hotspots with these voxels.
Output  {OUT}/guest_peaks/guest_peak_voxels.csv (one row per participant x model x hemisphere), guest_peak_summary.csv
"""
import csv
import numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.spatial import cKDTree
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT / "guest_peaks"
FIG = C.F1MM_OUT / "figures" / "guest_peaks"
SUBS = [f"subj0{i}" for i in range(1, 9)]
NAMES = {0: "none", 1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul", 5: "SC"}
PAD_LO = np.array([5, 10, 5])                  # PREPAREDATA.m subcortexpad [5 5 10 5 5 5]: low side of d1, d2, d3
PAD_HI = np.array([5, 5, 5])
SEEDS = ["G:V1", "G:hV4", "G:OFA", "G:FFA", "G:EBA", "G:FBA", "G:OPA", "G:PPA", "G:RSC"]

# copied verbatim from Guest's fig_corr_sub_to_cor.py, plot_fig_corr_sub_to_cor_pRF_data()
PEAKS = {
    ("contrast", "lh"): [[11, 15, 12], [10, 19, 9], [10, 17, 11], [8, 21, 10], [7, 19, 10], [9, 21, 10], [9, 17, 13],
                         [6, 18, 10]],
    ("contrast", "rh"): [[48, 18, 16], [49, 22, 9], [51, 21, 16], [53, 20, 12], [47, 20, 9], [52, 18, 12], [51, 18, 11],
                         [51, 17, 11]],
    ("body", "lh"): [[18, 14, 15], [19, 15, 14], [9, 18, 10], [16, 16, 15], [15, 15, 15], [16, 16, 13], [17, 13, 17],
                     [15, 14, 11]],
    ("body", "rh"): [[39, 16, 15], [42, 17, 14], [44, 17, 20], [45, 16, 17], [40, 16, 15], [44, 14, 15], [46, 14, 16],
                     [44, 14, 14]],
}


def fs_names():
    lut = {}
    for side, base in (("L", 8100), ("R", 8200)):
        for code, nm in {3: "AV", 4: "CeM", 5: "CL", 6: "CM", 8: "LD", 9: "LGN", 10: "LP", 11: "L-Sg", 12: "MDl",
                         13: "MDm", 15: "MGN", 16: "MV(Re)", 17: "Pc", 18: "Pf", 19: "Pt", 20: "PuA", 21: "PuI",
                         22: "PuL", 23: "PuM", 25: "R", 26: "VA", 27: "VAmc", 28: "VLa", 29: "VLp", 30: "VM",
                         33: "VPL", 34: "PaV", 35: "PuMm", 36: "PuMl"}.items():
            lut[base + code] = f"{nm}"
    return lut


def brick_corner(subj):
    """Guest's d1(1), d2(1), d3(1) (1-based func1mm indices) and the brick's far corner."""
    th = np.asarray(nib.load(str(C.f1mm_roi_dir(subj) / "thalamus.nii.gz")).dataobj) > 0
    ijk = np.argwhere(th)
    return ijk.min(0) + 1 - PAD_LO, ijk.max(0) + 1 + PAD_HI


def box_mni(subj, cols):
    """MNI mm of cached box voxels `cols`: W-weighted mean of the MNI brick voxels each one feeds (as voxel_mni.py)."""
    with np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_W.npz", allow_pickle=True) as z:
        W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    with np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_meta.npz", allow_pickle=True) as m:
        lo, hi, aff = m["brick_lo"], m["brick_hi"], m["mni_affine"]
    ijk = np.stack(np.unravel_index(np.arange(W.shape[0]), tuple(hi - lo + 1), order="F"), 1) + lo
    xyz = nib.affines.apply_affine(aff, ijk)
    Wt = W.tocsc()[:, cols]
    wsum = np.asarray(Wt.sum(0)).ravel()
    return (Wt.T @ xyz) / np.maximum(wsum, 1e-12)[:, None], wsum


def run():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    lut = fs_names()
    rows = []
    for si, subj in enumerate(SUBS):
        c0, c1 = brick_corner(subj)
        if subj == "subj01":                                        # Guest's hardcoded coords_start / coords_end
            assert list(c0) == [45, 66, 58] and list(c1) == [102, 96, 89], (c0, c1)
        rd = C.f1mm_roi_dir(subj)
        TH = np.asarray(nib.load(str(rd / "thalamus.nii.gz")).dataobj).astype(int)
        LH = np.asarray(nib.load(str(rd / "lh.thalamus.nii.gz")).dataobj).astype(int)
        RH = np.asarray(nib.load(str(rd / "rh.thalamus.nii.gz")).dataobj).astype(int)
        lab_ijk = np.argwhere(TH > 0)
        tree = cKDTree(lab_ijk)
        meta = F.meta(subj)
        box = meta["box_ijk"].astype(int)
        where = {tuple(v): i for i, v in enumerate(box)}
        with np.load(C.F1MM_OUT / "thal_nuclei" / f"{subj}_box_nuclei.npz") as z:
            nuc = z["nucleus"]
        with np.load(C.F1MM_OUT / "mni_maps" / f"{subj}_box_r.npz", allow_pickle=True) as z:
            R, seeds = z["r"], list(z["seeds"])
            assert np.array_equal(z["box_ijk"], meta["box_ijk"])
        ri = [seeds.index(f"{s}_both") for s in SEEDS]
        # same-side pulvinar voxels (NSD labels 2-4), MNI coordinates
        bl, bs = meta["box_thal_label"], meta["box_thal_side"]
        atl = nib.load(str(C.GUEST / subj / "mni" / "thalamus.nii.gz"))
        A = np.asarray(atl.dataobj).astype(int)
        for (model, hemi), lst in PEAKS.items():
            b = np.array(lst[si])
            ijk = b + c0 - 2                                        # 0-based func1mm index
            assert (ijk[0] <= 71) == (hemi == "lh")                 # Guest's hemisphere split (x <= 72, 1-based)
            lab = int(TH[tuple(ijk)])
            side = "lh" if LH[tuple(ijk)] > 0 else ("rh" if RH[tuple(ijk)] > 0 else "-")
            d, j = tree.query(ijk)
            near = NAMES[int(TH[tuple(lab_ijk[j])])]
            col = where[tuple(ijk)]
            sgn = -1 if hemi == "lh" else 1
            pul = np.where(np.isin(bl, [2, 3, 4]) & (bs == sgn))[0]
            xyz_all, _ = box_mni(subj, np.r_[col, pul])
            xyz, P = xyz_all[0], xyz_all[1:]
            m_ijk = np.round(nib.affines.apply_affine(np.linalg.inv(atl.affine), xyz)).astype(int)
            g = dict(subj=subj, model=model, hemi=hemi, brick=" ".join(map(str, b)),
                     func1mm_ijk0=" ".join(map(str, ijk)), nsd_label=NAMES[lab], nsd_side=side,
                     nearest_label=near, nearest_mm=round(float(d), 2),
                     fs_nucleus=lut.get(int(nuc[col]), f"code{int(nuc[col])}"),
                     mni_x=xyz[0], mni_y=xyz[1], mni_z=xyz[2],
                     guest_mni_label=NAMES[int(A[tuple(m_ijk)])])
            cen = P.mean(0)
            g.update(dx_medial=abs(cen[0]) - abs(xyz[0]), dy_anterior=xyz[1] - cen[1], dz_superior=xyz[2] - cen[2],
                     pct_lateral=100 * np.mean(np.abs(P[:, 0]) < abs(xyz[0])),
                     pct_anterior=100 * np.mean(P[:, 1] < xyz[1]), pct_superior=100 * np.mean(P[:, 2] < xyz[2]))
            for s, k in zip(SEEDS, ri):
                rv = R[k, pul]
                g[f"r_{s[2:]}"] = float(R[k, col])
                g[f"pct_{s[2:]}"] = 100 * float(np.mean(rv < R[k, col]))
            rows.append(g)
    keys = list(rows[0])
    with open(OUT / "guest_peak_voxels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def summary(rows):
    out = []
    num = ["mni_x", "mni_y", "mni_z", "dx_medial", "dy_anterior", "dz_superior", "pct_lateral", "pct_anterior",
           "pct_superior"] + [f"r_{s[2:]}" for s in SEEDS]
    print("\nlabels (NSD func1mm / FreeSurfer):")
    for model in ("contrast", "body"):
        for hemi in ("lh", "rh"):
            rr = [r for r in rows if r["model"] == model and r["hemi"] == hemi]
            labs = [r["nsd_label"] if r["nsd_label"] != "none" else f"({r['nearest_label']} {r['nearest_mm']:.1f}mm)"
                    for r in rr]
            print(f"  {model:8s} {hemi}: {', '.join(labs)}")
            print(f"  {'':8s}     FS: {', '.join(r['fs_nucleus'] for r in rr)}")
    for hemi in ("lh", "rh", "both"):
        sel = (lambda r: True) if hemi == "both" else (lambda r, h=hemi: r["hemi"] == h)
        for k in num:
            a = np.array([np.mean([r[k] for r in rows if r["model"] == "contrast" and r["subj"] == s and sel(r)])
                          for s in SUBS])
            b = np.array([np.mean([r[k] for r in rows if r["model"] == "body" and r["subj"] == s and sel(r)])
                          for s in SUBS])
            t, p = stats.ttest_rel(b, a)
            tb, pb = stats.ttest_1samp(b, 50.0 if k.startswith("pct") else 0.0)
            out.append(dict(hemi=hemi, measure=k, contrast_mean=a.mean(), body_mean=b.mean(), body_sd=b.std(ddof=1),
                            body_minus_contrast_t=t, p=p, body_vs_ref_t=tb, body_vs_ref_p=pb,
                            n_body_gt_contrast=int(np.sum(b > a))))
    with open(OUT / "guest_peak_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\nboth hemispheres (mean of lh, rh per subject), body vs contrast:")
    for r in out:
        if r["hemi"] == "both":
            print(f"  {r['measure']:14s} contrast {r['contrast_mean']:+8.3f}  body {r['body_mean']:+8.3f}  "
                  f"paired t {r['body_minus_contrast_t']:+6.2f} p {r['p']:.4f}  body>contrast {r['n_body_gt_contrast']}/8"
                  f"  | body vs ref t {r['body_vs_ref_t']:+6.2f} p {r['body_vs_ref_p']:.4f}")


def figure(rows):
    atl = nib.load(str(C.GUEST / "group" / "mni" / "thalamus.nii.gz"))
    A = np.asarray(atl.dataobj).astype(int)
    aff = atl.affine
    colors = {1: "#3D3D3D", 2: "#009E73", 3: "#D55E00", 4: "#CC79A7", 5: "#56B4E9"}
    views = [("axial (from above)", 2, (0, 1), "x (mm)", "y (mm)"),
             ("coronal (from behind)", 1, (0, 2), "x (mm)", "z (mm)"),
             ("sagittal, right hemisphere", 0, (1, 2), "y (mm)", "z (mm)")]
    plt.rcParams.update({"font.family": "Arial", "font.size": 6})
    fig, axs = plt.subplots(1, 3, figsize=(183 / 25.4, 70 / 25.4))
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in A.shape], indexing="ij")
    for ax, (title, proj, (a, b), xl, yl) in zip(axs, views, ):
        for lab, col in colors.items():
            m = A == lab
            if proj == 0:
                m = m & (np.arange(A.shape[0])[:, None, None] >= 92)
            mip = m.any(proj)
            g0 = np.arange(A.shape[a]) * aff[a, a] + aff[a, 3]
            g1 = np.arange(A.shape[b]) * aff[b, b] + aff[b, 3]
            if mip.any():
                ax.contourf(g0, g1, mip.T.astype(float), levels=[0.5, 1.5], colors=[col], alpha=0.18)
                ax.contour(g0, g1, mip.T.astype(float), levels=[0.5], colors=[col], linewidths=0.6)
        for model, mk, c in (("contrast", "o", "#7B2D8E"), ("body", "s", "#1B7837")):
            rr = [r for r in rows if r["model"] == model and (proj != 0 or r["hemi"] == "rh")]
            P = np.array([[r["mni_x"], r["mni_y"], r["mni_z"]] for r in rr])
            ax.scatter(P[:, a], P[:, b], s=9, marker=mk, facecolor="none", edgecolor=c, linewidth=0.6,
                       label=f"{model} peak (8 subjects)")
            for h in (("lh", "rh") if proj != 0 else ("rh",)):
                Q = np.array([[r["mni_x"], r["mni_y"], r["mni_z"]] for r in rr if r["hemi"] == h])
                ax.scatter(Q[:, a].mean(), Q[:, b].mean(), s=40, marker=mk, color=c, edgecolor="white", linewidth=0.6)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=6.5)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        if proj == 2:
            ax.set_xlim(-28, 28); ax.set_ylim(-40, -10)
        elif proj == 1:
            ax.set_xlim(-28, 28); ax.set_ylim(-18, 12)
        else:
            ax.set_xlim(-40, -10); ax.set_ylim(-18, 12)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#7B2D8E", label="contrast peak"),
         plt.Line2D([], [], marker="s", ls="", mfc="none", mec="#1B7837", label="body peak")]
    h += [matplotlib.patches.Patch(facecolor=c, alpha=0.4, label=NAMES[k]) for k, c in colors.items()]
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=5.5)
    fig.suptitle("Guest et al.'s seed voxels (argmax of pRF R2 per hemisphere), placed in MNI; open = subject, "
                 "filled = mean; outlines = Guest's group MNI atlas (projection)", fontsize=6)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"guest_peaks_mni.{ext}", dpi=600)
    plt.close(fig)


def coupling_peaks(rows):
    """Where do OUR different-trial coupling maps (cortex_thal_box_maps.py, bilateral seeds) peak? Search: box voxels
    on the seed's side within 3 mm of NSD pulvinar (labels 2-4), excluding LGN / SC voxels. Per subject x hemisphere:
    argmax and centroid of the top-20 voxels (MNI), and the distance of that centroid from Guest's body seed voxel.
    Descriptive (same data choose and score the peak)."""
    out = []
    for subj in SUBS:
        meta = F.meta(subj)
        box = meta["box_ijk"].astype(int)
        bl, bs = meta["box_thal_label"], meta["box_thal_side"]
        with np.load(C.F1MM_OUT / "mni_maps" / f"{subj}_box_r.npz", allow_pickle=True) as z:
            R, seeds = z["r"], list(z["seeds"])
        for sgn, hemi in ((-1, "lh"), (1, "rh")):
            pul = np.where(np.isin(bl, [2, 3, 4]) & (bs == sgn))[0]
            d, _ = cKDTree(box[pul]).query(box)
            side_ok = (box[:, 0] <= 71) if hemi == "lh" else (box[:, 0] > 71)
            cand = np.where((d <= 3) & side_ok & ~np.isin(bl, [1, 5]))[0]
            xyz, _ = box_mni(subj, cand)
            g = [r for r in rows if r["subj"] == subj and r["hemi"] == hemi and r["model"] == "body"][0]
            gb = np.array([g["mni_x"], g["mni_y"], g["mni_z"]])
            for s in SEEDS:
                rv = R[seeds.index(f"{s}_both"), cand]
                j, top = np.argmax(rv), np.argsort(rv)[-20:]
                ct = xyz[top].mean(0)
                out.append(dict(subj=subj, hemi=hemi, seed=s[2:], argmax_x=xyz[j, 0], argmax_y=xyz[j, 1],
                                argmax_z=xyz[j, 2], argmax_label=NAMES[int(bl[cand[j]])], top20_x=ct[0], top20_y=ct[1],
                                top20_z=ct[2], top20_to_guest_body_mm=float(np.linalg.norm(ct - gb)),
                                r_max=float(rv[j])))
    with open(OUT / "coupling_peaks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\nour coupling peaks (top-20 centroid, mean of 8; distance to Guest's body voxel):")
    for hemi in ("lh", "rh"):
        for s in SEEDS:
            rr = [r for r in out if r["hemi"] == hemi and r["seed"] == s[2:]]
            c = np.array([[r["top20_x"], r["top20_y"], r["top20_z"]] for r in rr])
            dd = np.array([r["top20_to_guest_body_mm"] for r in rr])
            nl = sum(r["argmax_label"] == "none" for r in rr)
            print(f"  {hemi} {s[2:]:4s} MNI {c.mean(0).round(1)}  dist {dd.mean():.1f} mm (range {dd.min():.1f}-"
                  f"{dd.max():.1f})  argmax outside NSD labels {nl}/8")


if __name__ == "__main__":
    rows = run()
    summary(rows)
    figure(rows)
    coupling_peaks(rows)
    print("\nwrote", OUT / "guest_peak_voxels.csv", "and", FIG / "guest_peaks_mni.png")
