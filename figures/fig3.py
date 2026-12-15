"""Figure 3 - connective fields: which cortical category each pulvinar voxel couples with best, and where each
category's preference peaks.

    python figures/fig3.py                 -> {OUT}/figures/paper_code/fig3.{png,pdf}

A  winner-take-all over the whole anatomical pulvinar and LGN: for every voxel, the cortical area whose best patch gave
   the highest cross-validated correlation wins (early V1-hV4, scene OPA/PPA/RSC, body EBA/FBA, face OFA/FFA); colour =
   the category whose winning share most exceeds chance (shift null) in the group map; coronal slices
                       analysis/3_connective_fields/cf_c2t.py (both target sets), anat_results.py cat4
                       -> connective_field/c2t_group/mni/cat4_corr_{category}_group_wholepul.nii.gz
   Left: where the coronal slices are - a sagittal slice of the same mean T1 at x = -16 mm (left thalamus, same scale,
   same dorsoventral window), anterior on the left, with one line per coronal slice (paper_mni.locator)
B  preference at y = -31 mm: each category's best-patch r divided by the mean over the four categories (voxels whose
   mean r > 0.01), from 1 (average) to the category's hotspot level (20th-highest value per side, mean of the two
   sides); x = Guest et al.'s seed voxels (contrast peak in the early panel, body peak in the body panel)
                       cf_category_hotspots.py -> connective_field/c2t_group/hotspots/hotspots.npz;
                       analysis/1_data/guest_peak_voxels.py -> guest_peaks/guest_peak_voxels.csv
Group maps: mean of 8 participants in MNI on their mean T1; outlines = NSD subdivisions (majority of 8).
"""
import csv, os, sys, warnings
from pathlib import Path
os.environ["PULV_ANAT"] = "1"
os.environ["PULV_WHOLEPUL"] = "1"                     # read the *_group_wholepul maps (NSD + anatomical voxels)
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import config as C
import paper_style as P
import paper_mni as M

OUT = C.F1MM_OUT
CF = OUT / "connective_field"
C4 = ["early", "scene", "body", "face"]
T4 = ["LGN", "vPul", "dlPul", "dmPul"]
HEMI = {"lh": -1, "rh": 1}
THR = 0.01                                            # preference computed where the mean best-patch r > 0.01
YB = -31                                              # slice of panel B
LOC_X, LOC_Y = -16, (-44, -12)                        # slice locator: sagittal plane and its y window (MNI mm)
W_MM = 183.0


def preference(H, cats, thr=THR):
    """each category's group best-patch r / mean over `cats`, where that mean > thr -> [len(cats), n_brick_voxels]."""
    order = [str(c) for c in H["cats"]]
    obs = H["obs"][[order.index(c) for c in cats]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(obs, 0)
    reg = H["good"] & (H["grp"] > 0) & (mean > thr)
    return np.where(reg, obs / np.where(reg, mean, 1), np.nan)


def main():
    P.style()
    S = M.setup(ns=4)
    t1 = nib.load(str(M.ANAT_DIR / "mean_T1_mni.nii.gz"))
    inv = np.linalg.inv(t1.affine)
    c0 = np.array([S["crop"][i].start for i in range(3)])
    to_idx = lambda xyz: (inv @ np.r_[xyz, 1.0])[:3] - c0
    # one scale (mm per voxel) for the locator and the coronal slices, filling the 183-mm width
    nx, nz, ny = len(S["xcols"]), S["lab"].shape[2], LOC_Y[1] - LOC_Y[0] + 1
    L0, LGAP, GAP, RM = 5.5, 3.0, 2.2, 2.5
    s = (W_MM - L0 - LGAP - 3 * GAP - RM) / (ny + 4 * nx)
    w, ih = nx * s, nz * s                                # coronal slice width, image height (mm)
    xs = lambda c: L0 + ny * s + LGAP + c * (w + GAP)    # left edge of coronal column c (mm)
    Htot = 5.0 + ih + 11.5 + 7.0 + ih + 9.0
    fig = plt.figure(figsize=(P.W2, Htot * P.MM))
    fx, fy = (lambda mm: mm / W_MM), (lambda mm: mm / Htot)
    ax_mm = lambda x, y, ww, hh: fig.add_axes([fx(x), fy(y), fx(ww), fy(hh)])
    # A: winner map + slice locator
    Cm = np.stack([M.load(CF / "c2t_group" / "mni" / f"cat4_corr_{c}_group.nii.gz", S) for c in C4])
    best = np.nanmax(np.nan_to_num(Cm, nan=-9), 0)
    win = np.where(np.isfinite(Cm).any(0) & (best > 0.02), np.nan_to_num(Cm, nan=-9).argmax(0).astype(float), np.nan)
    win[~M.inside(S)] = np.nan
    cm = ListedColormap([P.CAT[c] for c in C4])
    ya = Htot - 5.0 - ih
    for c in range(4):
        ax = ax_mm(xs(c), ya, w, ih)
        M.coronal(ax, win, S, c, cm, -0.5, len(C4) - 0.5, lr=(c == 0), outline_lw=0.7, pul_outline=False)
    M.locator(ax_mm(L0, ya, ny * s, ih), S, x_bg=LOC_X, y_range=LOC_Y, outline_lw=0.7)
    fig.text(0.005, fy(Htot - 3), "A", fontsize=8, fontweight="bold", va="center")
    yk = ya - 5.5
    fig.legend(handles=[Patch(color=P.CAT[c], label=c) for c in C4], loc="center left", ncol=4, fontsize=5.5,
               bbox_to_anchor=(fx(xs(0)) - 0.01, fy(yk)), handlelength=1, columnspacing=1.4, frameon=False)
    P.legend_lines(fig, fx(xs(2)), fy(yk), [(g, P.SUB[g]) for g in T4])
    # B: preference maps at y = -31 mm
    H = np.load(CF / "c2t_group" / "hotspots" / "hotspots.npz")
    lo, shp = H["lo"], tuple(H["shp"])
    ratio = preference(H, C4)
    shown = np.isfinite(ratio[0])                       # voxels whose mean best-patch r over the 4 categories > THR
    for nm, codes in (("pulvinar", [2, 3, 4, 11, 12, 13, 14]), ("LGN", [1, 15])):   # NSD regions + FreeSurfer nuclei
        reg = H["good"] & np.isin(H["grp"], codes)
        print(f"preference computed in {shown[reg].mean():.0%} of the {nm} voxels (mean r > {THR})")
    GV = list(csv.DictReader(open(OUT / "guest_peaks" / "guest_peak_voxels.csv")))
    gmean = {(mdl, h): np.array([[float(r[k]) for k in ("mni_x", "mni_y", "mni_z")] for r in GV
                                 if r["model"] == mdl and r["hemi"] == h]).mean(0)
             for mdl in ("contrast", "body") for h in HEMI}
    ijk = np.stack(np.unravel_index(np.arange(ratio.shape[1]), shp, order="F"), 1) + lo
    xb = nib.affines.apply_affine(H["aff"], ijk)[:, 0]
    HOT = [float(np.mean([np.sort(ratio[i][np.isfinite(ratio[i]) & (np.sign(xb) == sg)])[::-1][19] for sg in (-1, 1)]))
           for i in range(len(C4))]
    pref_cmap = ListedColormap(plt.get_cmap("hot")(np.linspace(0.30, 0.93, 256))); pref_cmap.set_bad((0, 0, 0, 0))
    yb_top = yk - 6.0
    fig.text(0.005, fy(yb_top), "B", fontsize=8, fontweight="bold", va="center")
    fig.text(0.03, fy(yb_top), f"y = {YB} mm", fontsize=5.5, color=P.INK2, va="center")
    yr = yb_top - 4.0 - ih
    iy = [i for i in range(S["t1"].shape[1]) if S["world"](1, i) == YB][0]
    S_b = dict(S, ys=np.array([iy]))
    for i, cat in enumerate(C4):
        full = np.full(t1.shape, np.nan, np.float32)
        full[lo[0]:lo[0] + shp[0], lo[1]:lo[1] + shp[1], lo[2]:lo[2] + shp[2]] = ratio[i].reshape(shp, order="F")
        v = M.mask(full[S["crop"]], S)
        v[~(v > 1.0)] = np.nan                            # only voxels that prefer this category
        ax = ax_mm(xs(i), yr, w, ih)
        M.coronal(ax, np.clip(v, 1.0, HOT[i]), S_b, 0, pref_cmap, 1.0, HOT[i], title=False, outline_lw=0.6,
                  lr=(i == 0), pul_outline=False)
        ax.set_title(cat, fontsize=6.5, fontweight="bold", color=P.CAT[cat], pad=1.5)
        mdl = "contrast" if cat == "early" else ("body" if cat == "body" else None)   # no cross in the face panel
        for xyz in ([gmean[(mdl, h)] for h in HEMI] if mdl else []):
            ii = to_idx(xyz)
            ax.plot(ii[0], ii[2], "x", ms=4.0, color="white", mew=1.8, zorder=12)
            ax.plot(ii[0], ii[2], "x", ms=4.0, color=P.INK, mew=0.8, zorder=13)
    ybot = yr - 1.5
    cax = fig.add_axes([0.62, fy(ybot - 3.4), 0.26, fy(1.6)])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), pref_cmap), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["average", "hotspot"])
    cb.set_label("preference for the category (r / mean r of the 4 categories)", fontsize=5.5, labelpad=1.5)
    cb.ax.xaxis.set_label_position("top")
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    fig.legend(handles=[Line2D([], [], marker="x", ls="", color=P.INK, mew=0.8, ms=3.5, label="Guest et al. seed voxel")],
               loc="center left", bbox_to_anchor=(fx(xs(0)), fy(ybot - 3.0)), fontsize=5.5, handlelength=1.0,
               frameon=False, borderaxespad=0)
    print("hotspot levels:", dict(zip(C4, np.round(HOT, 2))))
    print(f"scale {s:.3f} mm per voxel; coronal slices {w:.1f} x {ih:.1f} mm; figure {W_MM:.0f} x {Htot:.1f} mm")
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"fig3.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / "fig3.png")


if __name__ == "__main__":
    main()
