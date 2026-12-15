"""Supplementary Figure 6 - Figure 3 in LAION-fMRI, on the LAION web images.

    LAION_OUT=<LAION working folder> python figures/figS_laion_fig3.py
    -> {FIGURES_OUT}/figS_laion_fig3_LAION.{png,pdf}

Layout, slices, colour scale and display rules are those of Figure 3 (fig3.py). What differs, because LAION-fMRI has
no functionally defined subregions of the thalamus:
* outlines = the participants' own FreeSurfer thalamic nuclei (LGN, PuA, PuI, PuL, PuM); in MNI, the most common nucleus
  where at least 3 of the 5 participants have one; maps are shown inside these nuclei;
* background = the mean T1 of the 5 participants in MNI (each registered to NSD's MNI template with SynthMorph);
* group maps = mean of the 5 participants where at least 3 have a value;
* no crosses for Guest et al.'s seed voxels (those are NSD participants' voxels);
* panel B shows the same share of voxels as Figure 3's threshold (mean r > 0.01) keeps in NSD (computed here from NSD's
  hotspots.npz), because LAION's best-spot correlations are smaller.
Input: the connective fields of Figure 3 computed on the LAION web images (analysis/6_laion/laion_cf_sets.py refit,
1,000 session-preserving shifts; laion_cf_sets_group.py):
    {LAION_OUT}/cf_sets_p1000/refit/LAION/group_mni.npz, {LAION_OUT}/cf_sets_p1000/group_T1_mni.nii.gz
"""
import os, sys, warnings
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import config as C
import paper_style as P
import paper_mni as M

LAION_OUT = Path(os.environ.get("LAION_OUT", str(C.F1MM_OUT / "laion")))
SETS = LAION_OUT / "cf_sets_p1000"
C4 = ["early", "scene", "body", "face"]
FS5 = ["LGN", "PuA", "PuI", "PuL", "PuM"]               # codes 1..5 of group_mni.npz 'fs' (cf_group.TCLS)
FSCOL = {"LGN": P.SUB["LGN"], "PuA": "#8C6D31", "PuI": "#332288", "PuL": "#117733", "PuM": "#AA4499"}
DIFF = 0.02                                            # Figure 3: blank where no category exceeds chance by > 0.02
NSD_THR = 0.01                                         # Figure 3's preference threshold in NSD
YB = -31
LOC_X, LOC_Y, LOC_XPROJ = -16, (-44, -12), (-34, -1)
W_MM = 183.0


def nsd_keep():
    """share of NSD's pulvinar and LGN voxels that Figure 3's threshold keeps (mean best-patch r > 0.01)."""
    with np.load(C.F1MM_OUT / "connective_field" / "c2t_group" / "hotspots" / "hotspots.npz") as H:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(H["obs"][:4], 0)                 # early, scene, body, face
        base = H["good"] & (H["grp"] > 0) & np.isfinite(mean)
        return float((base & (mean > NSD_THR)).sum() / base.sum())


def setup(name):
    """the image set's group maps on the display window of Figure 3 (anat mode: x -27..27, y -40..-16, z -11..21 mm)."""
    Z = dict(np.load(SETS / "refit" / name / "group_mni.npz"))
    t1img = nib.load(str(SETS / "group_T1_mni.nii.gz"))
    aff, mshape = t1img.affine, t1img.shape
    inv = np.linalg.inv(aff)
    idx = lambda a_, v: int(round(inv[a_, a_] * v + inv[a_, 3]))
    lo = np.array([idx(0, M.XR_ANAT[0]), idx(1, M.YR_ANAT[0]), idx(2, M.ZR_ANAT[0])])
    hi = np.array([idx(0, M.XR_ANAT[1]), idx(1, M.YR_ANAT[1]), idx(2, M.ZR_ANAT[1])])
    crop = tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi))
    blo, bshp = Z["lo"].astype(int), tuple(int(n) for n in Z["shp"])
    bcrop = tuple(slice(int(a), int(a) + n) for a, n in zip(blo, bshp))

    def full(brick, fill=np.nan):
        v = np.full(mshape, fill, np.float32)
        v[bcrop] = brick
        return v

    fs_full = full(Z["fs"].astype(np.float32), 0).astype(int)
    T1 = np.asarray(t1img.dataobj, np.float32)
    S = dict(crop=crop, lab=fs_full[crop], ys=np.array([idx(1, y) - lo[1] for y in M.YS_ANAT]), aff=aff, lo=lo,
             world=lambda a_, i: int(round(aff[a_, a_] * (i + lo[a_]) + aff[a_, 3])), t1=T1[crop],
             t1full=T1, fsfull=fs_full, idx=idx)
    S["t1lim"] = np.percentile(S["t1"], [2, 99.5])
    S["inside"] = S["lab"] > 0
    return Z, S, full


def coronal(ax, vol, S, c, cmap, vmin, vmax, title=True, outline_lw=0.6, lr=False):
    """paper_mni.coronal (anat mode) with the FreeSurfer nuclei as outlines."""
    y = S["ys"][c]
    lb = S["lab"][:, y, :]
    ax.imshow(S["t1"][:, y, :].T, origin="lower", cmap="gray", vmin=S["t1lim"][0], vmax=S["t1lim"][1],
              interpolation="nearest")
    ax.imshow(np.where(lb > 0, 0.0, np.nan).T, origin="lower", cmap=ListedColormap([M.SILHOUETTE]),
              interpolation="nearest")
    ax.imshow(vol[:, y, :].T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for k, nm in enumerate(FS5, 1):
        m = (lb == k).T.astype(float)
        if m.any():
            ax.contour(m, [0.5], colors=[FSCOL[nm]], linewidths=outline_lw)
    if title:
        ax.set_title(f"y = {S['world'](1, y)} mm", fontsize=5.5, color=P.INK2, pad=1.5)
    if lr:
        ax.text(0.02, 0.02, "L", transform=ax.transAxes, fontsize=5, color=P.INK)
        ax.text(0.98, 0.02, "R", transform=ax.transAxes, fontsize=5, color=P.INK, ha="right")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def locator(ax, S, outline_lw=0.6, fs=4.8, title="side view (left)"):
    """paper_mni.locator with the LAION mean T1 and the FreeSurfer nuclei of the left hemisphere projected onto the
    sagittal plane (each nucleus solid; no separate dashed outline, the nuclei are the anatomical pulvinar)."""
    idx = S["idx"]
    (x0, x1), (y0, y1), (z0, z1) = [sorted((idx(a_, r[0]), idx(a_, r[1])))
                                    for a_, r in ((0, LOC_XPROJ), (1, LOC_Y), (2, M.ZR_ANAT))]
    sl = S["t1full"][idx(0, LOC_X), y0:y1 + 1, z0:z1 + 1]                 # [y, z]
    fsc = S["fsfull"][x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
    ny, nz = sl.shape
    view = lambda m: m[::-1].T                                            # anterior on the left
    ax.imshow(view(sl), origin="lower", cmap="gray", vmin=S["t1lim"][0], vmax=S["t1lim"][1], interpolation="nearest")
    for k, nm in enumerate(FS5, 1):
        m = (fsc == k).any(0)
        if m.any():
            ax.contour(view(m).astype(float), [0.5], colors=[FSCOL[nm]], linewidths=outline_lw)
    row = fs / 72 * 25.4 / (ax.get_position(original=True).width * ax.figure.get_figwidth() * 25.4 / ny) + 0.4
    for i, yv in enumerate(S["world"](1, y) for y in S["ys"]):
        j = y1 - idx(1, yv)
        lo = -0.5 - 0.8 - (i % 2) * row
        ax.plot([j, j], [lo, nz - 0.5], color="white", lw=1.0, clip_on=False, zorder=5, solid_capstyle="butt")
        ax.plot([j, j], [lo, nz - 0.5], color=P.INK, lw=0.45, clip_on=False, zorder=6, solid_capstyle="butt")
        ax.text(j, lo - 0.2, f"{yv}", ha="center", va="top", fontsize=fs, color=P.INK, clip_on=False)
    ax.set_xlim(-0.5, ny - 0.5); ax.set_ylim(-0.5, nz - 0.5)
    ax.text(0.02, 0.02, "ant.", transform=ax.transAxes, fontsize=fs, color=P.INK)
    ax.text(0.98, 0.02, "post.", transform=ax.transAxes, fontsize=fs, color=P.INK, ha="right")
    ax.set_title(title, fontsize=5.5, color=P.INK2, pad=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def make(name, keep):
    Z, S, full = setup(name)
    # A: category whose group-mean winning share most exceeds chance (Figure 3's rule)
    D = np.stack([full(Z[f"share_{c}"] - Z[f"chance_{c}"])[S["crop"]] for c in C4])
    ok = S["inside"] & np.isfinite(D).all(0)
    best = np.where(ok, np.nan_to_num(D, nan=-9).max(0), -9)
    win = np.where(ok & (best > DIFF), np.nan_to_num(D, nan=-9).argmax(0).astype(float), np.nan)
    # B: preference = r / mean r of the 4 categories, for the same share of voxels as Figure 3 keeps in NSD
    Rb = np.stack([Z[f"r_{c}"] for c in C4])                           # brick
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(Rb, 0)
    valid = np.isfinite(Rb).all(0) & (Z["fs"] > 0)
    thr = float(np.percentile(mean[valid], 100 * (1 - keep)))
    reg = valid & (mean > thr)
    ratio = np.where(reg, Rb / np.where(reg, mean, 1), np.nan)
    xw = (np.arange(int(Z["shp"][0])) + int(Z["lo"][0])) * S["aff"][0, 0] + S["aff"][0, 3]
    side = np.broadcast_to(np.sign(xw)[:, None, None], ratio.shape[1:])
    HOT = [float(np.mean([np.sort(ratio[i][np.isfinite(ratio[i]) & (side == sg)])[::-1][19] for sg in (-1, 1)]))
           for i in range(len(C4))]

    P.style()
    nx, nz, ny = S["lab"].shape[0], S["lab"].shape[2], LOC_Y[1] - LOC_Y[0] + 1
    L0, LGAP, GAP, RM = 5.5, 3.0, 2.2, 2.5
    s = (W_MM - L0 - LGAP - 3 * GAP - RM) / (ny + 4 * nx)
    w, ih = nx * s, nz * s
    xs = lambda c: L0 + ny * s + LGAP + c * (w + GAP)
    Htot = 5.0 + ih + 11.5 + 7.0 + ih + 9.0
    fig = plt.figure(figsize=(P.W2, Htot * P.MM))
    fx, fy = (lambda mm: mm / W_MM), (lambda mm: mm / Htot)
    ax_mm = lambda x, y, ww, hh: fig.add_axes([fx(x), fy(y), fx(ww), fy(hh)])
    cm = ListedColormap([P.CAT[c] for c in C4])
    ya = Htot - 5.0 - ih
    for c in range(4):
        coronal(ax_mm(xs(c), ya, w, ih), win, S, c, cm, -0.5, len(C4) - 0.5, lr=(c == 0), outline_lw=0.7)
    locator(ax_mm(L0, ya, ny * s, ih), S, outline_lw=0.7)
    fig.text(0.005, fy(Htot - 3), "A", fontsize=8, fontweight="bold", va="center")
    yk = ya - 5.5
    fig.legend(handles=[Patch(color=P.CAT[c], label=c) for c in C4], loc="center left", ncol=4, fontsize=5.5,
               bbox_to_anchor=(fx(xs(0)) - 0.01, fy(yk)), handlelength=1, columnspacing=1.4, frameon=False)
    P.legend_lines(fig, fx(xs(2)) - 0.02, fy(yk), [(g, FSCOL[g]) for g in FS5], dx=0.068)
    # B (no Guest et al. seed crosses here: those are NSD participants' voxels)
    pref_cmap = ListedColormap(plt.get_cmap("hot")(np.linspace(0.30, 0.93, 256))); pref_cmap.set_bad((0, 0, 0, 0))
    yb_top = yk - 6.0
    fig.text(0.005, fy(yb_top), "B", fontsize=8, fontweight="bold", va="center")
    fig.text(0.03, fy(yb_top), f"y = {YB} mm", fontsize=5.5, color=P.INK2, va="center")
    yr = yb_top - 4.0 - ih
    S_b = dict(S, ys=np.array([S["idx"](1, YB) - S["lo"][1]]))
    for i, cat in enumerate(C4):
        v = full(ratio[i])[S["crop"]]
        v[~S["inside"]] = np.nan
        v[~(v > 1.0)] = np.nan                                         # only voxels that prefer this category
        ax = ax_mm(xs(i), yr, w, ih)
        coronal(ax, np.clip(v, 1.0, HOT[i]), S_b, 0, pref_cmap, 1.0, HOT[i], title=False, outline_lw=0.6,
                lr=(i == 0))
        ax.set_title(cat, fontsize=6.5, fontweight="bold", color=P.CAT[cat], pad=1.5)
    ybot = yr - 1.5
    cax = fig.add_axes([0.62, fy(ybot - 3.4), 0.26, fy(1.6)])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), pref_cmap), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["average", "hotspot"])
    cb.set_label("preference for the category (r / mean r of the 4 categories)", fontsize=5.5, labelpad=1.5)
    cb.ax.xaxis.set_label_position("top")
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_laion_fig3_{name}.{ext}", dpi=600)
    plt.close(fig)
    nwin = {c: int((win == i).sum()) for i, c in enumerate(C4)}
    print(f"{name}: {int(valid.sum())} voxels with data; preference threshold r > {thr:.4f} keeps {keep:.1%}; "
          f"hotspot levels {dict(zip(C4, np.round(HOT, 2)))}; coloured voxels in panel A's slices {nwin}")
    print("  ->", C.FIGURES_OUT / f"figS_laion_fig3_{name}.png")


def main():
    keep = nsd_keep()
    print(f"Figure 3's threshold (mean r > {NSD_THR}) keeps {keep:.1%} of NSD's pulvinar and LGN voxels")
    make("LAION", keep)


if __name__ == "__main__":
    main()
