"""LAION-fMRI: drawing helpers for the connective-field maps (imported by laion_cf.py and cf_group.py).

    python analysis/6_laion/laion_cf.py fig sub-XX      one participant's Figure 3 (not in the paper)
"""
import csv, sys, warnings
from pathlib import Path
import numpy as np, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import paper_style as P
import laion_cf as LC
import laion_prep as LF
import thal_mni_maps as TM

YS = [-25, -28, -31, -34]
YB = -31
XR, ZR = (-27, 27), (-11, 21)
KEEP = 0.35                                            # share of voxels with a preference value (Figure 3: ~35 %)
OUTL = {"LGN": "#1a1a1a", "PuA": "#A6761D", "PuI": "#56B4E9", "PuL": "#F0E442", "PuM": "#7E57C2"}
C4 = LC.C4


def main(s, cfd=None, figd=None, t1_path=None, label="LAION-fMRI", nshift=100, tag="", title=None, dots=None, nsig=None,
         legend_note=None, regions_csv=None, mni_npz=None):
    """defaults = one LAION-fMRI participant (laion_cf.py fig). The group figure
    (cf_group.py) passes s='group', its own title, the per-participant shares (dots) and n/N significant (nsig)."""
    P.style()
    cfd = Path(cfd) if cfd else LC.CFD
    figd = Path(figd) if figd else LC.FIGD
    t1_path = t1_path or LF.OUT / f"{s}_moved_nat2mni.nii.gz"
    Z = np.load(mni_npz or cfd / f"{s}_mni.npz")
    lo, shp = Z["lo"], tuple(Z["shp"])
    aff = LF.CF.MNI_AFF
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    t1 = np.asarray(nib.load(str(t1_path)).dataobj, np.float32)[crop]
    w2i = lambda a_, v: int(round((v - aff[a_, 3]) / aff[a_, a_])) - int(lo[a_])
    xs, zs = slice(w2i(0, XR[0]), w2i(0, XR[1]) + 1), slice(w2i(2, ZR[0]), w2i(2, ZR[1]) + 1)
    fs = Z["fs"]
    nsd = TM.atlas_majority(lo, shp)
    share = np.stack([Z[f"share_{c}"] for c in C4]); chance = np.stack([Z[f"chance_{c}"] for c in C4])
    D = share - chance
    inside = np.isfinite(D).all(0)
    best = np.where(inside, np.nan_to_num(D, nan=-9).max(0), -9)
    win = np.where(inside & (best > 0.02), np.nan_to_num(D, nan=-9).argmax(0).astype(float), np.nan)
    Rm = np.stack([Z[f"r_{c}"] for c in C4])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = Rm.mean(0)
    THR = float(np.nanpercentile(mean[np.isfinite(mean)], 100 * (1 - KEEP)))
    ratio = np.where(np.isfinite(mean) & (mean > THR), Rm / np.where(mean > THR, mean, 1), np.nan)
    xw = (np.arange(shp[0]) + lo[0]) * aff[0, 0] + aff[0, 3]
    HOT = []
    sidev = np.broadcast_to(np.sign(xw)[:, None, None], shp)
    for i in range(4):
        lv = []
        for sg in (-1, 1):
            v = ratio[i][sidev == sg]
            v = np.sort(v[np.isfinite(v)])[::-1]
            lv.append(v[min(19, v.size - 1)])
        HOT.append(float(np.mean(lv)))
    t1lim = np.percentile(t1[xs, :, zs], [2, 99.5])
    GV = list(csv.DictReader(open(P.C.F1MM_OUT / "guest_peaks" / "guest_peak_voxels.csv")))
    gmean = {(m, h): np.array([[float(r[k]) for k in ("mni_x", "mni_y", "mni_z")] for r in GV
                               if r["model"] == m and r["hemi"] == h]).mean(0) for m in ("contrast", "body") for h in ("lh", "rh")}
    rows = list(csv.DictReader(open(regions_csv or figd / f"{s}_cf_regions{tag}.csv")))

    nx, nz = xs.stop - xs.start, zs.stop - zs.start
    W_MM, L0, GAP, RM = 183.0, 4.0, 2.2, 2.0
    w = (W_MM - L0 - 3 * GAP - RM) / 4
    ih = w * nz / nx
    Htot = 8.0 + ih + 10.0 + 6.0 + ih + 12.0 + 6.0 + 34.0 + 9.0
    fig = plt.figure(figsize=(W_MM * P.MM, Htot * P.MM))
    fx, fy = (lambda mm: mm / W_MM), (lambda mm: mm / Htot)
    ax_mm = lambda x, y, ww, hh: fig.add_axes([fx(x), fy(y), fx(ww), fy(hh)])
    xcol = lambda c: L0 + c * (w + GAP)

    def slice_ax(ax, vol, y_mm, cmap, vmin, vmax, lr=False):
        iy = w2i(1, y_mm)
        ax.imshow(t1[xs, iy, zs].T, origin="lower", cmap="gray", vmin=t1lim[0], vmax=t1lim[1], interpolation="nearest")
        ax.imshow(vol[xs, iy, zs].T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        for k, nm in enumerate(LC.TCLS, 1):
            m = (fs[xs, iy, zs] == k).T.astype(float)
            if m.any():
                ax.contour(m, [0.5], colors=["white"], linewidths=1.3)
                ax.contour(m, [0.5], colors=[OUTL[nm]], linewidths=0.6)
        m = (nsd[xs, iy, zs] == 3).T.astype(float)
        if m.any():
            ax.contour(m, [0.5], colors=[P.SUB["dlPul"]], linewidths=0.8, linestyles=[(0, (2.2, 1.2))])
        if lr:
            ax.text(0.02, 0.03, "L", transform=ax.transAxes, fontsize=5, color="white")
            ax.text(0.98, 0.03, "R", transform=ax.transAxes, fontsize=5, color="white", ha="right")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return iy

    # A
    ya = Htot - 8.0 - ih
    cm = ListedColormap([P.CAT[c] for c in C4]); cm.set_bad((0, 0, 0, 0))
    for c, y in enumerate(YS):
        ax = ax_mm(xcol(c), ya, w, ih)
        slice_ax(ax, win, y, cm, -0.5, 3.5, lr=(c == 0))
        ax.set_title(f"y = {y} mm", fontsize=5.5, color=P.INK2, pad=1.5)
    fig.text(fx(0.8), fy(Htot - 3.0), "A", fontsize=8, fontweight="bold", va="center")
    fig.text(fx(L0 + 3), fy(Htot - 3.0), title or f"{s} ({label}): which cortical category wins each voxel of the "
             "participant's own pulvinar and LGN", fontsize=6, va="center", color=P.INK)
    yk = ya - 4.5
    fig.legend(handles=[Patch(color=P.CAT[c], label=c) for c in C4], loc="center left", ncol=4, fontsize=5.5,
               bbox_to_anchor=(fx(L0), fy(yk)), handlelength=1, columnspacing=1.2, frameon=False)
    hx = L0 + 62
    for i, (nm, col) in enumerate(OUTL.items()):
        x0 = hx + i * 14
        fig.add_artist(Line2D([fx(x0), fx(x0 + 3.5)], [fy(yk)] * 2, color=col, lw=1.2,
                              path_effects=[pe.Stroke(linewidth=2.2, foreground="#bbbbbb"), pe.Normal()]))
        fig.text(fx(x0 + 4.3), fy(yk), nm, fontsize=5.5, va="center", color=P.INK)
    x0 = hx + 5 * 14
    fig.add_artist(Line2D([fx(x0), fx(x0 + 4)], [fy(yk)] * 2, color=P.SUB["dlPul"], lw=0.9, ls=(0, (2.2, 1.2))))
    fig.text(fx(x0 + 4.8), fy(yk), "dlPul (NSD atlas)", fontsize=5.5, va="center", color=P.INK)
    # B
    yb_top = yk - 6.0
    fig.text(fx(0.8), fy(yb_top), "B", fontsize=8, fontweight="bold", va="center")
    fig.text(fx(L0 + 3), fy(yb_top), f"preference at y = {YB} mm (voxels whose mean r over the 4 categories > {THR:.4f}, "
             f"the top {KEEP:.0%})", fontsize=6, va="center", color=P.INK)
    yr = yb_top - 4.0 - ih
    pref = ListedColormap(plt.get_cmap("hot")(np.linspace(0.30, 0.93, 256))); pref.set_bad((0, 0, 0, 0))
    for i, cat in enumerate(C4):
        ax = ax_mm(xcol(i), yr, w, ih)
        v = np.where(ratio[i] > 1.0, np.clip(ratio[i], 1.0, HOT[i]), np.nan)
        iy = slice_ax(ax, v, YB, pref, 1.0, HOT[i], lr=(i == 0))
        ax.set_title(cat, fontsize=6.5, fontweight="bold", color=P.CAT[cat], pad=1.5)
        mdl = "contrast" if cat == "early" else ("body" if cat == "body" else None)
        for h in (("lh", "rh") if mdl else ()):
            g = gmean[(mdl, h)]
            px, pz = w2i(0, g[0]) - xs.start, w2i(2, g[2]) - zs.start
            ax.plot(px, pz, "x", ms=4.0, color="white", mew=1.8, zorder=12)
            ax.plot(px, pz, "x", ms=4.0, color=P.INK, mew=0.8, zorder=13)
    ybot = yr - 2.0
    cax = fig.add_axes([0.62, fy(ybot - 3.4), 0.26, fy(1.6)])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), pref), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["average", "hotspot"])
    cb.set_label("preference for the category (r / mean r of the 4 categories)", fontsize=5.5, labelpad=1.5)
    cb.ax.xaxis.set_label_position("top"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    fig.legend(handles=[Line2D([], [], marker="x", ls="", color=P.INK, mew=0.8, ms=3.5,
                               label="Guest et al. seed voxel (NSD, mean of 8)")],
               loc="center left", bbox_to_anchor=(fx(L0), fy(ybot - 3.0)), fontsize=5.5, handlelength=1.0, frameon=False,
               borderaxespad=0)
    # C
    yc_top = ybot - 9.0
    fig.text(fx(0.8), fy(yc_top), "C", fontsize=8, fontweight="bold", va="center")
    fig.text(fx(L0 + 3), fy(yc_top), "share of each FreeSurfer region's voxels won by each category", fontsize=6,
             va="center", color=P.INK)
    ax = ax_mm(L0 + 8, yc_top - 4.0 - 30.0, 120, 30.0)
    regs = ["LGN", "PuI", "PuA", "PuL", "PuM"]
    bw = 0.19
    for gi, reg in enumerate(regs):
        for ci, cat in enumerate(C4):
            r = next(r for r in rows if r["kind"] == "FreeSurfer" and r["region"] == reg and r["category"] == cat)
            sh, ch, q = float(r["share"]), float(r["chance"]), float(r["pfdr_share"])
            x = gi + (ci - 1.5) * (bw + 0.02)
            sig = q < 0.05
            ax.bar(x, sh, bw, color=P.CAT[cat] if sig else "white", edgecolor=P.CAT[cat], lw=0.7)
            ax.plot([x - bw / 2, x + bw / 2], [ch, ch], color=P.INK, lw=0.9)
            if dots is not None:                                  # group figure: one dot per participant
                d = np.asarray(dots[(reg, cat)], float)
                ax.scatter(x + np.linspace(-bw * 0.28, bw * 0.28, d.size), d, s=3.5, color=P.INK, lw=0, zorder=5)
            if nsig is not None:
                ax.text(x, 1.0, nsig[(reg, cat)], ha="center", va="bottom", fontsize=4.3, color=P.INK2,
                        transform=ax.get_xaxis_transform(), clip_on=False)
        n = next(r for r in rows if r["kind"] == "FreeSurfer" and r["region"] == reg)["n_vox"]
        ax.text(gi, -0.12, f"{reg}\n{n} voxels" + (" (mean)" if dots is not None else ""), ha="center", va="top",
                fontsize=5.5, color=P.INK, transform=ax.get_xaxis_transform())
    ax.set_xticks([]); ax.set_xlim(-0.55, len(regs) - 0.45); ax.set_ylim(0, 1)
    ax.set_ylabel("share of voxels won", fontsize=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=5.5)
    lx = L0 + 8 + 120 + 6
    hd = [Patch(facecolor=P.CAT["scene"], edgecolor=P.CAT["scene"], label="above chance (p < .05, FDR)"),
          Patch(facecolor="white", edgecolor=P.CAT["scene"], label="not significant"),
          Line2D([], [], color=P.INK, lw=0.9, label=f"chance ({nshift} shifts)")]
    if dots is not None:
        hd.append(Line2D([], [], marker="o", ls="", ms=2, color=P.INK, label="participants"))
    if legend_note:
        hd.append(Patch(facecolor="none", edgecolor="none", label=legend_note))
    fig.legend(handles=hd,
               loc="upper left", bbox_to_anchor=(fx(lx), fy(yc_top - 6.0)), fontsize=5.5, frameon=False, handlelength=1.4)
    figd.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figd / f"{s}_fig3_cf{tag}.{ext}", dpi=600)
    print(f"preference threshold {THR:.4f};", "hotspot levels:", dict(zip(C4, np.round(HOT, 2))), "->", figd / f"{s}_fig3_cf{tag}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sub-07")
