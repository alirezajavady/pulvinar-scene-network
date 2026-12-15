"""Supplementary figure - Figure 2 for each scene-selective area separately (OPA, PPA, RSC) next to their mean.

    python figures/figS_fig2_per_area.py   -> {OUT}/figures/paper_code/figS_fig2_per_area.{png,pdf}

A  coupling of every thalamic voxel with the area (rows: mean of the OPA, PPA and RSC maps, OPA, PPA, RSC; bilateral area
   means as seeds), as r (left four slices) and as noise-corrected partial r with the 7 early visual areas removed (right
   four slices); per participant in native func1mm space, warped to MNI, mean of 8 on the participants' mean T1; one
   colour scale. Yellow outline = voxels significant across participants (one-sided t(7) > 0; p < .05, BH-FDR-corrected
   over the voxels shown)                      analysis/2_correlation/partial_early_maps.py -> partial_maps/
   Left: where the slices are, as in Figure 2 (paper_mni.locator), drawn two rows tall so its labels stay readable
B  the same per-voxel values over the NSD pulvinar voxels (vPul, dlPul, dmPul) in 2-mm bins of MNI z (bins with >= 5 of
   8 participants): mean and 95 % CI; filled = p < .05 (t(7) vs 0, BH-FDR-corrected over the bins, separately for each
   area and for r / partial r); bar = share of each subdivision's voxels per bin
                                               analysis/1_data/voxel_mni.py -> gradient/a52_voxels_*.npz
Same data, statistics and display rules as Figure 2 (figures/fig2.py): no anatomical-pulvinar outline, FDR-corrected
values labelled p.
"""
import os, sys
from pathlib import Path
os.environ["PULV_ANAT"] = "1"
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MultipleLocator
from scipy import stats
import config as C
import paper_style as P
import paper_mni as M
import fdr_maps as FM

OUT = C.F1MM_OUT
SUBJ = list(C.F1MM_SESSIONS)
AREAS = ["OPA", "PPA", "RSC"]
SETS = ["scene"] + AREAS
SNAME = {"scene": "OPA+PPA+RSC", "OPA": "OPA", "PPA": "PPA", "RSC": "RSC"}
KEEP, RAW = "#E69F00", "#9a9a9a"
SCOL = {"scene": KEEP, **{a: P.AREA[a] for a in AREAS}}
W_MM = 183.0
LOC_X, LOC_Y = -16, (-44, -12)                        # slice locator: background T1 plane and y window (MNI mm)


def ci(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)


def group_maps(S):
    """mean of 8 (MNI) per set, r and partial r, with the voxelwise FDR q."""
    G = {}
    for k in ("raw", "corr7"):
        per = {a: [M.load(OUT / "partial_maps" / s / "mni" / f"{k}_{a}_both_r.nii.gz", S) for s in SUBJ] for a in AREAS}
        per["scene"] = [np.mean([per[a][i] for a in AREAS], 0) for i in range(len(SUBJ))]
        for st, maps in per.items():
            G[(k, st)] = np.where(np.isfinite(np.asarray(maps)).sum(0) >= 5, np.nanmean(maps, 0), np.nan)
            G[(k, st, "q")] = FM.fdr_q(maps, domain=M.inside(S))
    return G


def voxels(subj):
    """native NSD thalamic voxels: MNI z, label, and the coupling per set (raw, corr7)."""
    with np.load(OUT / "gradient" / f"a52_voxels_{subj}.npz") as g:
        z_, lab = g["coords"][:, 2], g["label"]
    with np.load(OUT / "partial_maps" / f"{subj}_partial_box.npz", allow_pickle=True) as z:
        seeds = [str(s) for s in z["seeds"]]
        tc = z["thal_cols"]
        V = {k: {a: z[k][:, tc][seeds.index(f"{a}_both")] for a in AREAS} for k in ("raw", "corr7")}
    for k in V:
        V[k]["scene"] = np.mean([V[k][a] for a in AREAS], 0)
    return z_, lab, V


def z_profiles():
    prof, comp = {}, {}
    for s in SUBJ:
        z_, lab, V = voxels(s)
        m = np.isin(lab, [2, 3, 4])
        zb = np.floor(z_[m] / 2) * 2 + 1
        for zv in np.unique(zb):
            sel = zb == zv
            for k in ("raw", "corr7"):
                for st in SETS:
                    prof.setdefault((k, st, zv), []).append(V[k][st][m][sel].mean())
            for lb in (2, 3, 4):
                comp.setdefault((lb, zv), []).append((lab[m][sel] == lb).sum())
    return prof, comp


def main():
    P.style()
    S = M.setup(ns=4)
    G = group_maps(S)
    vals = np.concatenate([G[(k, st)][np.isfinite(G[(k, st)])] for k in ("raw", "corr7") for st in SETS])
    vmax = float(np.ceil(np.nanpercentile(np.abs(vals), 99) * 1000) / 1000)
    nz, nx = S["lab"].shape[2], len(S["xcols"])
    # slice locator left of rows 1-2, two rows tall (at the slices' own scale its labels would collide); then the row
    # labels and the 8 slice columns, filling the width up to 179 mm
    L0, RG, gapg, gap, rgap = 3.0, 5.0, 4.0, 0.7, 1.2
    w = (179.0 - L0 - rgap - RG - 6 * gap - gapg) / (8 + 2 * nz / nx)
    h = w * nz / nx
    HL = 2 * h + rgap                                     # locator height = width (its y window is as long as nz)
    x0 = L0 + HL + RG
    Hb = 34.0
    H = 13.0 + 4 * h + 3 * rgap + 24.0 + Hb + 12.0
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    axmm = lambda x, y, ww, hh: fig.add_axes([x / W_MM, y / H, ww / W_MM, hh / H])
    # a: 4 sets x (4 slices r | 4 slices partial r)
    top = H - 13.0
    for r, st in enumerate(SETS):
        yb = top - (r + 1) * h - r * rgap
        for g, k in enumerate(("raw", "corr7")):
            for c in range(4):
                ax = axmm(x0 + g * (4 * w + 3 * gap + gapg) + c * (w + gap), yb, w, h)
                M.coronal(ax, G[(k, st)], S, c, "RdBu_r", -vmax, vmax, title=(r == 0), lr=(r == 0 and c == 0 and g == 0),
                          pul_outline=False)
                M.sig_outline(ax, FM.sig(G[(k, st, "q")]) & M.inside(S), S, c)
                if g == 0 and c == 0:
                    ax.text(-0.06, 0.5, SNAME[st], transform=ax.transAxes, rotation=90, ha="right", va="center",
                            fontsize=6, color=SCOL[st], fontweight="bold")
    for g, ttl in enumerate(("r", "partial r (7 early visual areas removed)")):
        xm = x0 + g * (4 * w + 3 * gap + gapg) + 2 * w + 1.5 * gap
        fig.text(xm / W_MM, (top + 6.5) / H, ttl, ha="center", fontsize=6.2, fontweight="bold")
    fig.text(0.005, (H - 3.5) / H, "A", fontsize=8, fontweight="bold", va="center")
    M.locator(axmm(L0, top - HL, HL, HL), S, x_bg=LOC_X, y_range=LOC_Y)
    ylo = top - 4 * h - 3 * rgap
    cax = axmm(x0 + 4, ylo - 9.0, 50, 1.6)
    cb = fig.colorbar(ScalarMappable(Normalize(-vmax, vmax), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-vmax, 0, vmax])
    cb.set_label("r / partial r with the scene-selective area", fontsize=5.5, labelpad=1.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    xl = x0 + 66.0
    for i, nm in enumerate(("LGN", "vPul", "dlPul", "dmPul")):
        xx = (xl + i * 16) / W_MM
        fig.add_artist(plt.Line2D([xx, xx + 0.02], [(ylo - 4.5) / H] * 2, color=P.SUB[nm], lw=1.2,
                                  transform=fig.transFigure))
        fig.text(xx + 0.025, (ylo - 4.5) / H, nm, fontsize=5.5, va="center", color=P.SUB[nm], fontweight="bold")
    yl2 = (ylo - 9.0) / H
    fig.add_artist(M.sig_line([xl / W_MM, xl / W_MM + 0.016], [yl2, yl2], transform=fig.transFigure))
    fig.text(xl / W_MM + 0.02, yl2, "p < .05 (FDR-corrected)", fontsize=5.5, va="center", color=P.INK2)
    # b: dorsoventral profile per set
    prof, comp = z_profiles()
    BAR = [(2, "vPul"), (3, "dlPul"), (4, "dmPul")]
    zs = sorted({z for (k, st, z) in prof if k == "raw" and st == "scene" and len(prof[(k, st, z)]) >= 5})
    yb = 12.0
    fig.text(0.005, (yb + Hb + 4.0) / H, "B", fontsize=8, fontweight="bold", va="center")
    axc = axmm(14.0, yb, 5.0, Hb)
    left = np.zeros(len(zs))
    tot = np.array([sum(np.sum(comp[(l_, z)]) for l_, _ in BAR) for z in zs], float)
    for lb, nm in BAR:
        n = np.array([np.sum(comp[(lb, z)]) for z in zs], float)
        axc.barh(zs, n / tot, left=left, height=1.9, color=P.SUB[nm], lw=0)
        left += n / tot
    axc.set_ylim(min(zs) - 1, max(zs) + 1); axc.set_xlim(0, 1); axc.set_xticks([])
    axc.set_yticks(zs[::2]); axc.set_yticklabels([f"{int(z):+d}" for z in zs[::2]], fontsize=5)
    axc.set_ylabel("MNI z (mm)", fontsize=5.5, labelpad=1); axc.spines["bottom"].set_visible(False)
    lo_ = min(np.mean(prof[(k, st, z)]) - ci(prof[(k, st, z)]) for k in ("raw", "corr7") for st in SETS for z in zs)
    hi_ = max(np.mean(prof[(k, st, z)]) + ci(prof[(k, st, z)]) for k in ("raw", "corr7") for st in SETS for z in zs)
    for i, st in enumerate(SETS):
        ax = axmm(23.0 + i * 40.0, yb, 35.5, Hb)
        for k, col, nm in (("raw", RAW, "r"), ("corr7", SCOL[st], "partial r")):
            m = np.array([np.mean(prof[(k, st, z)]) for z in zs]); e = np.array([ci(prof[(k, st, z)]) for z in zs])
            ax.fill_betweenx(zs, m - e, m + e, color=col, alpha=0.2, lw=0)
            ax.plot(m, zs, color=col, lw=1.0, zorder=3)
            q_ = P.tq([prof[(k, st, z)] for z in zs])[2]
            for mu_, z_, qq in zip(m, zs, q_):
                ax.scatter([mu_], [z_], s=6, color=col if qq < 0.05 else "white", edgecolors=col,
                           lw=0 if qq < 0.05 else 0.5, zorder=4)
        ax.axvline(0, color=P.INK2, lw=0.4)
        ax.set_xlim(lo_ * 1.05, hi_ * 1.05); ax.set_ylim(min(zs) - 1, max(zs) + 1)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(0.02)); ax.tick_params(labelsize=5)
        ax.set_title(SNAME[st], fontsize=6.2, color=SCOL[st], fontweight="bold", pad=2)
        ax.set_xlabel("r / partial r", fontsize=5.5, labelpad=1)
        if i == 0:
            hd = [plt.Line2D([], [], color=RAW, lw=1.0, label="r"),
                  plt.Line2D([], [], color=SCOL[st], lw=1.0, label="partial r"),
                  plt.Line2D([], [], marker="o", ls="", ms=2.6, color=P.INK2, label="p < .05"),
                  plt.Line2D([], [], marker="o", ls="", ms=2.6, mfc="white", mec=P.INK2, mew=0.5, label="n.s.")]
            ax.legend(handles=hd, loc="lower right", fontsize=5, handlelength=1.0, frameon=False, borderaxespad=0.1)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_fig2_per_area.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / "figS_fig2_per_area.png")


if __name__ == "__main__":
    main()
