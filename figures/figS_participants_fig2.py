"""Supplementary Figure 4 - Figure 2 for each participant.

    python figures/figS_participants_fig2.py      -> {OUT}/figures/paper_code/figS_participants_fig2.{png,pdf}

A  each participant's coupling of every thalamic voxel with the scene-selective areas (mean of the OPA, PPA and RSC
   maps), as r and as noise-corrected partial r with the 7 early visual areas removed, computed in the participant's own
   space and moved to MNI (analysis/2_correlation/partial_early_maps.py); coronal slices y = -25 ... -34 mm on the
   participants' mean T1; one colour scale. No significance outline: Figure 2's voxel test is across participants.
B  each participant's dorsoventral profile: mean over the voxels of vPul, dlPul and dmPul in 2-mm bins of MNI z, r and
   partial r.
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
from matplotlib.lines import Line2D
import config as C
import paper_style as P
import paper_mni as M

OUT = C.F1MM_OUT
SUBJ = [f"subj0{i}" for i in range(1, 9)]
AREAS = ["OPA", "PPA", "RSC"]
KEEP, RAW = "#E69F00", "#9a9a9a"
W = 183.0


def maps(S, s):
    return {k: np.mean([M.load(OUT / "partial_maps" / s / "mni" / f"{k}_{a}_both_r.nii.gz", S) for a in AREAS], 0)
            for k in ("raw", "corr7")}


def profile(s):
    """{kind: (bin centres z, mean value per bin)} over the participant's NSD pulvinar voxels (as figures/fig2.py)."""
    with np.load(OUT / "gradient" / f"a52_voxels_{s}.npz") as g:
        z, lab = g["coords"][:, 2], g["label"]
    with np.load(OUT / "partial_maps" / f"{s}_partial_box.npz", allow_pickle=True) as d:
        seeds = [str(x) for x in d["seeds"]]
        tc = d["thal_cols"]
        V = {k: np.mean([d[k][:, tc][seeds.index(f"{a}_both")] for a in AREAS], 0) for k in ("raw", "corr7")}
    m = np.isin(lab, [2, 3, 4])
    zb = np.floor(z[m] / 2) * 2 + 1
    bins = np.unique(zb)
    return {k: (bins, np.array([V[k][m][zb == b].mean() for b in bins])) for k in V}


def main():
    P.style()
    S = M.setup(ns=4)
    inn = M.inside(S)
    G = {s: maps(S, s) for s in SUBJ}
    vmax = float(np.nanpercentile(np.abs(np.concatenate([G[s][k][inn] for s in SUBJ for k in ("raw", "corr7")])), 99))
    vmax = float(np.ceil(vmax * 200) / 200)
    nx, nz = len(S["xcols"]), S["lab"].shape[2]
    LEFT, GAP, BG, RM = 8.0, 0.8, 3.5, 1.0
    w = (W - LEFT - 6 * GAP - BG - RM) / 8
    h = w * nz / nx
    TOP, RG = 9.5, 0.8
    HB = 26.0
    H = TOP + len(SUBJ) * (h + RG) + 17.0 + HB + 12.0
    fx, fy = (lambda mm: mm / W), (lambda mm: mm / H)
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    xs = lambda b, c: LEFT + b * (4 * w + 3 * GAP + BG) + c * (w + GAP)
    for b, ttl in enumerate(("r", "partial r (early visual areas removed)")):
        fig.text(fx(xs(b, 0) + 2 * w + 1.5 * GAP), fy(H - 2.5), ttl, ha="center", va="center", fontsize=6.5,
                 color=P.INK, fontweight="bold")
    fig.text(0.005, fy(H - 2.5), "A", fontsize=8, fontweight="bold", va="center")
    for r, s in enumerate(SUBJ):
        yb = H - TOP - (r + 1) * (h + RG)
        fig.text(fx(LEFT - 1.0), fy(yb + h / 2), f"P{r + 1}", ha="right", va="center", fontsize=6.5, fontweight="bold")
        for b, k in enumerate(("raw", "corr7")):
            for c in range(4):
                ax = fig.add_axes([fx(xs(b, c)), fy(yb), fx(w), fy(h)])
                M.coronal(ax, G[s][k], S, c, "RdBu_r", -vmax, vmax, title=(r == 0), lr=(r == 0 and c == 0 and b == 0),
                          outline_lw=0.4, pul_outline=False)
    ytop_b = H - TOP - len(SUBJ) * (h + RG)
    cax = fig.add_axes([fx(LEFT + 8.0), fy(ytop_b - 6.0), fx(50.0), fy(1.4)])
    cb = fig.colorbar(ScalarMappable(Normalize(-vmax, vmax), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-vmax, 0, vmax])
    cb.set_label("r / partial r with OPA, PPA, RSC (one participant)", fontsize=5.5, labelpad=1.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    kx = LEFT + 70.0
    for i, nm in enumerate(("LGN", "vPul", "dlPul", "dmPul")):
        xx = fx(kx + i * 13.0)
        fig.add_artist(Line2D([xx, xx + fx(3.0)], [fy(ytop_b - 4.5)] * 2, color=P.SUB[nm], lw=1.2,
                              transform=fig.transFigure))
        fig.text(xx + fx(3.6), fy(ytop_b - 4.5), nm, fontsize=5.5, va="center", color=P.SUB[nm], fontweight="bold")
    # B: profiles
    yB = ytop_b - 17.0
    fig.text(0.005, fy(yB), "B", fontsize=8, fontweight="bold", va="center")
    PR = {s: profile(s) for s in SUBJ}
    lo = min(min(PR[s][k][1].min() for k in PR[s]) for s in SUBJ)
    hi = max(max(PR[s][k][1].max() for k in PR[s]) for s in SUBJ)
    pw, pg = (W - LEFT - 7 * 3.0 - RM) / 8, 3.0
    for i, s in enumerate(SUBJ):
        ax = fig.add_axes([fx(LEFT + i * (pw + pg)), fy(yB - 3.0 - HB), fx(pw), fy(HB)])
        for k, col in (("raw", RAW), ("corr7", KEEP)):
            zz, vv = PR[s][k]
            ax.plot(vv, zz, color=col, lw=0.9, marker="o", ms=1.8)
        ax.axvline(0, color=P.INK2, lw=0.4)
        ax.set_xlim(lo - 0.003, hi + 0.003)
        ax.set_ylim(-7, 17)
        ax.set_title(f"P{i + 1}", fontsize=6, pad=1.5)
        ax.tick_params(labelsize=4.6)
        ax.locator_params(axis="x", nbins=3)
        if i == 0:
            ax.set_ylabel("MNI z (mm)", fontsize=5.5, labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("r / partial r", fontsize=5, labelpad=1)
    fig.legend(handles=[Line2D([], [], color=RAW, lw=1.0, label="r"),
                        Line2D([], [], color=KEEP, lw=1.0, label="partial r (early visual areas removed)")],
               loc="center right", bbox_to_anchor=(0.995, fy(yB)), ncol=2, fontsize=5.3, frameon=False)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_participants_fig2.{ext}", dpi=600)
    print("colour scale +-", vmax)
    print("->", C.FIGURES_OUT / "figS_participants_fig2.png")


if __name__ == "__main__":
    main()
