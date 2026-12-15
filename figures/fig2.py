"""Figure 2 - dlPul's scene coupling survives removing early visual cortex; the ventral pulvinar's does not.

    python figures/fig2.py                 -> {OUT}/figures/paper_code/fig2.{png,pdf}

A  coupling of every thalamic voxel with the scene-selective areas (mean of the OPA, PPA and RSC maps; bilateral area
   means as seeds), as r (top) and as noise-corrected partial r with the 7 early visual areas removed (bottom); computed
   per participant in native func1mm space, maps warped to MNI, mean of 8 on the participants' mean T1, coronal slices.
   Yellow outline = voxels significant across participants (one-sided t(7) > 0; p < .05, BH-FDR-corrected over the
   voxels shown)                                       analysis/2_correlation/partial_early_maps.py -> partial_maps/
   Left: where the slices are (paper_mni.locator) - side view of the left thalamus at the slices' scale and
   dorsoventral window, anterior on the left: mean T1 at x = -16 mm, the LGN, vPul, dlPul and dmPul (solid) and the
   anatomical pulvinar (dashed) projected onto the sagittal plane, one line per coronal slice
B  the same per-voxel values over the NSD pulvinar voxels (vPul, dlPul, dmPul) in 2-mm bins of MNI z (bins with >= 5 of
   8 participants): mean of participants and 95 % CI; filled = p < .05 (t(7) vs 0, BH-FDR-corrected over the bins,
   separately for r and partial r); bar = share of each subdivision's voxels per bin
                                                       voxel_mni.py (voxel MNI positions) -> gradient/a52_voxels_*.npz
Display: thalamic subdivisions = majority of the 8 participants' warped NSD labels. The maps cover the anatomical
pulvinar (FreeSurfer, >= 3 of 8 participants; analysis/1_data/pulvinar_anat_mni.py), outlined only in the side view.
FDR-corrected values are labelled p, as in the text.
"""
import os, sys
from pathlib import Path
os.environ["PULV_ANAT"] = "1"                         # MNI panels on the mean T1 (fixed window, anatomical pulvinar)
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
KEEP, RAW = "#E69F00", "#9a9a9a"                      # partial r / r
LOC_X, LOC_Y = -16, (-44, -12)                        # slice locator: background T1 plane and y window (MNI mm)
W_MM = 183.0
VMAX = 0.014                                          # colour scale of panel A, +-0.014 (as in the legend)


def ci(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)


def group_maps(S):
    """mean of 8 (MNI) of the scene-area coupling, r and partial r, with the voxelwise FDR q."""
    G = {}
    for k in ("raw", "corr7"):
        maps = [np.mean([M.load(OUT / "partial_maps" / s / "mni" / f"{k}_{a}_both_r.nii.gz", S) for a in AREAS], 0)
                for s in SUBJ]
        G[k] = np.where(np.isfinite(np.asarray(maps)).sum(0) >= 5, np.nanmean(maps, 0), np.nan)   # >= 5 participants
        G[k + "_q"] = FM.fdr_q(maps, domain=M.inside(S))
    return G


def voxels(subj):
    """native NSD thalamic voxels: MNI position (|x|, y, z), label, and the scene coupling (raw, corr7) per voxel."""
    with np.load(OUT / "gradient" / f"a52_voxels_{subj}.npz") as g:
        xyz, lab = g["coords"], g["label"]
    with np.load(OUT / "partial_maps" / f"{subj}_partial_box.npz", allow_pickle=True) as z:
        seeds = [str(s) for s in z["seeds"]]
        tc = z["thal_cols"]
        V = {k: np.mean([z[k][:, tc][seeds.index(f"{a}_both")] for a in AREAS], 0) for k in ("raw", "corr7")}
    return np.column_stack([np.abs(xyz[:, 0]), xyz[:, 1], xyz[:, 2]]), lab, V


def z_profile():
    """per participant, 2-mm bins along MNI z inside the NSD pulvinar labels: mean coupling and voxel counts."""
    prof, comp = {}, {}
    for s in SUBJ:
        X, lab, V = voxels(s)
        m = np.isin(lab, [2, 3, 4])
        zb = np.floor(X[m, 2] / 2) * 2 + 1
        for zv in np.unique(zb):
            sel = zb == zv
            for k in ("raw", "corr7"):
                prof.setdefault((k, zv), []).append(V[k][m][sel].mean())
            for lb in (2, 3, 4):
                comp.setdefault((lb, zv), []).append((lab[m][sel] == lb).sum())
    return prof, comp


def region_numbers(S, G):
    """Numbers of the Results text for each thalamic region (LGN, vPul, dlPul, dmPul), r and partial r:
    - share of the region's MNI voxels (majority of the 8 warped NSD labels) that are significant in panel A;
    - mean voxel value: each participant's mean over the region's voxels in the 1.0-mm functional grid
      (analysis/5_participant_significance/sigsubj_counts.py fig2 -> sigsubj/fig2_subject.csv), tested against 0,
      two-sided t(7), BH-FDR over the four regions, separately for r and partial r;
    - share kept = group mean of the partial r / group mean of the r.
    Written to {FIGURES_OUT}/fig2_numbers.csv."""
    import csv
    sub = list(csv.DictReader(open(OUT / "sigsubj" / "fig2_subject.csv")))
    cnt = {(r["set"], r["kind"]): r["n_sig"] for r in csv.DictReader(open(OUT / "sigsubj" / "fig2.csv"))}
    maps = {k: np.array([np.mean([M.load(OUT / "partial_maps" / s / "mni" / f"{k}_{a}_both_r.nii.gz", S)
                                  for a in AREAS], 0) for s in SUBJ]) for k in ("raw", "corr7")}
    rows = []
    for k, kind in (("raw", "r"), ("corr7", "partial r")):
        shown = np.isfinite(maps[k]).sum(0) >= 5
        sig = FM.sig(G[k + "_q"]) & M.inside(S)
        res = []
        for lb, nm in ((1, "LGN"), (2, "vPul"), (3, "dlPul"), (4, "dmPul")):
            reg = (S["lab"] == lb) & shown
            v = np.array([float(r["obs"]) for r in sub if r["set"] == f"region:{nm}" and r["kind"] == kind])
            t_, p_ = stats.ttest_1samp(v, 0)
            res.append(dict(region=nm, measure=kind, pct_sig_voxels=float(sig[reg].mean()), mean_voxel=v.mean(), t=t_,
                            p=p_, n_sig=cnt.get((f"region:{nm}", kind), "")))
        q = P.bh(np.array([r["p"] for r in res]))
        for r, qq in zip(res, q):
            r["p_fdr"] = qq
        rows += res
    for r in rows:
        if r["measure"] == "partial r":
            raw = next(x for x in rows if x["region"] == r["region"] and x["measure"] == "r")
            r["share_kept"] = r["mean_voxel"] / raw["mean_voxel"]
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    with open(C.FIGURES_OUT / "fig2_numbers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["region", "measure", "pct_sig_voxels", "mean_voxel", "t", "p", "p_fdr",
                                          "n_sig", "share_kept"])
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['region']:5s} {r['measure']:9s} significant voxels {r['pct_sig_voxels']:.0%}, mean voxel value "
              f"{r['mean_voxel']:+.4f}, p {r['p_fdr']:.2g}, {r['n_sig']}/8" +
              (f", {r['share_kept']:.0%} kept" if "share_kept" in r else ""))


def main():
    P.style()
    S = M.setup(ns=4)
    G = group_maps(S)
    region_numbers(S, G)
    vmax = VMAX
    # one scale (mm per voxel) for the locator and the slices; widths in mm: locator, row labels, 4 slices, B
    nx, nz, ny = len(S["xcols"]), S["lab"].shape[2], LOC_Y[1] - LOC_Y[0] + 1
    L0, RL, GAP, BGAP, BARW, PGAP, PW = 5.0, 4.5, 2.2, 8.5, 3.3, 1.1, 35.0
    s = (0.98 * W_MM - L0 - RL - 3 * GAP - BGAP - BARW - PGAP - PW) / (ny + 4 * nx)
    w, hmm, y_top = nx * s, nz * s, 34.0                  # slice width, height; bottom of the top row (mm)
    xs = lambda c: L0 + ny * s + RL + c * (w + GAP)      # left edge of slice column c (mm)
    Hmm = y_top + hmm + 4.4
    fig = plt.figure(figsize=(P.W2, Hmm * P.MM))
    fx, fy = (lambda mm: mm / W_MM), (lambda mm: mm / Hmm)
    # A: maps, and where the slices are
    for r, (k, ttl) in enumerate((("raw", "r"), ("corr7", "partial r"))):
        for c in range(4):
            ax = fig.add_axes([fx(xs(c)), fy(y_top - r * (hmm + 1.6)), fx(w), fy(hmm)])
            M.coronal(ax, G[k], S, c, "RdBu_r", -vmax, vmax, title=(r == 0), lr=(r == 0 and c == 0), pul_outline=False)
            M.sig_outline(ax, FM.sig(G[k + "_q"]) & M.inside(S), S, c)
            if c == 0:
                ax.text(-0.04, 0.5, ttl, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=6)
    M.locator(fig.add_axes([fx(L0), fy(y_top), fx(ny * s), fy(hmm)]), S, x_bg=LOC_X, y_range=LOC_Y, fs=4.3)
    yk = fy(y_top - hmm - 1.6 - 8.5)
    cax = fig.add_axes([fx(xs(0) + 1.0), yk, fx(40.3), 0.012])
    cb = fig.colorbar(ScalarMappable(Normalize(-vmax, vmax), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-vmax, 0, vmax])
    cb.set_label("r / partial r with OPA, PPA, RSC", fontsize=5.5, labelpad=1.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    kx = fx(xs(0) + 52.0)
    for i, nm in enumerate(("LGN", "vPul", "dlPul", "dmPul")):
        xx = kx + i * 0.075
        fig.add_artist(plt.Line2D([xx, xx + 0.016], [yk + 0.045, yk + 0.045], color=P.SUB[nm], lw=1.2,
                                  transform=fig.transFigure))
        fig.text(xx + 0.02, yk + 0.045, nm, fontsize=5.5, va="center", color=P.SUB[nm], fontweight="bold")
    fig.add_artist(M.sig_line([kx, kx + 0.016], [yk - 0.005, yk - 0.005], transform=fig.transFigure))
    fig.text(kx + 0.02, yk - 0.005, "p < .05 (FDR-corrected)", fontsize=5.5, va="center", color=P.INK2)
    # b: dorsoventral profile, spanning both map rows
    prof, comp = z_profile()
    BAR = [(2, "vPul"), (3, "dlPul"), (4, "dmPul")]
    zs = sorted({z for (_, z) in prof if len(prof[("raw", z)]) >= 5})
    yb, hb = fy(y_top - hmm - 1.6), fy(2 * hmm + 1.6)
    xb = fx(xs(3) + w + BGAP)
    axc = fig.add_axes([xb, yb, fx(BARW), hb])
    ax = fig.add_axes([xb + fx(BARW + PGAP), yb, 0.98 - xb - fx(BARW + PGAP), hb])
    fig.text(0.005, fy(Hmm - 3.2), "A", fontsize=8, fontweight="bold", va="center")
    fig.text(xb - 0.04, fy(Hmm - 3.2), "B", fontsize=8, fontweight="bold", va="center")
    for k, col, nm in (("raw", RAW, "r"), ("corr7", KEEP, "partial r")):
        m = np.array([np.mean(prof[(k, z)]) for z in zs]); e = np.array([ci(prof[(k, z)]) for z in zs])
        ax.fill_betweenx(zs, m - e, m + e, color=col, alpha=0.2, lw=0)
        ax.plot(m, zs, color=col, lw=1.0, label=nm, zorder=3)
        t_, p_, q_ = P.tq([prof[(k, z)] for z in zs])
        for mu_, z_, qq in zip(m, zs, q_):
            ax.scatter([mu_], [z_], s=6, color=col if qq < 0.05 else "white", edgecolors=col,
                       lw=0 if qq < 0.05 else 0.5, zorder=4)
        print(nm, "bins:", {int(z): (round(float(mm), 4), round(float(tt), 2), round(float(qq), 4))
                            for z, mm, tt, qq in zip(zs, m, t_, q_)})
    ax.axvline(0, color=P.INK2, lw=0.4)
    ax.set_ylim(min(zs) - 1, max(zs) + 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.01)); ax.tick_params(labelsize=5)
    ax.set_xlabel("r / partial r", fontsize=5.5, labelpad=1)
    # legend: the two lines, and what filled / open markers mean (co-author request)
    hd = [plt.Line2D([], [], color=RAW, lw=1.0, label="r"), plt.Line2D([], [], color=KEEP, lw=1.0, label="partial r"),
          plt.Line2D([], [], marker="o", ls="", ms=2.6, color=P.INK2, label="p < .05"),
          plt.Line2D([], [], marker="o", ls="", ms=2.6, mfc="white", mec=P.INK2, mew=0.5, label="n.s.")]
    ax.legend(handles=hd, loc="lower right", fontsize=5, handlelength=1.0, frameon=False, borderaxespad=0.1)
    left = np.zeros(len(zs))
    tot = np.array([sum(np.sum(comp[(l_, z)]) for l_, _ in BAR) for z in zs], float)
    for lb, nm in BAR:
        n = np.array([np.sum(comp[(lb, z)]) for z in zs], float)
        axc.barh(zs, n / tot, left=left, height=1.9, color=P.SUB[nm], lw=0)
        left += n / tot
    axc.set_ylim(min(zs) - 1, max(zs) + 1); axc.set_xlim(0, 1); axc.set_xticks([])
    axc.set_yticks(zs[::2]); axc.set_yticklabels([f"{int(z):+d}" for z in zs[::2]], fontsize=5)
    axc.set_ylabel("MNI z (mm)", fontsize=5.5, labelpad=1); axc.spines["bottom"].set_visible(False)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"fig2.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / "fig2.png")


if __name__ == "__main__":
    main()
