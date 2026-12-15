"""Supplementary Figure 5 - Figure 3 for each participant.

    python figures/figS_participants_fig3.py prep   # per-participant MNI maps -> connective_field/c2t_group/per_subject/
    python figures/figS_participants_fig3.py        # -> {OUT}/figures/paper_code/figS_participants_fig3.{png,pdf}

Same quantities as Figure 3, per participant, from the same connective fields (nothing refitted):
A  winner-take-all among the early visual, scene-, body- and face-selective areas; per category the one-hot winner
   minus its chance (100 shifts), moved to MNI; colour = the category with the largest excess over chance, shown where
   that excess > 0.02.
B  preference at y = -31 mm: each category's best-spot correlation divided by the mean over the four categories (where
   that mean > 0.01), from 1 (average) to the participant's own hotspot level (20th-highest value per hemisphere, mean
   of the two); crosses = the participant's own seed voxels of Guest et al.
"""
import csv, os, sys, warnings
from pathlib import Path
os.environ["PULV_ANAT"] = "1"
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
PS = OUT / "connective_field" / "c2t_group" / "per_subject"
SUBJ = [f"subj0{i}" for i in range(1, 9)]
C4 = ["early", "scene", "body", "face"]
THR, YB, W = 0.01, -31, 183.0


def prep():
    import anat_results as AR, cf_targets as BP
    import thal_mni_maps as TM
    PS.mkdir(parents=True, exist_ok=True)
    cats = {c: AR.CATS[c] for c in C4}
    rois = [r for c in C4 for r in cats[c]]
    cat_of = {r: c for c, v in cats.items() for r in v}
    for s in SUBJ:
        Wt, wsum, lo, shp, aff, mshape = AR.warp_whole(s)
        # A: winner-take-all (as anat_results.cat): one-hot winner minus chance, per category, warped
        wins = []
        for d in ("c2t", "c2t_anat"):
            A, have = [], []
            for r in rois:
                z = np.load(OUT / "connective_field" / d / s / f"{r}.npz")
                if "absent" in z.files:
                    continue
                A.append(z["cv_r"]); have.append(r)
            wins.append(np.array([cat_of[r] for r in have])[np.stack(A).argmax(0)])
        win = np.concatenate(wins, 1)
        corr = np.stack([TM.to_brick(Wt, wsum, (win == c)[0] - (win == c)[1:].mean(0), shp) for c in C4])
        # B: category value = mean best-patch r of its areas, SC columns left out (as cf_category_hotspots.compute)
        T = BP.targets(s)
        keep = T["lab"] != 5
        Wk = Wt[:, np.flatnonzero(keep)]
        wk = np.asarray(Wk.sum(1)).ravel()
        val = np.stack([TM.to_brick(Wk, wk, np.mean([BP.cvr(s, r)[0] for r in cats[c]], 0)[keep], shp) for c in C4])
        np.savez_compressed(PS / f"{s}.npz", corr=corr.astype(np.float32), val=val.astype(np.float32), lo=lo,
                            shp=np.array(shp), aff=aff, mshape=np.array(mshape), cats=np.array(C4))
        print(s, "done", flush=True)


def to_S(brick, z, S):
    lo, shp, mshape = z["lo"], tuple(z["shp"]), tuple(z["mshape"])
    vol = np.full(mshape, np.nan, np.float32)
    vol[lo[0]:lo[0] + shp[0], lo[1]:lo[1] + shp[1], lo[2]:lo[2] + shp[2]] = brick
    v = vol[S["crop"]]
    v[~M.inside(S)] = np.nan
    return v


def main():
    P.style()
    S = M.setup(ns=4)
    t1 = nib.load(str(M.ANAT_DIR / "mean_T1_mni.nii.gz"))
    inv = np.linalg.inv(t1.affine)
    c0 = np.array([S["crop"][i].start for i in range(3)])
    to_idx = lambda xyz: (inv @ np.r_[xyz, 1.0])[:3] - c0
    iy = [i for i in range(S["t1"].shape[1]) if S["world"](1, i) == YB][0]
    S_b = dict(S, ys=np.array([iy]))
    xw = np.array([S["world"](0, i) for i in range(S["t1"].shape[0])])
    GV = list(csv.DictReader(open(OUT / "guest_peaks" / "guest_peak_voxels.csv")))
    nx, nz = len(S["xcols"]), S["lab"].shape[2]
    LEFT, GAP, BG, RM = 8.0, 0.8, 3.5, 1.0
    w = (W - LEFT - 6 * GAP - BG - RM) / 8
    h = w * nz / nx
    TOP, RG = 12.0, 0.8
    H = TOP + len(SUBJ) * (h + RG) + 20.0
    fx, fy = (lambda mm: mm / W), (lambda mm: mm / H)
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    xs = lambda b, c: LEFT + b * (4 * w + 3 * GAP + BG) + c * (w + GAP)
    fig.text(0.005, fy(H - 2.5), "A", fontsize=8, fontweight="bold", va="center")
    fig.text(fx(xs(0, 0)), fy(H - 2.5), "winner-take-all", fontsize=6.5, va="center", color=P.INK2)
    fig.text(fx(xs(1, 0) - 3.0), fy(H - 2.5), "B", fontsize=8, fontweight="bold", va="center")
    fig.text(fx(xs(1, 0)), fy(H - 2.5), f"preference for the category, y = {YB} mm", fontsize=6.5, va="center",
             color=P.INK2)
    for i, cat in enumerate(C4):
        fig.text(fx(xs(1, i) + w / 2), fy(H - 8.0), cat, ha="center", va="center", fontsize=6.3, fontweight="bold",
                 color=P.CAT[cat])
    cmw = ListedColormap([P.CAT[c] for c in C4])
    pref_cmap = ListedColormap(plt.get_cmap("hot")(np.linspace(0.30, 0.93, 256))); pref_cmap.set_bad((0, 0, 0, 0))
    for r, s in enumerate(SUBJ):
        z = np.load(PS / f"{s}.npz")
        yb = H - TOP - (r + 1) * (h + RG)
        fig.text(fx(LEFT - 1.0), fy(yb + h / 2), f"P{r + 1}", ha="right", va="center", fontsize=6.5, fontweight="bold")
        Cm = np.stack([to_S(z["corr"][i], z, S) for i in range(4)])
        best = np.nanmax(np.nan_to_num(Cm, nan=-9), 0)
        win = np.where(np.isfinite(Cm).any(0) & (best > 0.02), np.nan_to_num(Cm, nan=-9).argmax(0).astype(float), np.nan)
        win[~M.inside(S)] = np.nan
        for c in range(4):
            ax = fig.add_axes([fx(xs(0, c)), fy(yb), fx(w), fy(h)])
            M.coronal(ax, win, S, c, cmw, -0.5, 3.5, title=(r == 0), lr=(r == 0 and c == 0), outline_lw=0.4,
                      pul_outline=False)
        V = np.stack([to_S(z["val"][i], z, S) for i in range(4)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(V, 0)
        reg = np.isfinite(mean) & (mean > THR)
        ratio = np.where(reg, V / np.where(reg, mean, 1.0), np.nan)
        side = np.sign(xw)[:, None, None] * np.ones(ratio.shape[1:])
        for i, cat in enumerate(C4):
            lev = []
            for sg in (-1, 1):
                vals = np.sort(ratio[i][np.isfinite(ratio[i]) & (side == sg)])[::-1]
                if vals.size:
                    lev.append(vals[min(19, vals.size - 1)])
            hot = float(np.mean(lev)) if lev else 2.0
            v = ratio[i].copy()
            v[~(v > 1.0)] = np.nan
            ax = fig.add_axes([fx(xs(1, i)), fy(yb), fx(w), fy(h)])
            M.coronal(ax, np.clip(v, 1.0, max(hot, 1.01)), S_b, 0, pref_cmap, 1.0, max(hot, 1.01), title=False,
                      outline_lw=0.4, pul_outline=False)
            mdl = "contrast" if cat == "early" else ("body" if cat == "body" else None)
            for g in (row for row in GV if mdl and row["subj"] == s and row["model"] == mdl):
                ii = to_idx(np.array([float(g[k]) for k in ("mni_x", "mni_y", "mni_z")]))
                ax.plot(ii[0], ii[2], "x", ms=3.0, color="white", mew=1.4, zorder=12)
                ax.plot(ii[0], ii[2], "x", ms=3.0, color=P.INK, mew=0.6, zorder=13)
    ybot = H - TOP - len(SUBJ) * (h + RG)
    fig.legend(handles=[Patch(color=P.CAT[c], label=c) for c in C4], loc="center left", ncol=4, fontsize=5.5,
               bbox_to_anchor=(fx(xs(0, 0)) - 0.01, fy(ybot - 5.0)), handlelength=1, columnspacing=1.2, frameon=False)
    for i, nm in enumerate(("LGN", "vPul", "dlPul", "dmPul")):
        xx = fx(xs(0, 0) + i * 13.0)
        fig.add_artist(Line2D([xx, xx + fx(3.0)], [fy(ybot - 11.0)] * 2, color=P.SUB[nm], lw=1.2,
                              transform=fig.transFigure))
        fig.text(xx + fx(3.6), fy(ybot - 11.0), nm, fontsize=5.5, va="center", color=P.SUB[nm], fontweight="bold")
    cax = fig.add_axes([fx(xs(1, 0) + 4.0), fy(ybot - 7.0), fx(4 * w - 8.0), fy(1.4)])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), pref_cmap), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["average", "hotspot"])
    cb.set_label("preference for the category (r / mean r of the 4 categories); hotspot = the participant's own level",
                 fontsize=5.5, labelpad=1.5)
    cb.ax.xaxis.set_label_position("top")
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    fig.legend(handles=[Line2D([], [], marker="x", ls="", color=P.INK, mew=0.8, ms=3.5,
                               label="the participant's seed voxel of Guest et al.")],
               loc="center left", bbox_to_anchor=(fx(xs(1, 0)), fy(ybot - 14.5)), fontsize=5.5, handlelength=1.0,
               frameon=False, borderaxespad=0)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_participants_fig3.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / "figS_participants_fig3.png")


if __name__ == "__main__":
    prep() if "prep" in sys.argv[1:] else main()
