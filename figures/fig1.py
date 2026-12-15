"""Figure 1 - each thalamic subregion's coupling with the cortex; dlPul's coupling with the scene-selective areas does
not come from early visual cortex.

    python figures/fig1.py prep            # flatmap inputs (a): {OUT}/figures/paper/flat_src/fig1g_*.npz
    python lib/paper_flat.py               # render them with pycortex (Linux / WSL): .../flat_png/fig1g_*.png
    python figures/fig1.py                 # draw the figure -> {OUT}/figures/paper_code/fig1.{png,pdf}

A  group (8 participants) different-trial correlation between each thalamic subregion's mean signal and every vertex of
   the fsaverage cortex, shown where the correlation is reliable in >= 5 of 8 participants (Guest et al.'s rule:
   >= 95 % of image bootstraps above 0)                       analysis/2_correlation/thal_seed_guest_fsavg.py,
                                                              thal_seed_guest_fsavg.py --render -> render_diff.npz
B  coupling with early visual cortex (V1v..hV4) and the scene-selective areas (OPA, PPA, RSC): mean over each area's
   vertices of the different-trial r, equal weight per area   thal_cortex_roi.py -> thal_cortex/{subj}_a31.npz
C  unique coupling: noise-corrected partial r of each subregion with early visual cortex (the 3 scene areas removed)
   and with the scene areas (the 7 early visual areas removed); filled mean = p < .05, open = n.s.
                                                              partial_extra.py -> partial/extra/{subj}_extra.npz
D  dlPul's coupling with the scene areas (their mean and each area) as r and as partial r (7 early areas removed), area
   mean signals                                               partial_early.py -> partial/a42_results.npz
Tests: each participant's observed value minus the mean of its own session-preserving permutation null, t(7);
B and C corrected with Supplementary Table 1 (BH-FDR within each part; supp_table1_values.py -> paper_tables/
supp_table1.json); D BH-FDR within its 8 column tests and within its 4 bracket tests. FDR-corrected values are
labelled p, as in the text.
"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import config as C
import paper_style as P

OUT = C.F1MM_OUT
SUBJ = list(C.F1MM_SESSIONS)
STRUCT = ["LGN", "vPul", "dlPul", "dmPul"]
EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]
SCENE = ["OPA", "PPA", "RSC"]
VMAX = 0.035                                          # colour range of the maps in a
RAW = "#9a9a9a"                                       # d: r with nothing removed
FLATSRC = P.FIG / "flat_src"
XR, WR = 0.575, 0.405                                 # right column (B-D): left edge and width, close to the flatmaps


# ------------------------------------------------------------------------------------------------------------ data
def prep():
    """a: group mean r where reliable in >= 5 of 8 participants (NaN elsewhere) -> flat_src/fig1g_{struct}.npz."""
    z = np.load(OUT / "guest_fsavg" / "render_diff.npz", allow_pickle=True)
    seeds = list(z["seeds"])
    FLATSRC.mkdir(parents=True, exist_ok=True)
    for g in STRUCT:
        i = seeds.index(f"{g}_both")
        d = np.where(z["guest_mask"][i], z["mean_r"][i], np.nan).astype(np.float32)
        np.savez(FLATSRC / f"fig1g_{g}.npz", data=d, vmin=-VMAX, vmax=VMAX, cmap="RdBu_r")
        print(f"  fig1g_{g}: {np.isfinite(d).mean():.1%} of vertices shown")
    print("-> now render with: python lib/paper_flat.py  (pycortex)")


def a31(subj):
    """thalamus -> cortex ROI coupling of one participant (observed + its 10 000 permutation nulls)."""
    d = np.load(OUT / "thal_cortex" / f"{subj}_a31.npz", allow_pickle=True)
    cols = [str(c) for c in d["cols"]]
    return dict(cols=cols, seeds=[str(x) for x in d["seeds"]], obs=d["obs"], null=d["null_named"].astype(np.float64),
                ncols=[c for c, n in zip(cols, d["named"]) if n])


def a31_mean(d, struct, rois):
    """equal-weight mean over `rois` of the vertex-averaged r -> (observed, null [n_perm])."""
    o, n = 0.0, 0.0
    for r in rois:
        c = f"{r}/both"
        i, j = d["seeds"].index(f"{struct}_both"), d["ncols"].index(c)
        o = o + d["obs"][i, d["cols"].index(c)] / len(rois)
        n = n + d["null"][:, i, j] / len(rois)
    return o, n


def coupling():
    """b: {struct: {'early'|'scene': observed r [8]}}."""
    D = [a31(s) for s in SUBJ]
    return {g: {part: np.array([float(a31_mean(d, g, rois)[0]) for d in D])
                for part, rois in (("early", EARLY), ("scene", SCENE))} for g in STRUCT}


def unique(struct, meas):
    """c: observed noise-corrected partial r per participant (partial_extra.py, bilateral series)."""
    o = []
    for s in SUBJ:
        with np.load(OUT / "partial" / "extra" / f"{s}_extra.npz", allow_pickle=True) as z:
            i, j = list(z["series"]).index(f"{struct}_both"), list(z["measures"]).index(meas)
            o.append(z["obs"][i, j])
    return np.array(o)


def dlpul_partial():
    """d: dlPul r and partial r with the scene mean and each scene area, observed and null means [8, 3]."""
    Rz = np.load(OUT / "partial" / "a42_results.npz")
    i = ["LGN", "vPul", "dlPul", "dmPul", "SC"].index("dlPul")      # partial_early.REG order
    raw = np.array([Rz[f"{s}_raw_obs"][i] for s in SUBJ])
    par = np.array([Rz[f"{s}_corr7_obs"][i] for s in SUBJ])
    rn = np.array([Rz[f"{s}_raw_null"].mean(0)[i] for s in SUBJ])
    pn = np.array([Rz[f"{s}_corr7_null"].mean(0)[i] for s in SUBJ])
    return raw, par, rn, pn


# ----------------------------------------------------------------------------------------------------------- figure
def main():
    P.style()
    Q = {k: v[6] for k, v in json.load(open(OUT / "paper_tables" / "supp_table1.json")).items()}
    H = 160
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    # a: flatmaps
    for i, g in enumerate(STRUCT):
        ax = fig.add_axes([0.0, (H - 36 - i * 35.4) / H, 0.53, 33 / H])
        ax.imshow(P.flatimg(f"fig1g_{g}")); ax.axis("off")
        ax.text(-0.01, 0.80, g, transform=ax.transAxes, fontsize=7, fontweight="bold", color=P.SUB[g], ha="right",
                va="center")                              # beside the map, not on it
        if i == 0:
            P.label(ax, "A", x=-0.01, y=0.98)
    cax = fig.add_axes([0.16, 10 / H, 0.22, 0.012 * 118 / H])
    cb = fig.colorbar(ScalarMappable(Normalize(-VMAX, VMAX), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-VMAX, 0, VMAX])
    cb.set_label("correlation with the thalamic seed (r)", fontsize=6); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.5)
    # b: early vs scene coupling, observed r; stars = table-corrected p
    B = coupling()
    ax = fig.add_axes([XR, 0.70, WR, 0.25]); P.label(ax, "B")
    for k, g in enumerate(STRUCT):
        e, sc = B[g]["early"], B[g]["scene"]
        x0, x1 = k * 3, k * 3 + 1
        P.paired(ax, x0, x1, e, sc, P.SUB[g])
        P.dots(ax, x0, e, P.CAT["early"], width=0.0, mean=False, ms=1.8)
        P.dots(ax, x1, sc, P.CAT["scene"], width=0.0, mean=False, ms=1.8)
        for x, v, c in ((x0, e, P.CAT["early"]), (x1, sc, P.CAT["scene"])):
            ax.plot([x - 0.35, x + 0.35], [v.mean()] * 2, color=c, lw=1.4, zorder=5)
        for x, part in ((x0, "early"), (x1, "scene")):
            q = Q[f"raw {g} {part}"]
            ax.text(x, 0.047, P.stars(q), ha="center", va="bottom", fontsize=5.2, color=P.INK if q < 0.05 else P.INK2)
        ax.text(k * 3 + 0.5, 0.058, g, ha="center", fontsize=6, color=P.SUB[g], fontweight="bold")
    P.zero(ax)
    ax.set_xticks([k * 3 + o for k in range(len(STRUCT)) for o in (0, 1)])
    ax.set_xticklabels(["early", "scene"] * len(STRUCT), rotation=90, fontsize=5.5)
    ax.set_ylabel("thalamus → cortex coupling\n(r)"); ax.set_ylim(-0.022, 0.064)
    # c: unique coupling, observed partial r; filled + stars = table-corrected p
    ax = fig.add_axes([XR, 0.36, WR, 0.24]); P.label(ax, "C")
    top = 0.0
    for k, g in enumerate(STRUCT):
        for off, meas, part, col, seed in ((-0.17, "u_early|scene", "early", P.CAT["early"], k),
                                           (0.17, "u_scene:scene", "scene", P.CAT["scene"], k + 9)):
            o = unique(g, meas)
            top = max(top, np.max(o))
            P.dots(ax, k + off, o, col, width=0.12, ms=1.8, seed=seed, test=0.0)
            line = ax.__dict__["_sigtests"].pop()[0]
            q = Q[f"uniq {g} {part}"]
            if not q < 0.05:
                line.set_markerfacecolor("white"); line.set_markeredgecolor(col); line.set_markeredgewidth(0.7)
    ax.__dict__.pop("_sigtests", None)
    for k, g in enumerate(STRUCT):
        for off, part in ((-0.17, "early"), (0.17, "scene")):
            q = Q[f"uniq {g} {part}"]
            ax.text(k + off, top + 0.006, P.stars(q), ha="center", va="bottom", fontsize=5.2,
                    color=P.INK if q < 0.05 else P.INK2)
    P.zero(ax)
    ax.set_ylim(top=top + 0.016)
    ax.set_xticks(range(len(STRUCT))); ax.set_xticklabels(STRUCT)
    for t_, g in zip(ax.get_xticklabels(), STRUCT):
        t_.set_color(P.SUB[g]); t_.set_fontweight("bold")
    ax.set_ylabel("unique coupling\n(partial r)")
    ax.scatter([], [], color=P.CAT["early"], s=5, label="early visual (scene areas removed)")
    ax.scatter([], [], color=P.CAT["scene"], s=5, label="scene areas (early visual removed)")
    # what the large markers mean: mean of the 8 participants, filled when significant
    hd, lb = ax.get_legend_handles_labels()
    hd += [plt.Line2D([], [], marker="o", ls="", ms=3.2, color=P.INK2, mec="white", mew=0.5),
           plt.Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=P.INK2, mew=0.7)]
    lb += ["mean, p < .05 (FDR-corrected)", "mean, n.s."]
    ax.legend(hd, lb, loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=5.2, handletextpad=0.2, borderaxespad=0.2)
    # d: dlPul r vs partial r for the scene mean and each scene area
    raw, par, rn, pn = dlpul_partial()
    NUL = [(rn.mean(1), pn.mean(1))] + [(rn[:, j], pn[:, j]) for j in range(3)]
    G = [("scene (mean)", raw.mean(1), par.mean(1), P.CAT["scene"])] + \
        [(a, raw[:, j], par[:, j], P.AREA[a]) for j, a in enumerate(SCENE)]
    ax = fig.add_axes([XR, 0.07, WR, 0.19]); P.label(ax, "D")
    for k, (name, a, b, col) in enumerate(G):
        x0, x1 = k * 3, k * 3 + 1
        P.paired(ax, x0, x1, a, b, col)
        P.dots(ax, x0, a, RAW, width=0.0, mean=False, ms=1.8)
        P.dots(ax, x1, b, col, width=0.0, mean=False, ms=1.8)
        for x, v, c in ((x0, a, RAW), (x1, b, col)):
            ax.plot([x - 0.35, x + 0.35], [v.mean()] * 2, color=c, lw=1.4, zorder=5)
        ax.plot([x0, x0, x1, x1], [0.0875, 0.0895, 0.0895, 0.0875], color=P.INK2, lw=0.5, clip_on=False)
    qcol = P.mark(ax, [k * 3 + o for k in range(len(G)) for o in (0, 1)], [v for _, a, b, _ in G for v in (a, b)],
                  y=0.0805, fs=5.2, paired_to=[v for nn in NUL for v in nn])
    qpair = P.mark(ax, [k * 3 + 0.5 for k in range(len(G))], [b for *_, b, _ in G], paired_to=[a for _, a, *_ in G],
                   y=0.0905, fs=5.2)
    P.zero(ax)
    ax.set_xlim(-0.7, len(G) * 3 - 1.3); ax.set_ylim(-0.005, 0.1)
    ax.set_xticks([k * 3 + 0.5 for k in range(len(G))]); ax.set_xticklabels([g[0] for g in G], fontsize=6)
    for t_, g in zip(ax.get_xticklabels(), G):
        t_.set_color(g[3]); t_.set_fontweight("bold")
    ax.set_ylabel("dlPul coupling\n(r / partial r)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=RAW, ms=3, label="r"),
                       plt.Line2D([], [], marker="o", ls="", color=P.CAT["scene"], ms=3,
                                  label="partial r (early visual removed)")],
              loc="lower left", bbox_to_anchor=(0.04, 1.03), ncol=2, fontsize=5.5, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0.1)
    print("d columns (r, partial r) corrected p:", np.round(qcol, 4))
    print("d brackets (partial r vs r) corrected p:", np.round(qpair, 4))
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"fig1{P.TAG}.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / f"fig1{P.TAG}.png")


if __name__ == "__main__":
    prep() if "prep" in sys.argv[1:] else main()
