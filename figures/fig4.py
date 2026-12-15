"""Figure 4, panel A (drawn by fig4_merged.py): coupling between the scene-selective areas before and after removing
the part shared with the third scene-selective area or with dlPul.

    python figures/fig4.py                 -> {OUT}/figures/paper_code/fig4.{png,pdf}   (panel A alone)

For each pair of scene areas (PPA-RSC, OPA-PPA, OPA-RSC; mean signals of both hemispheres): their correlation between
different presentations of the same image, before and after removing the part shared with C (the third scene area or
dlPul):  r12 - r1C r2C / rel_C,  rel_C = the correlation of C between different presentations. All values come from
analysis/4_network/cc_partial_thal.py (Sd, Sm). --noise-free draws the same with noise-free correlations instead.
Brackets (t(7), BH-FDR over the three pairs, separately for each kind of bracket):
  before vs third area removed   paired t-test
  before vs dlPul removed        the drop minus its mean under each participant's 1,000 session-preserving shifts
  third area vs dlPul removed    paired t-test on the two drops
"""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import config as C
import paper_style as P

IN = C.F1MM_OUT / "cc_partial"
PAIRS = [("PPA", "RSC", "OPA"), ("OPA", "PPA", "RSC"), ("OPA", "RSC", "PPA")]     # (area 1, area 2, third area)
NOISE_FREE = "--noise-free" in sys.argv
NAME = "fig4_noise_free" if NOISE_FREE else "fig4"


def tci(v):
    v = np.asarray(v, float)
    t, p = stats.ttest_1samp(v, 0)
    h = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return v.mean(), v.mean() - h, v.mean() + h, t, p


def values():
    """per participant and pair: r before, after removing the third area, after removing dlPul (+ dlPul's null drop)."""
    rows = []
    for subj in C.F1MM_SESSIONS:
        with np.load(IN / f"{subj}.npz", allow_pickle=True) as z:
            n = list(z["names"]); Sd = z["Sd"]; Sm = z["Sm"]; ti = list(z["thal_index"])
            Sdn = z["Sd_null"].astype(np.float64)
        ix = {s: i for i, s in enumerate(n)}
        it = ix["thal:dlPul:both"]; j = ti.index(it)
        rho = lambda a, b: Sd[a, b] / np.sqrt(Sd[a, a] * Sd[b, b])
        for a, b, c in PAIRS:
            i1, i2, i3 = ix[f"ctx:{a}:both"], ix[f"ctx:{b}:both"], ix[f"ctx:{c}:both"]
            s = 1.0 if NOISE_FREE else np.sqrt(Sd[i1, i1] * Sd[i2, i2] / (Sm[i1, i1] * Sm[i2, i2]))
            r, third, dl = s * rho(i1, i2), s * rho(i1, i3) * rho(i2, i3), s * rho(i1, it) * rho(i2, it)
            dl_null = s * np.mean(Sdn[:, j, i1] * Sdn[:, j, i2] / (Sd[it, it] * np.sqrt(Sd[i1, i1] * Sd[i2, i2])))
            rows.append(dict(subj=subj, pair=f"{a}-{b}", third=c, before=r, after_third=r - third, after_dlpul=r - dl,
                             drop_third=third, drop_dlpul=dl, drop_dlpul_null=dl_null))
    d = pd.DataFrame(rows)
    g = []
    for (pr, c), x in d.groupby(["pair", "third"], sort=False):
        row = dict(pair=pr, third=c)
        for k in ("before", "after_third", "after_dlpul"):
            m, lo, hi, _, _ = tci(x[k]); row.update({k: m, f"{k}_lo": lo, f"{k}_hi": hi})
        _, _, _, row["t_third"], row["p_third"] = tci(x.drop_third)
        _, _, _, row["t_dlpul"], row["p_dlpul"] = tci(x.drop_dlpul - x.drop_dlpul_null)
        _, _, _, row["t_cmp"], row["p_cmp"] = tci(x.drop_third - x.drop_dlpul)
        g.append(row)
    G = pd.DataFrame(g)
    for k in ("third", "dlpul", "cmp"):
        G[f"q_{k}"] = P.bh(G[f"p_{k}"].values)
    for r in G.itertuples():
        print(f"{r.pair}: before {r.before:.3f} [{r.before_lo:.3f}, {r.before_hi:.3f}]\n"
              f"   - {r.third}: {r.after_third:.3f} [{r.after_third_lo:.3f}, {r.after_third_hi:.3f}] "
              f"({r.after_third / r.before:.0%} kept) paired t(7) {r.t_third:.2f}, q {r.q_third:.2g}\n"
              f"   - dlPul: {r.after_dlpul:.3f} [{r.after_dlpul_lo:.3f}, {r.after_dlpul_hi:.3f}] "
              f"({r.after_dlpul / r.before:.0%} kept) vs null t(7) {r.t_dlpul:.2f}, q {r.q_dlpul:.2g}\n"
              f"   {r.third} vs dlPul: paired t(7) {r.t_cmp:.2f}, q {r.q_cmp:.2g}")
    return d, G


def main():
    d, G = values()
    P.style()
    H, AXB, AXH = 57.3, 9.0, 42.24                       # figure height, axes bottom and height (mm); no legend below:
    fig = plt.figure(figsize=(P.W2 * 0.62, H * P.MM))     # the x labels name every column
    ax = fig.add_axes([0.13, AXB / H, 0.84, AXH / H])
    cb, cdl = "#8C8C8C", P.SUB["dlPul"]
    W = 0.27
    YS = 1.0 if NOISE_FREE else d.before.max()                # bracket spacing and limits scale with the values
    tl, tk = [], []
    for k, (a, b, c) in enumerate(PAIRS):
        pr = f"{a}-{b}"
        x = d[d.pair == pr].sort_values("subj"); g = G[G.pair == pr].iloc[0]
        xs = [k - W, k, k + W]
        cols = [cb, P.AREA[c], cdl]
        keys = ["before", "after_third", "after_dlpul"]
        for i in range(len(x)):
            for xa, kk in zip(xs[1:], keys[1:]):
                ax.plot([xs[0], xa], [x.before.values[i], x[kk].values[i]], color="#DADADA", lw=0.3, zorder=1)
        for xx, kk, col in zip(xs, keys, cols):
            v = x[kk].values
            ax.scatter(np.full(v.size, xx), v, s=4, color=col, alpha=0.75, linewidths=0, zorder=3)
            ax.errorbar(xx + 0.07, g[kk], yerr=[[g[kk] - g[f"{kk}_lo"]], [g[f"{kk}_hi"] - g[kk]]], fmt="o", ms=3.0,
                        color=col, mec="white", mew=0.6, elinewidth=0.8, capsize=0, zorder=4)
        top = max(x[keys].max().max(), g.before_hi)
        e = 0.015                                         # level 0: columns 1-2 and 2-3 side by side; level 1: columns 1-3
        for lev, x0_, xa, q in ((0, xs[0], xs[1] - e, g.q_third), (0, xs[1] + e, xs[2], g.q_cmp),
                                (1, xs[0], xs[2], g.q_dlpul)):
            yb = top + YS * (0.07 + lev * 0.12)
            ax.plot([x0_, x0_, xa, xa], [yb - 0.025 * YS, yb, yb, yb - 0.025 * YS], color=P.INK, lw=0.5)
            ax.text((x0_ + xa) / 2, yb + 0.004 * YS, P.stars(q), ha="center", va="bottom", fontsize=5.2,
                    color=P.INK if q < 0.05 else P.INK2)
        tk += xs; tl += ["before", f"– {c}", "– dlPul"]
    ax.axhline(0, color=P.INK2, lw=0.4, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(tk); ax.set_xticklabels(tl, fontsize=5)
    for k, (a, b, c) in enumerate(PAIRS):
        ax.text(k, -0.13, f"{a}–{b}", ha="center", va="top", fontsize=6, transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.35 * YS, 1.4 * YS)
    ax.set_ylabel("correlation between the two areas (noise-free r)" if NOISE_FREE else
                  "correlation between the two areas (r)", fontsize=6)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=5.5)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None)
    print("->", C.FIGURES_OUT / f"{NAME}.png")


if __name__ == "__main__":
    main()
