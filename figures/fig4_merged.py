"""Figure 4 - dlPul and the coupling between the scene-selective areas.

    python figures/fig4_merged.py          -> {OUT}/figures/paper_code/fig4_merged.{png,pdf}, fig4_dlpul_vs_others.csv

A  each pair of scene areas before and after removing the part shared with the third scene area or with dlPul
   (figures/fig4.py)
B  the same pairs before and after removing the part shared with LGN, vPul or dmPul
   (figures/figS_network_other_structures.py); the values before removal are the same as in A
Same units as Figures 1-2 (correlations between different presentations; the removed part r1C r2C / rel_C).
Brackets (t(7), BH-FDR over the three pairs, separately for each kind of bracket and each removed region):
  before vs third area removed     paired t-test on the drop
  before vs a thalamic region      the drop minus its mean under each participant's 1,000 session-preserving shifts
  third area vs dlPul removed      paired t-test on the two drops
Also printed and saved (text of the Results): in every pair, the drop after removing dlPul minus the drop after
removing LGN, vPul or dmPul, tested against the same shifts, BH-FDR over the 9 pair x region comparisons, with n/8.
--control-family9 corrects panel B over all 9 pair x region tests instead.
"""
import contextlib, io, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "figures"), str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import config as C
import paper_style as P
import fig4 as F4
import figS_network_other_structures as FS

FAMILY9 = "--control-family9" in sys.argv
NAME = "fig4_merged" + ("_family9" if FAMILY9 else "")
GRAY = "#8C8C8C"


def b_tests(dv):
    """B: per pair x region, t(7) of the drop minus its null mean; BH over the 3 pairs per region (or over all 9)."""
    rows = []
    for a, b, _ in F4.PAIRS:
        for t in FS.STR:
            x = dv[(dv.pair == f"{a}-{b}") & (dv.thal == t)]
            tt, p = stats.ttest_1samp(x.drop_d.values, 0)
            rows.append(dict(pair=f"{a}-{b}", removed=t, t=tt, p=p, before=x.before.mean(), after=x.after.mean()))
    S = pd.DataFrame(rows)
    if FAMILY9:
        S["q"] = P.bh(S.p.values)
    else:
        S["q"] = np.nan
        for t, idx in S.groupby("removed").groups.items():
            S.loc[idx, "q"] = P.bh(S.loc[idx, "p"].values)
    return S


def bracket(ax, x0, x1, top, lev, q, YS):
    yb = top + YS * (0.07 + lev * 0.12)
    ax.plot([x0, x0, x1, x1], [yb - 0.025 * YS, yb, yb, yb - 0.025 * YS], color=P.INK, lw=0.5)
    ax.text((x0 + x1) / 2, yb + 0.004 * YS, P.stars(q), ha="center", va="bottom", fontsize=5.2,
            color=P.INK if q < 0.05 else P.INK2)


def column(ax, xx, v, col, dx):
    ax.scatter(np.full(v.size, xx), v, s=4, color=col, alpha=0.75, linewidths=0, zorder=3)
    m, h = v.mean(), stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    ax.errorbar(xx + dx, m, yerr=h, fmt="o", ms=3.0, color=col, mec="white", mew=0.6, elinewidth=0.8, capsize=0,
                zorder=4)


def frame(ax, YS, tk, tl):
    ax.axhline(0, color=P.INK2, lw=0.4, ls=(0, (2, 2)), zorder=0)
    for k in (0.5, 1.5):
        ax.axvline(k, color="#E5E5E5", lw=0.6, zorder=0)
    ax.set_xticks(tk); ax.set_xticklabels(tl, fontsize=5)
    for k, (a, b, _) in enumerate(F4.PAIRS):
        ax.text(k, -0.14, f"{a}–{b}", ha="center", va="top", fontsize=6, transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.35 * YS, 1.4 * YS)
    ax.set_ylabel("correlation between the two areas (r)", fontsize=6)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=5.5)


def dlpul_vs_others():
    """For every pair of scene areas: the drop after removing dlPul minus the drop after removing LGN, vPul or dmPul.
    The same session-preserving shifts were applied to every thalamic region, so the shifted data give the null of the
    difference. t(7) on (observed - null mean), BH-FDR over the 9 pair x region comparisons; n/8 = participants whose
    one-sided permutation p < .05. Written to {FIGURES_OUT}/fig4_dlpul_vs_others.csv."""
    rows = []
    for a, b, _ in F4.PAIRS:
        for other in FS.STR:
            d, nsig = [], 0
            for subj in C.F1MM_SESSIONS:
                with np.load(FS.IN / f"{subj}.npz", allow_pickle=True) as z:
                    n = list(z["names"]); Sd = z["Sd"]; Sm = z["Sm"]; ti = list(z["thal_index"])
                    Sdn = z["Sd_null"].astype(np.float64)
                ix = {s: i for i, s in enumerate(n)}
                i1, i2 = ix[f"ctx:{a}:both"], ix[f"ctx:{b}:both"]
                s = np.sqrt(Sd[i1, i1] * Sd[i2, i2] / (Sm[i1, i1] * Sm[i2, i2]))

                def drop(region):                         # observed drop and its value under every shift
                    it = ix[f"thal:{region}:both"]; j = ti.index(it)
                    den = Sd[it, it] * np.sqrt(Sd[i1, i1] * Sd[i2, i2])
                    return s * Sd[i1, it] * Sd[i2, it] / den, s * Sdn[:, j, i1] * Sdn[:, j, i2] / den
                (o1, n1), (o2, n2) = drop("dlPul"), drop(other)
                obs, null = o1 - o2, n1 - n2
                d.append(obs - null.mean())
                nsig += (1 + (null >= obs).sum()) / (1 + null.size) < 0.05
            tt, pp = stats.ttest_1samp(d, 0)
            rows.append(dict(pair=f"{a}-{b}", other=other, diff=float(np.mean(d)), t=tt, p=pp, n_sig=int(nsig)))
    S = pd.DataFrame(rows)
    S["p_fdr"] = P.bh(S.p.values)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(C.FIGURES_OUT / "fig4_dlpul_vs_others.csv", index=False, float_format="%.6g")
    for r in S.itertuples():
        print(f"dlPul vs {r.other:5s} {r.pair}: drop difference {r.diff:+.4f}, t(7) {r.t:.2f}, p {r.p_fdr:.2g}, "
              f"{r.n_sig}/8")
    return S


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        d, G = F4.values()
    dv = FS.values()
    S = b_tests(dv)
    for r in G.itertuples():
        print(f"A {r.pair}: - {r.third} p {r.q_third:.2g} | - dlPul p {r.q_dlpul:.2g} | {r.third} vs dlPul p {r.q_cmp:.2g}")
    for r in S.itertuples():
        print(f"B {r.pair}: - {r.removed:5s} {r.before:.3f} -> {r.after:.3f}  t(7) {r.t:.2f}, p {r.q:.2g}")
    dlpul_vs_others()
    for (a, b, _) in F4.PAIRS:                            # the 'before' column is the same in both rows
        u = d[d.pair == f"{a}-{b}"].sort_values("subj").before.values
        w = dv[(dv.pair == f"{a}-{b}") & (dv.thal == "LGN")].sort_values("subj").before.values
        assert np.allclose(u, w), (a, b)
    P.style()
    YS = d.before.max()                                   # one scale for both rows
    H, AH, BOT, GAP, TOP = 117.0, 43.0, 11.0, 16.0, 4.0   # figure height, axes height, bottom, gap between rows, top (mm)
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    yB, yA = BOT, BOT + AH + GAP
    axA = fig.add_axes([0.075, yA / H, 0.91, AH / H])
    axB = fig.add_axes([0.075, yB / H, 0.91, AH / H])
    # A - third scene area and dlPul (figures/fig4.py)
    W, tk, tl = 0.27, [], []
    for k, (a, b, c) in enumerate(F4.PAIRS):
        pr = f"{a}-{b}"
        x = d[d.pair == pr].sort_values("subj"); g = G[G.pair == pr].iloc[0]
        xs = [k - W, k, k + W]
        keys, cols = ["before", "after_third", "after_dlpul"], [GRAY, P.AREA[c], P.SUB["dlPul"]]
        for i in range(len(x)):
            for xa, kk in zip(xs[1:], keys[1:]):
                axA.plot([xs[0], xa], [x.before.values[i], x[kk].values[i]], color="#DADADA", lw=0.3, zorder=1)
        for xx, kk, col in zip(xs, keys, cols):
            column(axA, xx, x[kk].values, col, 0.07)
        top = max(x[keys].max().max(), g.before_hi)
        e = 0.015
        bracket(axA, xs[0], xs[1] - e, top, 0, g.q_third, YS)
        bracket(axA, xs[1] + e, xs[2], top, 0, g.q_cmp, YS)
        bracket(axA, xs[0], xs[2], top, 1, g.q_dlpul, YS)
        tk += xs; tl += ["before", f"– {c}", "– dlPul"]
    frame(axA, YS, tk, tl)
    # B - LGN, vPul and dmPul (figures/figS_network_other_structures.py)
    W_, tk, tl = 0.22, [], []
    for k, (a, b, _) in enumerate(F4.PAIRS):
        pr = f"{a}-{b}"
        X = {t: dv[(dv.pair == pr) & (dv.thal == t)].sort_values("subj") for t in FS.STR}
        before = X[FS.STR[0]].before.values
        cols = [("before", GRAY, before)] + [(f"– {t}", P.SUB[t], X[t].after.values) for t in FS.STR]
        xs = k + (np.arange(len(cols)) - (len(cols) - 1) / 2) * W_
        for xa, (_, _, v) in zip(xs[1:], cols[1:]):
            for u, v_ in zip(before, v):
                axB.plot([xs[0], xa], [u, v_], color="#DADADA", lw=0.3, zorder=1)
        for xx, (lab, col, v) in zip(xs, cols):
            column(axB, xx, v, col, 0.05)
            tk.append(xx); tl.append(lab)
        top = max(float(np.max(v)) for _, _, v in cols)
        for lev, (xa, t) in enumerate(zip(xs[1:], FS.STR)):
            bracket(axB, xs[0], xa, top, lev, S[(S.pair == pr) & (S.removed == t)].q.iloc[0], YS)
    frame(axB, YS, tk, tl)
    fig.text(0.005, (H - 2.5) / H, "A", fontsize=8, fontweight="bold", va="center")
    fig.text(0.005, (yB + AH + 3.5) / H, "B", fontsize=8, fontweight="bold", va="center")
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None)
    print("->", C.FIGURES_OUT / f"{NAME}.png")


if __name__ == "__main__":
    main()
