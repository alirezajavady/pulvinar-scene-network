"""Figure 4, panel B (drawn by fig4_merged.py): removing the part shared with LGN, vPul or dmPul.

    python figures/figS_network_other_structures.py   -> {OUT}/figures/paper_code/figS_network_other_structures.{png,pdf}

For each pair of scene areas: the correlation between different presentations before and after removing the part
shared with LGN, vPul or dmPul, r12 - r1T r2T / rel_T (analysis/4_network/cc_partial_thal.py). The drop is tested
against each participant's 1,000 session-preserving shifts of that region's signal, t(7). values() is imported by
fig4_merged.py; this script alone draws panel B with BH-FDR over the 9 pair x region tests.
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
PAIRS = [("PPA", "RSC", "OPA"), ("OPA", "PPA", "RSC"), ("OPA", "RSC", "PPA")]
STR = ["LGN", "vPul", "dmPul"]
NOISE_FREE = "--noise-free" in sys.argv
NAME = "figS_network_other_structures" + ("_noise_free" if NOISE_FREE else "")


def tci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    t, p = stats.ttest_1samp(v, 0)
    h = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return v.mean(), v.mean() - h, v.mean() + h, t, p


def values():
    """per participant, pair and region: r before, r after removing the region, drop minus its null mean."""
    rows = []
    for subj in C.F1MM_SESSIONS:
        with np.load(IN / f"{subj}.npz", allow_pickle=True) as z:
            n = list(z["names"]); Sd = z["Sd"]; Sm = z["Sm"]; ti = list(z["thal_index"])
            Sdn = z["Sd_null"].astype(np.float64)
        ix = {s: i for i, s in enumerate(n)}
        rho = lambda a, b: Sd[a, b] / np.sqrt(Sd[a, a] * Sd[b, b])
        for a, b, _ in PAIRS:
            i1, i2 = ix[f"ctx:{a}:both"], ix[f"ctx:{b}:both"]
            s = 1.0 if NOISE_FREE else np.sqrt(Sd[i1, i1] * Sd[i2, i2] / (Sm[i1, i1] * Sm[i2, i2]))
            for t in STR:
                it = ix[f"thal:{t}:both"]; j = ti.index(it)
                drop = s * rho(i1, it) * rho(i2, it)
                null = s * np.mean(Sdn[:, j, i1] * Sdn[:, j, i2] / (Sd[it, it] * np.sqrt(Sd[i1, i1] * Sd[i2, i2])))
                rows.append(dict(subj=subj, pair=f"{a}-{b}", thal=t, before=s * rho(i1, i2),
                                 after=s * rho(i1, i2) - drop, drop_d=drop - null))
    return pd.DataFrame(rows)


def main():
    dv = values()
    rows = []
    for a, b, _ in PAIRS:
        for t in STR:
            x = dv[(dv.pair == f"{a}-{b}") & (dv.thal == t)].sort_values("subj")
            _, _, _, tt, p = tci(x.drop_d)
            mb = x.before.mean()
            ma, la, ha, _, _ = tci(x.after)
            rows.append(dict(pair=f"{a}-{b}", removed=t, before=mb, after=ma, after_lo=la, after_hi=ha, t=tt, p=p))
    S = pd.DataFrame(rows)
    S["q"] = P.bh(S.p.values)
    for r in S.itertuples():
        print(f"{r.pair:8s} before {r.before:.3f} - {r.removed:6s} {r.after:.3f} [{r.after_lo:.3f}, {r.after_hi:.3f}] "
              f"({r.after / r.before:.0%} kept)  drop vs null t(7) {r.t:.2f}, p {r.p:.2g}, q {r.q:.2g}")
    for t in STR:
        print(f"  {t}: all q >= {S[S.removed == t].q.min():.2g}")
    # drawn like Figure 4: each participant's values
    # linked, brackets = the tested comparison (before vs after removing each region), filled means
    P.style()
    H, AXB, AXH = 66.0, 10.0, 50.0                       # figure height, axes bottom and height (mm)
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    ax = fig.add_axes([0.075, AXB / H, 0.91, AXH / H])
    W_ = 0.22
    YS = 1.0 if NOISE_FREE else dv.before.max()          # bracket spacing scales with the values
    tk, tl = [], []
    for k, (a, b, _) in enumerate(PAIRS):
        pr = f"{a}-{b}"
        X = {t: dv[(dv.pair == pr) & (dv.thal == t)].sort_values("subj") for t in STR}
        before = X[STR[0]].before.values
        cols = [("before", "#8C8C8C", before)] + [(f"– {t}", P.SUB[t], X[t].after.values) for t in STR]
        xs = k + (np.arange(len(cols)) - (len(cols) - 1) / 2) * W_
        for xa, (_, _, v) in zip(xs[1:], cols[1:]):      # each participant: before -> after removing the region
            for u, v_ in zip(before, v):
                ax.plot([xs[0], xa], [u, v_], color="#DADADA", lw=0.3, zorder=1)
        for xx, (lab, col, v) in zip(xs, cols):
            ax.scatter(np.full(v.size, xx), v, s=4, color=col, alpha=0.75, linewidths=0, zorder=3)
            m, h = v.mean(), stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
            ax.errorbar(xx + 0.05, m, yerr=h, fmt="o", ms=3.0, color=col, mec="white", mew=0.6, elinewidth=0.8,
                        capsize=0, zorder=4)
            tk.append(xx); tl.append(lab)
        top = max(float(np.max(v)) for _, _, v in cols)
        for lev, (xa, t) in enumerate(zip(xs[1:], STR)):  # the drop vs each participant's null, BH-FDR over 9
            q = S[(S.pair == pr) & (S.removed == t)].q.iloc[0]
            yb = top + YS * (0.06 + lev * 0.09)
            ax.plot([xs[0], xs[0], xa, xa], [yb - 0.02 * YS, yb, yb, yb - 0.02 * YS], color=P.INK, lw=0.5)
            ax.text((xs[0] + xa) / 2, yb + 0.004 * YS, P.stars(q), ha="center", va="bottom", fontsize=5.2,
                    color=P.INK if q < 0.05 else P.INK2)
        ax.text(k, -0.12, f"{a}–{b}", ha="center", va="top", fontsize=6, transform=ax.get_xaxis_transform())
    for k in (0.5, 1.5):
        ax.axvline(k, color="#E5E5E5", lw=0.6, zorder=0)
    ax.set_xticks(tk); ax.set_xticklabels(tl, fontsize=5)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.0, 1.4 * YS)
    ax.set_ylabel("correlation between the two areas\n(noise-free r)" if NOISE_FREE else
                  "correlation between the two areas (r)", fontsize=6)
    ax.tick_params(labelsize=5); ax.spines[["top", "right"]].set_visible(False)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None)
    print("->", C.FIGURES_OUT / f"{NAME}.png")


if __name__ == "__main__":
    main()
