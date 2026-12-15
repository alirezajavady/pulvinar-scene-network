"""Shared figure style and statistics helpers.

Arial 5-7 pt text, bold capital panel letters, two-column width 183 mm, colour-blind-safe colours fixed per thalamic
region and cortical category; figures are saved as 600-dpi PNG and vector PDF.
Statistics: one-sample t-tests across participants, Benjamini-Hochberg FDR (bh), significance stars, and filled
(p < .05) or open (not significant) mean markers. FDR-corrected values are labelled p.
"""
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C

# Flatmaps with every face- and body-selective area outlined: --allcat (or
# PULV_ALLCAT=1) reads the renders in flat_png_allcat (lib/paper_flat.py --allcat); the figure scripts then save
# their output with the suffix TAG = "_allcat", so the original figures stay.
ALLCAT = "--allcat" in sys.argv or os.environ.get("PULV_ALLCAT") == "1"
while "--allcat" in sys.argv:
    sys.argv.remove("--allcat")
TAG = "_allcat" if ALLCAT else ""
# Anatomical MNI panels: --anat (or PULV_ANAT=1) draws the MNI
# coronal panels on the 8-subject mean T1, both hemispheres with the midline, the FreeSurfer pulvinar (>= 3/8) dashed;
# maps are shown wherever they exist inside the anatomical thalamus (paper_mni.py).
ANAT = "--anat" in sys.argv or os.environ.get("PULV_ANAT") == "1"
while "--anat" in sys.argv:
    sys.argv.remove("--anat")
# Whole anatomical pulvinar: --wholepul makes paper_mni.load() read the "_group_wholepul" version of a
# group map when it exists (NSD voxels + the anatomical voxels outside NSD's labels, anat_results.py).
WHOLEPUL = "--wholepul" in sys.argv or os.environ.get("PULV_WHOLEPUL") == "1"
while "--wholepul" in sys.argv:
    sys.argv.remove("--wholepul")


MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM                                   # Nature single / double column (inches)
FIG = C.F1MM_OUT / "figures" / "paper"
INK, INK2, GRID = "#1a1a1a", "#555555", "#d9d9d9"
# thalamic structures (Okabe-Ito)
SUB = {"LGN": "#3D3D3D", "vPul": "#009E73", "dlPul": "#D55E00", "dmPul": "#CC79A7", "SC": "#56B4E9",
       "pulvinar": "#8C6D31", "pmPul": "#6A3D9A"}                     # pmPul = Guest's body spot (thal_cortex_pmpul.py)
# cortical categories
CAT = {"early": "#0072B2", "scene": "#E69F00", "body": "#882255", "face": "#44AA99", "word": "#999933",
       "parietal": "#888888"}
AREA = {"OPA": "#E69F00", "PPA": "#C17D00", "RSC": "#8F5D00", "EBA": "#882255", "V1": "#0072B2", "FFA": "#44AA99",
        "IPS": "#888888"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 6,
        "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
        "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
        "axes.titlepad": 3, "axes.titleweight": "normal"})


def label(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


# Significance on every result. Values plotted
# as dots are each subject's observed value minus its own permutation null (or a difference of such values), so the
# test is a one-sample t(7) against 0 over subjects; p values are FDR-corrected (Benjamini-Hochberg) across the tests
# shown in one panel.
def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); f = np.isfinite(p)
    if f.any():
        o = np.argsort(p[f]); n = f.sum()
        qq = p[f][o] * n / (np.arange(n) + 1)
        qq = np.minimum.accumulate(qq[::-1])[::-1]
        out = np.empty(n); out[o] = np.minimum(qq, 1); q[f] = out
    return q


def tq(vals, ref=0.0):
    """one-sample t-tests of each array in `vals` against `ref`, BH-FDR across them -> (t, p, q) arrays."""
    t, p = [], []
    for v in vals:
        v = np.asarray(v, float); v = v[np.isfinite(v)] - ref
        r = stats.ttest_1samp(v, 0) if v.size > 2 else (np.nan, np.nan)
        t.append(r[0]); p.append(r[1])
    t, p = np.array(t, float), np.array(p, float)
    return t, p, bh(p)


def mark(ax, xs, vals, y=None, ref=0.0, fs=4.6, color=None, dy=0.0, rotation=0, paired_to=None, ns=True):
    """FDR-corrected significance above each x: '***' / '**' / '*' / 'n.s.' (t(7) of `vals` vs `ref`, or of
    vals - paired_to). y = data height (default: just above the axis top). Returns q."""
    if paired_to is not None:
        vals = [np.asarray(a, float) - np.asarray(b, float) for a, b in zip(vals, paired_to)]
    t, p, q = tq(vals, ref)
    tr = ax.get_xaxis_transform() if y is None else ax.transData
    for x, qq in zip(xs, q):
        if np.isfinite(qq) and (ns or qq < 0.05):
            ax.text(x, (1.0 + dy) if y is None else y, stars(qq), transform=tr, ha="center", va="bottom", fontsize=fs,
                    color=color or (INK if qq < 0.05 else INK2), rotation=rotation, clip_on=False)
    return q


def dots(ax, x, v, color, width=0.18, ms=2.2, mean=True, ci=True, alpha=0.75, marker="o", seed=0, test=0.0):
    """Subject dots (jittered) + group mean and 95 % CI. test = the value the group is tested against (t(7); None =
    no test): the mean marker and its p are kept in ax._sigtests, so a figure can open the markers whose FDR-corrected
    p (across the panel's tests) is not < .05 (figures/fig1.py)."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    j = np.random.default_rng(seed).uniform(-width / 2, width / 2, v.size)
    ax.scatter(x + j, v, s=ms ** 2, color=color, alpha=alpha, linewidths=0, zorder=3, marker=marker)
    if mean and v.size:
        m = v.mean()
        e = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size) if (ci and v.size > 1) else 0
        eb = ax.errorbar(x + width * 0.9, m, yerr=e, fmt="o", ms=3.2, color=color, mec="white", mew=0.5,
                         elinewidth=0.8, capsize=0, zorder=4)
        if test is not None and v.size > 2:
            ax.__dict__.setdefault("_sigtests", []).append((eb[0], stats.ttest_1samp(v - test, 0).pvalue, color))


def legend_lines(fig, x, y, items, fs=5.5, dx=0.075):
    """a row of coloured line + name legend entries in figure coordinates; items = [(name, colour)]."""
    from matplotlib.lines import Line2D
    for i, (nm, col) in enumerate(items):
        xx = x + i * dx
        fig.add_artist(Line2D([xx, xx + 0.016], [y, y], color=col, lw=1.2, transform=fig.transFigure))
        fig.text(xx + 0.02, y, nm, fontsize=fs, va="center", color=col, fontweight="bold")


def paired(ax, x0, x1, a, b, color, lw=0.4, alpha=0.5):
    for u, v in zip(a, b):
        ax.plot([x0, x1], [u, v], color=color, lw=lw, alpha=alpha, zorder=2)


def zero(ax, y=0):
    ax.axhline(y, color=INK2, lw=0.5, zorder=1)


def flatimg(name, step=None):
    """A rendered flatmap (FIG/flat_png/{name}.png) as uint8 RGBA, averaged over step x step pixel blocks: the PNGs are
    ~10 000 px wide (more than any panel needs) and would cost 0.6 GB each as float images.
    step=None: chosen so every map ends up ~5000 px wide (300-dpi renders: 2; 150-dpi renders: 1)."""
    from PIL import Image
    with Image.open(FIG / ("flat_png_allcat" if ALLCAT else "flat_png") / f"{name}.png") as im:
        if step is None:
            step = max(1, int(round(im.width / 5000)))
        im = im.convert("RGBA")
        return np.asarray(im.reduce(step) if step > 1 else im)


