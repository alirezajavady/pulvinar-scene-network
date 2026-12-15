"""Cortical flat maps for the figures (pycortex; Linux or WSL).

    python lib/paper_flat.py [--force] [--allcat] [--dpi N] [--only prefix1,prefix2]

Input   {OUT}/figures/paper/flat_src/{name}.npz   data [327684] (NaN = not shown), vmin, vmax, cmap
Output  {OUT}/figures/paper/flat_png/{name}.png   the flat map alone (curvature underneath), with outlines of V1-V3,
        OPA, PPA, RSC and EBA from NSD's group probability maps (>= 0.5 of the 8 participants) and small labels.
        --allcat also outlines FBA, OFA and FFA (as in Figure 1 and Supplementary Figure 2) and writes to flat_png_allcat/.
The figure scripts in figures/ write the inputs (their 'prep' step) and assemble the figures, with colour bars.
Maps that already exist are skipped; --force draws them again.
"""
import sys, os, shutil, tempfile, time
from pathlib import Path
import numpy as np, nibabel as nib
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import cortex, flatmap_align as H
import config as C

LAB = C.FSAVG_DIR / "label"
ALIGN_DIR = str(Path(__file__).resolve().parent / "data" / "fsaverage_align")
SRC = C.F1MM_OUT / "figures" / "paper" / "flat_src"
OUT = C.F1MM_OUT / "figures" / "paper" / "flat_png"
FORCE = "--force" in sys.argv
# --dpi N (default 300). Saving at 300 dpi (~9900 px wide) made Windows kill the WSL VM on every attempt;
# 150 dpi (~5000 px) renders fine, and paper_style.flatimg scales both sizes to ~5000 px, so figures look the same.
DPI = int(sys.argv[sys.argv.index("--dpi") + 1]) if "--dpi" in sys.argv else 300
GROUPS = [("#7a7a7a", ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d"], False),
          ("#111111", ["OPA", "PPA", "RSC"], True), ("#882255", ["EBA"], True)]
# --allcat : also outline the
# paper's other body- and face-selective areas, FBA (FBA-1 + FBA-2, wine like EBA) and OFA, FFA (FFA-1 + FFA-2, green),
# each from the same group probability maps (>= 0.5); written to flat_png_allcat so the original PNGs stay.
UNION = {"FBA": ["FBA-1", "FBA-2"], "FFA": ["FFA-1", "FFA-2"]}
if "--allcat" in sys.argv:
    GROUPS = GROUPS[:2] + [("#882255", ["EBA", "FBA"], True), ("#117733", ["OFA", "FFA"], True)]
    OUT = OUT.parent / "flat_png_allcat"
# --only a,b: render only the flat_src maps whose names start with one of these prefixes
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None

todo = [p for p in sorted(SRC.glob("*.npz")) if (FORCE or not (OUT / f"{p.stem}.png").exists())
        and (ONLY is None or any(p.stem.startswith(o) for o in ONLY))]
if not todo:
    print("nothing to do"); sys.exit(0)
H.align_flat("fsaverage", ALIGN_DIR)
PTS, POLYS = cortex.db.get_surf("fsaverage", "flat", merge=True, nudge=True)
INPATCH = np.zeros(PTS.shape[0], bool); INPATCH[np.unique(POLYS)] = True
EDGES = np.vstack([POLYS[:, [0, 1]], POLYS[:, [1, 2]], POLYS[:, [2, 0]]])


def probmask(roi):
    if roi in UNION:
        ms = [probmask(r) for r in UNION[roi]]
        ms = [m for m in ms if m is not None]
        return np.logical_or.reduce(ms) if ms else None
    parts = []
    for h in ("lh", "rh"):
        p = LAB / f"{h}.probmap_{roi}.mgz"
        if not p.exists():
            return None
        parts.append(np.asarray(nib.load(str(p)).dataobj).reshape(-1))
    return np.concatenate(parts) >= 0.5


BD = []
for col, rois, named in GROUPS:
    for roi in rois:
        m = probmask(roi)
        if m is None or m.sum() < 20:
            continue
        BD.append((EDGES[m[EDGES[:, 0]] != m[EDGES[:, 1]]], col, roi if named else None, np.where(m & INPATCH)[0]))
V1 = np.zeros(PTS.shape[0], bool)
for r in ("V1v", "V1d"):
    m = probmask(r)
    if m is not None:
        V1 |= m


def overlay(ax):
    xy = PTS[:, :2].astype(float).copy()
    x0, x1, y0, y1 = ax.images[0].get_extent()
    fx0, fx1, fy0, fy1 = xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()
    xy[:, 0] = x0 + (xy[:, 0] - fx0) / (fx1 - fx0) * (x1 - x0)
    xy[:, 1] = y0 + (xy[:, 1] - fy0) / (fy1 - fy0) * (y1 - y0)
    for bd, *_ in BD:
        ax.add_collection(LineCollection(np.stack([xy[bd[:, 0]], xy[bd[:, 1]]], 1), colors="white", linewidths=7.0,
                                         alpha=.9, zorder=6))
    for bd, col, *_ in BD:
        ax.add_collection(LineCollection(np.stack([xy[bd[:, 0]], xy[bd[:, 1]]], 1), colors=col, linewidths=3.2, zorder=7))
    if ALLCAT:
        return place_labels(ax, xy)
    done = set()
    for bd, col, name, ix in BD:
        if name is None or ix.size < 50:
            continue
        for hemi_ix in (ix[ix < 163842], ix[ix >= 163842]):
            if hemi_ix.size < 30:
                continue
            p = xy[hemi_ix]; j = hemi_ix[np.argmin(((p - p.mean(0)) ** 2).sum(1))]
            ax.text(xy[j, 0], xy[j, 1], name, fontsize=40, fontweight="bold", ha="center", va="center", color=col,
                    zorder=8, path_effects=[pe.withStroke(linewidth=9, foreground="white")])
    ix = np.where(V1 & INPATCH)[0]
    for hemi_ix in (ix[ix < 163842], ix[ix >= 163842]):
        if hemi_ix.size:
            p = xy[hemi_ix]; j = hemi_ix[np.argmin(((p - p.mean(0)) ** 2).sum(1))]
            ax.text(xy[j, 0], xy[j, 1], "V1", fontsize=40, fontweight="bold", ha="center", va="center", color="#555555",
                    zorder=8, path_effects=[pe.withStroke(linewidth=9, foreground="white")])


def place_labels(ax, xy):
    """--allcat: the face and body areas sit close together (EBA/OFA, FFA/FBA overlap), so each label is placed at the
    vertex of its area (nearest the centre first) whose text box overlaps no label placed before it (V1 first, then the
    areas in GROUPS order); if no vertex is free, at the vertex with the least overlap."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = []
    kw = dict(fontsize=40, fontweight="bold", ha="center", va="center", zorder=8,
              path_effects=[pe.withStroke(linewidth=9, foreground="white")])
    items = [("V1", "#555555", np.where(V1 & INPATCH)[0])] + \
            [(name, col, ix) for _, col, name, ix in BD if name is not None and ix.size >= 50]
    for name, col, ix in items:
        t = ax.text(0, 0, name, **kw)                                     # size of this label on screen
        b0 = t.get_window_extent(rend); t.remove()
        w, h = b0.width * 1.15 + 18, b0.height * 1.15 + 18                # + margin for the white stroke
        for hemi_ix in (ix[ix < 163842], ix[ix >= 163842]):
            if hemi_ix.size < 30:
                continue
            p = xy[hemi_ix]
            order = hemi_ix[np.argsort(((p - p.mean(0)) ** 2).sum(1))]
            cand = order[:: max(1, order.size // 200)]
            d = ax.transData.transform(xy[cand])
            ov = np.zeros(len(cand))
            for b in boxes:
                ov += (np.clip(np.minimum(d[:, 0] + w / 2, b.x1) - np.maximum(d[:, 0] - w / 2, b.x0), 0, None) *
                       np.clip(np.minimum(d[:, 1] + h / 2, b.y1) - np.maximum(d[:, 1] - h / 2, b.y0), 0, None))
            k = int(np.flatnonzero(ov == 0)[0]) if (ov == 0).any() else int(np.argmin(ov))
            j = cand[k]
            ax.text(xy[j, 0], xy[j, 1], name, color=col, **kw)
            boxes.append(Bbox.from_bounds(d[k, 0] - w / 2, d[k, 1] - h / 2, w, h))


ALLCAT = "--allcat" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
for p in todo:
    with np.load(str(p), allow_pickle=True) as z:
        if "rgb" in z.files:                                     # categorical maps: rgb [3, V] uint8, alpha [V]
            rgb, alpha = z["rgb"], z["alpha"].astype(np.float32)
        else:
            rgb = None
            d, vmin, vmax, cmap = z["data"].astype(np.float32), float(z["vmin"]), float(z["vmax"]), str(z["cmap"])
    if rgb is not None:
        vx = cortex.VertexRGB(rgb[0], rgb[1], rgb[2], "fsaverage", alpha=alpha)
    else:
        vx = cortex.Vertex(d, "fsaverage", cmap=cmap, vmin=vmin, vmax=vmax)
    fig = cortex.quickflat.make_figure(vx, with_colorbar=False, with_curvature=True, with_rois=False, with_labels=False,
                                       height=1400)
    ax = fig.axes[0]
    overlay(ax)
    ax.axis("off")
    tmp = os.path.join(tempfile.gettempdir(), "pcx_paper_%d.png" % os.getpid())
    fig.savefig(tmp, dpi=DPI, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    plt.close(fig)
    for attempt in range(4):
        try:
            shutil.move(tmp, str(OUT / f"{p.stem}.png")); break
        except OSError:
            time.sleep(2)
    print(f"  {p.stem} written", flush=True)
