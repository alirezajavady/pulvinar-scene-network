"""MNI slice helpers for the thalamus figures (Figures 2 and 3 and their supplementary figures).

Coronal slices at y = -25, -28, -31 and -34 mm in a fixed window around the thalamus (both hemispheres; left = left),
on the mean T1 of the 8 participants. Outlines of LGN, vPul, dlPul and dmPul = the region most participants' warped
NSD labels give each voxel (thal_mni_maps.atlas_majority). Maps are shown inside the anatomical pulvinar (FreeSurfer
nuclei in at least 3 of 8 participants; analysis/1_data/pulvinar_anat_mni.py), the LGN and NSD's regions.
locator() draws the side view that shows where the slices lie; sig_outline() the significance outline.
"""
import numpy as np, nibabel as nib
from matplotlib.colors import ListedColormap
import paper_style as P
import thal_mni_maps as TM

NAMES = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul", 5: "SC"}
SILHOUETTE = "#e6e6e6"
ANAT = P.ANAT
ANAT_DIR = P.C.F1MM_OUT / "pulvinar_anat"
YS_ANAT, XR_ANAT, YR_ANAT, ZR_ANAT = [-25, -28, -31, -34], (-27, 27), (-40, -16), (-11, 21)
SUBS8 = [f"subj0{i}" for i in range(1, 9)]
PUL_LINE = "#5E3C99"
# significant voxels (sig_outline): a yellow line on a dark edge (a black line would be confused
# with the LGN's dark outline). Yellow is used by no subdivision outline and stands out on both ends of RdBu_r.
SIG_COLOR, SIG_EDGE, SIG_LW, SIG_EDGE_LW = "#FFD400", "#1a1a1a", 0.5, 1.0


def _mean_t1():
    f = ANAT_DIR / "mean_T1_mni.nii.gz"
    if not f.exists():
        ims = [nib.load(str(P.C.NSD / "nsddata" / "ppdata" / s / "anat" / "T1_to_MNI.nii.gz")) for s in SUBS8]
        m = np.mean([np.asarray(i.dataobj, np.float32) for i in ims], 0)
        ANAT_DIR.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(m, ims[0].affine), str(f))
    return nib.load(str(f))


def _setup_anat(show):
    t1 = _mean_t1()
    aff = t1.affine
    inv = np.linalg.inv(aff)
    idx = lambda a_, v: int(round(inv[a_, a_] * v + inv[a_, 3]))
    lo = np.array([idx(0, XR_ANAT[0]), idx(1, YR_ANAT[0]), idx(2, ZR_ANAT[0])])
    hi = np.array([idx(0, XR_ANAT[1]), idx(1, YR_ANAT[1]), idx(2, ZR_ANAT[1])])
    shp = tuple(hi - lo + 1)
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    lab = TM.atlas_majority(lo, shp)
    lab[~np.isin(lab, show)] = 0
    fs = np.asarray(nib.load(str(ANAT_DIR / "group_fs_nuclei_mni.nii.gz")).dataobj)[crop]
    pul, lgn = np.isin(fs, [1, 2, 3, 4]), fs == 5
    T1 = np.asarray(t1.dataobj, np.float32)[crop]
    ys = np.array([idx(1, y) - lo[1] for y in YS_ANAT])
    world = lambda a_, i: int(round(aff[a_, a_] * (i + lo[a_]) + aff[a_, 3]))
    return dict(crop=crop, lab=lab, ys=ys, world=world, aff=aff, lo=lo, xcols=np.arange(shp[0]), x=slice(None),
                z=slice(None), t1=T1, t1lim=np.percentile(T1, [2, 99.5]), pul=pul, inside=pul | lgn | (lab > 0))


def inside(S):
    """voxels whose values are shown: the NSD labels, or (anat mode) also the anatomical pulvinar and FreeSurfer's LGN."""
    return S["inside"] if "inside" in S else S["lab"] > 0


def setup(ns=4, show=(1, 2, 3, 4), focus=(2, 3, 4), lo_frac=0.12, hi_frac=0.88):
    """-> dict with the brick crop, majority labels, slice indices (coronal, through the `focus` labels) and the
    display window. `show` = labels whose voxels carry data."""
    if ANAT:
        return _setup_anat(show)
    with np.load(P.C.F1MM_OUT / "warp" / "subj01_box_to_mni_meta.npz", allow_pickle=True) as m:
        lo, hi, aff = m["brick_lo"], m["brick_hi"], m["mni_affine"]
    shp = tuple(hi - lo + 1)
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    lab = TM.atlas_majority(lo, shp)
    lab[~np.isin(lab, show)] = 0
    ii = np.argwhere(lab > 0)
    jj = np.argwhere(np.isin(lab, focus))
    cy = np.unique(jj[:, 1])
    ys = cy[np.linspace(lo_frac * (len(cy) - 1), hi_frac * (len(cy) - 1), ns).round().astype(int)]
    world = lambda a_, i: int(round(aff[a_, a_] * (i + lo[a_]) + aff[a_, 3]))
    wx = np.array([world(0, i) for i in ii[:, 0]])
    xl, xr = ii[wx < 0, 0], ii[wx > 0, 0]
    xcols = np.r_[np.arange(xl.min() - 1, xl.max() + 2), -1, -1, np.arange(xr.min() - 1, xr.max() + 2)]
    return dict(crop=crop, lab=lab, ys=ys, world=world, aff=aff, lo=lo, xcols=xcols,
                x=slice(ii[:, 0].min() - 2, ii[:, 0].max() + 3), z=slice(ii[:, 2].min() - 2, ii[:, 2].max() + 3))


def _cols(a, S):
    """Left and right thalamus side by side (midline gap removed); -1 = a 2-voxel blank gap."""
    out = a[S["xcols"].clip(0)].astype(float)
    out[S["xcols"] < 0] = np.nan if np.issubdtype(out.dtype, np.floating) else 0
    return out


def load(path, S):
    """A full-size MNI NIfTI -> cropped array, NaN outside the shown labels. With paper_style.WHOLEPUL, the
    '..._group_wholepul.nii.gz' version of a '..._group.nii.gz' map is read when it exists."""
    from pathlib import Path
    path = Path(path)
    if P.WHOLEPUL and path.name.endswith("_group.nii.gz"):
        alt = path.with_name(path.name.replace("_group.nii.gz", "_group_wholepul.nii.gz"))
        if alt.exists():
            path = alt
    v = np.asarray(nib.load(str(path)).dataobj, np.float32)[S["crop"]]
    v[~inside(S)] = np.nan
    return v


def mask(v, S):
    v = np.array(v, np.float32, copy=True)
    v[~inside(S)] = np.nan
    return v


def coronal(ax, vol, S, c, cmap, vmin, vmax, title=True, outline_lw=0.6, lr=False, pul_outline=True):
    """Coronal slice c (index into S['ys']) with silhouette, data and subdivision outlines. pul_outline=False leaves out
    the dashed anatomical-pulvinar outline of anat mode (the paper figures)."""
    y = S["ys"][c]
    sl, lb = _cols(vol[:, y, S["z"]], S), np.nan_to_num(_cols(S["lab"][:, y, S["z"]], S)).astype(int)
    if ANAT:
        ax.imshow(S["t1"][:, y, :].T, origin="lower", cmap="gray", vmin=S["t1lim"][0], vmax=S["t1lim"][1],
                  interpolation="nearest")
    ax.imshow(np.where(lb > 0, 0.0, np.nan).T, origin="lower", cmap=ListedColormap([SILHOUETTE]),
              interpolation="nearest")
    im = ax.imshow(sl.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for k, nm in NAMES.items():
        m = (lb == k).T.astype(float)
        if m.any():
            ax.contour(m, [0.5], colors=[P.SUB[nm]], linewidths=outline_lw)
    if ANAT and pul_outline:
        pm = S["pul"][:, y, :].T.astype(float)
        if pm.any():
            ax.contour(pm, [0.5], colors=[PUL_LINE], linewidths=outline_lw * 0.9, linestyles=[(0, (2, 1))])
    if title:
        ax.set_title(f"y = {S['world'](1, y)} mm", fontsize=5.5, color=P.INK2, pad=1.5)
    if lr:
        lc = P.INK if ANAT else P.INK2
        ax.text(0.02, 0.02, "L", transform=ax.transAxes, fontsize=5, color=lc)
        ax.text(0.98, 0.02, "R", transform=ax.transAxes, fontsize=5, color=lc, ha="right")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    return im


def sig_outline(ax, mask, S, c, color=SIG_COLOR, lw=SIG_LW, halo=SIG_EDGE, halo_lw=SIG_EDGE_LW):
    """outline (on coronal slice c) of the voxels where the boolean cropped volume `mask` is True: a yellow line on a
    dark edge. The masks
    are FDR-significant voxels (fdr_maps.py)."""
    y = S["ys"][c]
    m = np.nan_to_num(_cols(mask[:, y, S["z"]].astype(float), S)).T
    if m.any():
        if halo:
            ax.contour(m, [0.5], colors=[halo], linewidths=halo_lw)
        ax.contour(m, [0.5], colors=[color], linewidths=lw)


def sig_line(xdata=(), ydata=(), **kw):
    """a line drawn like sig_outline, for legends (pass transform= etc. through **kw)."""
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    return Line2D(list(xdata), list(ydata), color=SIG_COLOR, lw=SIG_LW,
                  path_effects=[pe.Stroke(linewidth=SIG_EDGE_LW, foreground=SIG_EDGE), pe.Normal()], **kw)


def locator(ax, S, y_range=(-44, -12), x_bg=-16, x_proj=(-34, -1), outline_lw=0.6, fs=4.8, title="side view (left)",
            key=True):
    """Sagittal slice locator (after the anatomy panels of Guest et al.): where the coronal slices of S
    are. Background = the 8-participant mean T1 at x = x_bg over anat mode's z window, anterior on the left. Outlines =
    each left-hemisphere structure (x within x_proj) projected onto the sagittal plane, because no single sagittal slice
    holds both the LGN (x ~ -21 to -26 mm) and dmPul (x > -15 mm): the NSD subdivisions shown in S (majority of 8, solid)
    and the anatomical pulvinar (FreeSurfer, >= 3 of 8, dashed; with key=True a small key below says so). One line per
    coronal slice (S['ys']), labelled with its MNI y below the slice in two alternating rows so that lines 3 mm apart do
    not crowd. With the axes as tall as the coronal panels' and as wide as y_range in voxels, the scale is theirs."""
    t1 = _mean_t1()
    inv = np.linalg.inv(t1.affine)
    idx = lambda a_, v: int(round(inv[a_, a_] * v + inv[a_, 3]))
    (x0, x1), (y0, y1), (z0, z1) = [sorted((idx(a_, r[0]), idx(a_, r[1])))
                                    for a_, r in ((0, x_proj), (1, y_range), (2, ZR_ANAT))]
    crop = (slice(x0, x1 + 1), slice(y0, y1 + 1), slice(z0, z1 + 1))
    sl = np.asarray(t1.dataobj[idx(0, x_bg), y0:y1 + 1, z0:z1 + 1], np.float32)     # [y, z], y increasing
    lab = TM.atlas_majority(np.array([x0, y0, z0]), (x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1))
    pul = np.isin(np.asarray(nib.load(str(ANAT_DIR / "group_fs_nuclei_mni.nii.gz")).dataobj)[crop], [1, 2, 3, 4])
    ny, nz = sl.shape
    view = lambda m: m[::-1].T                                       # [y, z] -> image rows z, columns y1 - y (anterior left)
    ax.imshow(view(sl), origin="lower", cmap="gray", vmin=S["t1lim"][0], vmax=S["t1lim"][1], interpolation="nearest")
    for k in sorted(set(np.unique(S["lab"])) - {0}):
        m = (lab == k).any(0)
        if m.any():
            ax.contour(view(m).astype(float), [0.5], colors=[P.SUB[NAMES[k]]], linewidths=outline_lw)
    ax.contour(view(pul.any(0)).astype(float), [0.5], colors=[PUL_LINE], linewidths=outline_lw * 0.9,
               linestyles=[(0, (2, 1))])
    row = fs / 72 * 25.4 / (ax.get_position(original=True).width * ax.figure.get_figwidth() * 25.4 / ny) + 0.4   # one text row, vox
    for i, yv in enumerate(S["world"](1, y) for y in S["ys"]):
        j = y1 - idx(1, yv)
        lo = -0.5 - 0.8 - (i % 2) * row                              # bottom of the line = top of its label
        ax.plot([j, j], [lo, nz - 0.5], color="white", lw=1.0, clip_on=False, zorder=5, solid_capstyle="butt")
        ax.plot([j, j], [lo, nz - 0.5], color=P.INK, lw=0.45, clip_on=False, zorder=6, solid_capstyle="butt")
        ax.text(j, lo - 0.2, f"{yv}", ha="center", va="top", fontsize=fs, color=P.INK, clip_on=False)
    depth = 0.8 + 2 * row + 0.2
    if key:                                                         # the dashed outline appears only here
        yk = -0.5 - depth - 0.9 * row
        ax.plot([0, 2.6], [yk, yk], color=PUL_LINE, lw=outline_lw * 0.9, ls=(0, (2, 1)), clip_on=False)
        wide = ax.get_position(original=True).width * ax.figure.get_figwidth() * 25.4 >= 19       # mm: room for one line?
        ax.text(3.3, yk + 0.55 * row, "anatomical pulvinar" if wide else "anatomical\npulvinar", fontsize=fs,
                color=P.INK2, va="top", ha="left", clip_on=False, linespacing=1.0)
        depth += (1.6 if wide else 2.6) * row
    ax.set_xlim(-0.5, ny - 0.5); ax.set_ylim(-0.5, nz - 0.5)        # the lines must not widen the limits
    ax.text(0.02, 0.02, "ant.", transform=ax.transAxes, fontsize=fs, color=P.INK)
    ax.text(0.98, 0.02, "post.", transform=ax.transAxes, fontsize=fs, color=P.INK, ha="right")
    if title:
        ax.set_title(title, fontsize=5.5, color=P.INK2, pad=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    return depth
