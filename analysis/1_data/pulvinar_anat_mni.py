"""The anatomical pulvinar in MNI space and the participants' mean T1, for the thalamus figures.

    python analysis/1_data/pulvinar_anat_mni.py

Each participant's FreeSurfer thalamic nuclei (fs_nuclei_map.py) are moved to MNI with NSD's anat0pt8-to-MNI transform
(nearest neighbour). The group anatomical pulvinar is kept where at least 3 of 8 participants have a pulvinar nucleus
(PuA, PuI, PuL, PuM). Check: the same route applied to NSD's 0.8-mm thalamus regions reproduces Guest et al.'s MNI
thalamus atlas.
Output  {OUT}/pulvinar_anat/{subj}_fs_nuclei_mni.nii.gz, group_fs_nuclei_mni.nii.gz, coverage.csv
(The participants' mean T1 in MNI, the background of the figures, is made by lib/paper_mni.py when first needed.)
"""
import csv
import numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
import paper_style as P

OUT = C.F1MM_OUT / "pulvinar_anat"
FIG = C.F1MM_OUT / "figures" / "pulvinar_anat"
SUBS = [f"subj0{i}" for i in range(1, 9)]
CLS = {1: "PuA", 2: "PuI", 3: "PuL", 4: "PuM", 5: "LGN (FS)", 6: "LP", 7: "other thalamus"}
FS2CLS = {20: 1, 21: 2, 22: 3, 23: 4, 9: 5, 10: 6}                     # FreeSurfer code % 100 -> class; rest -> 7
FILL = {1: "#E3C9A0", 2: "#F3E39A", 3: "#B9D3EA", 4: "#D7C3E6", 5: "#CFCFCF", 6: "#C9E3C3", 7: "#EFEFEF"}
NSD = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul"}
YS = [-19, -22, -25, -28, -31, -34]                                    # coronal slices (MNI y, mm); pulvinar -36..-17
XR, ZR = (-27, 27), (-11, 21)                                         # display window (mm)


def anat_lookup(subj):
    """MNI voxel (Guest's LPI order) -> 0-based anat0pt8 coordinate, NaN where undefined."""
    T = np.asarray(nib.load(str(C.transforms_dir(subj) / "anat0pt8-to-MNI.nii.gz")).dataobj, np.float32)[::-1]
    T = T - 1.0
    T[~np.all(np.isfinite(T) & (T >= 0), axis=-1)] = np.nan
    return T


def sample_nearest(T, src_img, ref_affine, sel):
    """labels of `src_img` at the anat0pt8 points T[sel] (anat voxel -> world with ref_affine -> src voxel, nearest)."""
    a = T[sel]
    good = np.all(np.isfinite(a), 1)
    out = np.zeros(len(a), int)
    w = nib.affines.apply_affine(ref_affine, a[good])
    v = np.round(nib.affines.apply_affine(np.linalg.inv(src_img.affine), w)).astype(int)
    S = np.asarray(src_img.dataobj)
    ok = np.all((v >= 0) & (v < np.array(S.shape[:3])), 1)
    vals = np.zeros(len(v), int)
    vals[ok] = S[v[ok, 0], v[ok, 1], v[ok, 2]]
    out[np.flatnonzero(good)] = vals
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    g0 = nib.load(str(C.GUEST / "subj01" / "mni" / "thalamus.nii.gz"))
    aff, shp = g0.affine, g0.shape
    ijk = lambda x, y, z: np.round(nib.affines.apply_affine(np.linalg.inv(aff), [x, y, z])).astype(int)
    lo, hi = ijk(-32, -44, -16), ijk(32, -12, 22)                     # region that holds the posterior thalamus
    sel = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
    stack, agree = [], []
    for subj in SUBS:
        T = anat_lookup(subj)
        sub = np.zeros(shp[:3], bool); sub[sel] = True
        an = nib.load(str(C.NSD / "nsddata" / "ppdata" / subj / "anat" / "roi" / "thalamus.nii.gz"))
        fs = nib.load(str(C.F1MM_OUT / "thal_nuclei" / subj / "ThalamicNuclei.FSvoxelSpace.mgz"))
        # check: NSD anat thalamus ROI via this route vs Guest's MNI atlas
        rep = np.zeros(shp, int); rep[sub] = sample_nearest(T, an, an.affine, sub)
        G = np.asarray(nib.load(str(C.GUEST / subj / "mni" / "thalamus.nii.gz")).dataobj).astype(int)
        m = (rep > 0) | (G > 0)
        agree.append(float(np.mean(rep[m] == G[m])))
        code = np.zeros(shp, int); code[sub] = sample_nearest(T, fs, an.affine, sub)
        cls = np.zeros(shp, np.int16)
        k = code > 0
        cls[k] = 7
        for c, j in FS2CLS.items():
            cls[k & (code % 100 == c)] = j
        nib.save(nib.Nifti1Image(cls, aff, g0.header), str(OUT / f"{subj}_fs_nuclei_mni.nii.gz"))
        stack.append(cls[sel])
        print(f"{subj}: NSD anat thalamus via this route = Guest's MNI atlas at {agree[-1]:.1%} of labelled voxels; "
              f"FS pulvinar voxels in MNI {int(np.isin(cls, [1, 2, 3, 4]).sum())}", flush=True)
    S = np.stack(stack)                                                 # [8, crop]
    pul = (np.isin(S, [1, 2, 3, 4])).sum(0) >= 3                        # Guest's >= 3/8 rule
    counts = np.stack([(S == j).sum(0) for j in range(1, 8)])
    maj = counts.argmax(0) + 1
    grp = np.zeros(shp, np.int16)
    gc = np.where(pul, np.where(np.isin(maj, [1, 2, 3, 4]), maj,
                                np.argmax(counts[:4], 0) + 1), np.where(counts.max(0) >= 3, maj, 0))
    grp[sel] = gc
    nib.save(nib.Nifti1Image(grp, aff, g0.header), str(OUT / "group_fs_nuclei_mni.nii.gz"))
    return grp, aff, agree


def nsd_majority(aff):
    A = np.stack([np.asarray(nib.load(str(C.GUEST / s / "mni" / "thalamus.nii.gz")).dataobj).astype(int) for s in SUBS])
    cnt = np.stack([(A == k).sum(0) for k in range(1, 6)])
    lab = cnt.argmax(0) + 1
    lab[cnt.max(0) < 4] = 0                                           # majority = at least 4 of 8 subjects
    return lab


def coverage(grp, nsd):
    rows = []
    pul = np.isin(grp, [1, 2, 3, 4])
    for j in (1, 2, 3, 4, None):
        m = pul if j is None else grp == j
        rows.append(dict(nucleus="pulvinar (all)" if j is None else CLS[j], voxels=int(m.sum()),
                         in_any_nsd_label=float(np.mean(nsd[m] > 0)),
                         **{f"in_{n}": float(np.mean(nsd[m] == k)) for k, n in NSD.items()}))
    with open(OUT / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"  {r['nucleus']:15s} {r['voxels']:5d} voxels, inside an NSD label {r['in_any_nsd_label']:.0%}  "
              + "  ".join(f"{n} {r['in_' + n]:.0%}" for n in NSD.values()))
    return rows


def figure(grp, nsd, aff, cov):
    P.style()
    T1 = np.mean([np.asarray(nib.load(str(C.NSD / "nsddata" / "ppdata" / s / "anat" / "T1_to_MNI.nii.gz")).dataobj,
                             np.float32) for s in SUBS], 0)
    inv = np.linalg.inv(aff)
    xi = [int(round(inv[0, 0] * x + inv[0, 3])) for x in XR]
    zi = [int(round(inv[2, 2] * z + inv[2, 3])) for z in ZR]
    peaks = list(csv.DictReader(open(C.F1MM_OUT / "guest_peaks" / "guest_peak_voxels.csv")))
    fig, axs = plt.subplots(2, len(YS), figsize=(183 * P.MM, 66 * P.MM))
    ext = (XR[0] - 0.5, XR[1] + 0.5, ZR[0] - 0.5, ZR[1] + 0.5)
    t1lim = np.percentile(T1[xi[0]:xi[1] + 1, :, zi[0]:zi[1] + 1], [2, 99.5])
    pul = np.isin(grp, [1, 2, 3, 4])
    for c, y in enumerate(YS):
        yi = int(round(inv[1, 1] * y + inv[1, 3]))
        cut = lambda v: v[xi[0]:xi[1] + 1, yi, zi[0]:zi[1] + 1].T
        for row in range(2):
            ax = axs[row, c]
            ax.imshow(cut(T1), origin="lower", cmap="gray", vmin=t1lim[0], vmax=t1lim[1], extent=ext,
                      interpolation="nearest")
            if row == 0:                                                # anatomical nuclei
                g = cut(grp).astype(float)
                rgb = np.zeros(g.shape + (4,))
                for j, col in FILL.items():
                    if j == 7:
                        continue
                    rgb[g == j] = matplotlib.colors.to_rgba(col, 0.9)
                ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
            else:                                                       # labelled vs unlabelled pulvinar
                p = cut(pul); n = cut(nsd) > 0
                rgb = np.zeros(p.shape + (4,))
                rgb[p & n] = matplotlib.colors.to_rgba("#BDBDBD", 0.9)
                rgb[p & ~n] = matplotlib.colors.to_rgba("#F2B134", 0.95)
                ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
            xs = np.arange(XR[0], XR[1] + 1); zs = np.arange(ZR[0], ZR[1] + 1)
            for k, nm in NSD.items():
                m = (cut(nsd) == k).astype(float)
                if m.any():
                    ax.contour(xs, zs, m, [0.5], colors=[P.SUB[nm]], linewidths=0.7)
            if row == 1:
                for r in peaks:
                    if abs(float(r["mni_y"]) - y) <= 1.5:
                        body = r["model"] == "body"
                        ax.scatter(float(r["mni_x"]), float(r["mni_z"]), s=9 if body else 8,
                                   marker="s" if body else "o", facecolor="black" if body else "white",
                                   edgecolor="black", linewidth=0.5, zorder=5)
            ax.set_xlim(XR); ax.set_ylim(ZR)
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if row == 0:
                ax.set_title(f"y = {y} mm", fontsize=5.8, color=P.INK2, pad=2)
            if c == 0:
                ax.text(0.03, 0.03, "L", transform=ax.transAxes, color=P.INK, fontsize=5)
                ax.text(0.97, 0.03, "R", transform=ax.transAxes, color=P.INK, fontsize=5, ha="right")
    P.label(axs[0, 0], "a", x=-0.08); P.label(axs[1, 0], "b", x=-0.08)
    axs[0, 0].text(-0.02, 0.5, "anatomical pulvinar\n(FreeSurfer nuclei)", transform=axs[0, 0].transAxes,
                   rotation=90, ha="right", va="center", fontsize=5.5)
    axs[1, 0].text(-0.02, 0.5, "inside / outside\nNSD's labels", transform=axs[1, 0].transAxes, rotation=90,
                   ha="right", va="center", fontsize=5.5)
    cv = {r["nucleus"]: r["in_any_nsd_label"] for r in cov}
    h1 = [matplotlib.patches.Patch(facecolor=FILL[j], edgecolor="none",
                                   label=f"{CLS[j]}" + (f" ({cv[CLS[j]]:.0%} labelled)" if CLS[j] in cv else ""))
          for j in (4, 2, 3, 1, 5, 6)]
    h2 = [matplotlib.patches.Patch(facecolor="#BDBDBD", label="pulvinar inside an NSD label"),
          matplotlib.patches.Patch(facecolor="#F2B134", label="pulvinar outside every NSD label"),
          plt.Line2D([], [], marker="s", ls="", mfc="black", mec="black", ms=3, label="Guest body peak"),
          plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=3, label="Guest contrast peak")]
    h3 = [plt.Line2D([], [], color=P.SUB[n], lw=1, label=f"NSD {n}") for n in NSD.values()]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=6, frameon=False, fontsize=5)
    fig.legend(handles=h2 + h3, loc="lower left", bbox_to_anchor=(0.02, 0.05), ncol=8, frameon=False, fontsize=5)
    fig.text(0.5, 0.995, "Group of 8 subjects in MNI (mean T1). Fill = FreeSurfer nuclei where >= 3/8 subjects have pulvinar "
             "(Guest's rule); outlines = NSD subdivisions (majority of 8). Peaks shown on the slice within 1.5 mm.",
             ha="center", va="top", fontsize=5.2, color=P.INK2)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.90, bottom=0.15, wspace=0.03, hspace=0.04)
    FIG.mkdir(parents=True, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"pulvinar_anat_mni.{e}", dpi=600)
    plt.close(fig)


def main():
    grp, aff, agree = build()
    nsd = nsd_majority(aff)
    print(f"route check: mean agreement {np.mean(agree):.1%} (min {np.min(agree):.1%})")
    cov = coverage(grp, nsd)
    figure(grp, nsd, aff, cov)
    print("->", FIG / "pulvinar_anat_mni.png")


if __name__ == "__main__":
    main()
