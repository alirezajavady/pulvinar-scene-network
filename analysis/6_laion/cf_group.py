"""LAION-fMRI: group step of the connective fields (imported by laion_cf_sets_group.py).

    python analysis/6_laion/cf_group.py laion --tag _p1000      the same for the run on all images

make(): per nucleus (the participant's own FreeSurfer LGN, PuA, PuI, PuL, PuM) and category, each participant's share
of voxels won and its chance (mean share over the participant's shifts); one-sample t of share minus chance across
participants, two-sided, BH-FDR over the 20 tests; n/N = participants significant against their own null. Group maps =
each participant's MNI maps averaged where a majority has a value.
"""
import argparse, csv
import numpy as np, nibabel as nib, pandas as pd
from scipy import stats
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
from laion_common import bh                                    # Benjamini-Hochberg FDR

C4 = ["early", "scene", "body", "face"]
TCLS = ["LGN", "PuA", "PuI", "PuL", "PuM"]


def dataset(ds="laion"):
    import laion_cf as M, laion_prep as LF
    return dict(M=M, subs=["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"], figd=M.FIGD, cfd=M.cfd,
                t1=lambda s: LF.OUT / f"{s}_moved_nat2mni.nii.gz", label="LAION-fMRI")


def region_table(D, tag):
    per = pd.concat([pd.read_csv(D["figd"] / f"{s}_cf_regions{tag}.csv").assign(subject=s) for s in D["subs"]])
    rows = []
    for (kind, reg, cat), g in per.groupby(["kind", "region", "category"], sort=False):
        d = (g["share"] - g["chance"]).to_numpy()
        dr = (g["r"] - g["r_null"]).to_numpy()
        t, p = stats.ttest_1samp(d, 0.0)
        tr, pr = stats.ttest_1samp(dr, 0.0)
        rows.append(dict(kind=kind, region=reg, category=cat, n_sub=len(g), n_vox=int(round(g["n_vox"].mean())),
                         share=g["share"].mean(), chance=g["chance"].mean(), diff=d.mean(), t=t, p=p,
                         n_sig=int((g["p_share"] < 0.05).sum()), r=g["r"].mean(), r_null=g["r_null"].mean(), t_r=tr,
                         p_r=pr, n_sig_r=int((g["p_r"] < 0.05).sum()),
                         shares=";".join(f"{v:.4f}" for v in g["share"]), subjects=";".join(g["subject"])))
    T = pd.DataFrame(rows)
    for kind in ("FreeSurfer", "atlas"):
        m = T.kind == kind
        T.loc[m, "pfdr_share"] = bh(T.loc[m, "p"])
        T.loc[m, "pfdr_r"] = bh(T.loc[m, "p_r"])
    return T, per


def group_maps(D, tag):
    Z = [np.load(D["cfd"](tag) / f"{s}_mni.npz") for s in D["subs"]]
    lo, shp = Z[0]["lo"], Z[0]["shp"]
    assert all(np.array_equal(z["lo"], lo) and np.array_equal(z["shp"], shp) for z in Z)
    N = len(Z)
    need = N // 2 + 1
    out = dict(lo=lo, shp=shp)
    for key in [f"{k}_{c}" for k in ("share", "chance", "r") for c in C4]:
        st = np.stack([z[key] for z in Z])
        cnt = np.isfinite(st).sum(0)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(st, 0)
        out[key] = np.where(cnt >= need, m, np.nan).astype(np.float32)
    fs = np.stack([z["fs"] for z in Z]).astype(int)                      # [N, brick], 0 = none
    votes = np.stack([(fs == k).sum(0) for k in range(1, len(TCLS) + 1)])
    out["fs"] = np.where((fs > 0).sum(0) >= need, votes.argmax(0) + 1, 0).astype(np.int8)
    out["n_cover"] = np.isfinite(np.stack([z["share_early"] for z in Z])).sum(0).astype(np.int8)
    return out, need


def group_t1(D, path, lo, shp):
    crop = tuple(slice(int(a), int(a) + int(n)) for a, n in zip(lo, shp))
    acc = None
    for s in D["subs"]:
        im = nib.load(str(D["t1"](s)))
        v = np.asarray(im.dataobj, np.float32)
        v = v / np.percentile(v[crop][v[crop] > 0], 99)                   # equalise scanner intensity scales
        acc = v if acc is None else acc + v
        aff = im.affine
    nib.save(nib.Nifti1Image(acc / len(D["subs"]), aff), str(path))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="laion", choices=["laion"])
    ap.add_argument("--tag", default="_p1000")
    a = ap.parse_args()
    make(dataset(a.dataset), a.tag)


def make(D, tag, title=None, t1=None, show=True):
    """Group table, maps and figure for the participants D['subs']: per-participant CSVs in D['figd'], MNI maps in
    D['cfd'](tag); outputs go to the same two folders. laion_cf_sets_group.py calls this once per image set, with D
    pointing at that set's folders, its own title and the group T1 of the all-image run (t1)."""
    T, per = region_table(D, tag)
    D["figd"].mkdir(parents=True, exist_ok=True)
    T.to_csv(D["figd"] / f"group_cf_regions{tag}.csv", index=False, float_format="%.6g")
    mp, need = group_maps(D, tag)
    cfd = D["cfd"](tag)
    np.savez_compressed(cfd / "group_mni.npz", **mp)
    t1 = t1 or group_t1(D, cfd / "group_T1_mni.nii.gz", mp["lo"], mp["shp"])
    N = len(D["subs"])
    nperm = int(np.load(cfd / D["subs"][0] / "targets.npz")["nperm"])
    fsT = T[T.kind == "FreeSurfer"]
    dots = {(r.region, r.category): [float(v) for v in r.shares.split(";")] for r in fsT.itertuples()}
    nsig = {(r.region, r.category): f"{r.n_sig}/{N}" for r in fsT.itertuples()}
    # the figure fills a bar for 'above chance (p < .05, FDR)': a significant shortfall stays open (two-sided p kept in the CSV)
    rows = [dict(kind=r.kind, region=r.region, n_vox=r.n_vox, category=r.category, share=r.share, chance=r.chance,
                 pfdr_share=r.pfdr_share if r.diff > 0 else 1.0) for r in T.itertuples()]
    figin = cfd / "group_cf_regions_figinput.csv"                       # the columns the figure reads
    with open(figin, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import laion_cf_fig
    title = title or (f"{D['label']}, {N} participants: winning cortical category per voxel of the pulvinar and LGN "
                      f"(group mean of share won minus chance; >= {need} of {N} participants per voxel)")
    laion_cf_fig.main("group", cfd=cfd, figd=D["figd"], t1_path=t1, label=D["label"], nshift=nperm, tag=tag,
                      title=title, dots=dots, nsig=nsig, regions_csv=figin, mni_npz=cfd / "group_mni.npz",
                      legend_note=f"n/{N}: participants above their own null")
    if show:
        pd.set_option("display.width", 200)
        tab = T[["kind", "region", "category", "share", "chance", "t", "p", "pfdr_share", "n_sig", "r", "r_null", "t_r",
                 "pfdr_r", "n_sig_r"]]
        print(f"\n{D['label']}: {N} participants, {nperm} shifts each; t(df = {N - 1}) of share won - chance, "
              f"two-sided, BH within FreeSurfer (20) / atlas (16)")
        print(tab.round(4).to_string(index=False))
    return T


if __name__ == "__main__":
    main()
