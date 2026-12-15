"""Each participant's category hotspots, and their distances (Results and Discussion of Figure 3).

    python analysis/3_connective_fields/cf_hotspot_subjects.py
    -> {OUT}/connective_field/c2t_group/hotspots/hotspots_rel_subject.csv, and the numbers of the text printed

Preference of a voxel for a category = the category's cross-validated best-spot correlation (mean over its areas)
divided by the mean over the four categories, computed only where that mean is above 0.01, in the pulvinar and LGN
(NSD regions and FreeSurfer nuclei). For each participant, hemisphere and category, the hotspot is the mean MNI
position of the 20 voxels with the highest preference. Printed: the hotspot positions (|x|, y, z; mean over
hemispheres, then participants), their distances to Guest et al.'s seed voxels (contrast peak for early, body peak for
body and face), the distances between the scene hotspot and the body and face hotspots, and paired t-tests of height.
"""
import csv, warnings
import numpy as np
from scipy import stats

import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import cf_targets as BP
import cf_category_hotspots as CH

CATS4 = {"early": ["V1", "V2", "V3", "hV4"], "scene": ["OPA", "PPA", "RSC"], "body": ["EBA", "FBA"], "face": ["OFA", "FFA"]}
THR, NTOP = 0.01, 20
OUT = CH.OUT


def main():
    import cf_lib as L
    subs = list(L.C.F1MM_SESSIONS)
    GV = list(csv.DictReader(open(L.C.F1MM_OUT / "guest_peaks" / "guest_peak_voxels.csv")))
    seed = {(r["subj"], r["model"], r["hemi"]): np.array([float(r[k]) for k in ("mni_x", "mni_y", "mni_z")]) for r in GV}
    rows = []
    for s in subs:
        T = BP.targets(s)
        R = {roi: BP.cvr(s, roi)[0] for c in CATS4.values() for roi in c}           # observed cv_r per voxel
        V = np.stack([np.mean([R[r] for r in rr], 0) for rr in CATS4.values()])    # [4, q]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = V.mean(0)
        ok = np.isin(T["lab"], BP.SEARCH["postthal"]) & (mean > THR)
        ratio = np.where(ok, V / np.where(ok, mean, 1), np.nan)
        for hemi, sg in BP.HEMI.items():
            m = np.flatnonzero(ok & (T["side"] == sg))
            for ci, cat in enumerate(CATS4):
                o = m[np.argsort(ratio[ci, m])[::-1]][:NTOP]
                cen = T["mni"][o].mean(0)
                d_c = np.linalg.norm(cen - seed[(s, "contrast", hemi)]) if (s, "contrast", hemi) in seed else np.nan
                d_b = np.linalg.norm(cen - seed[(s, "body", hemi)]) if (s, "body", hemi) in seed else np.nan
                lab = np.bincount(T["lab"][o]).argmax()
                rows.append(dict(subj=s, hemi=hemi, category=cat, x=cen[0], y=cen[1], z=cen[2], n_ok=int(m.size),
                                 label=BP.LABEL.get(int(lab), str(lab)), dist_contrast_seed=d_c, dist_body_seed=d_b))
        print(s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "hotspots_rel_subject.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    # subject means (hemispheres averaged; x as |x|)
    def per(cat, key):
        out = []
        for s in subs:
            v = [abs(r[key]) if key == "x" else r[key] for r in rows if r["subj"] == s and r["category"] == cat]
            out.append(np.nanmean(v))
        return np.array(out)
    print("\nhotspot position, mean over hemispheres then participants (|x|, y, z; mean ± SD)")
    for cat in CATS4:
        print(f"  {cat:6s} " + "  ".join(f"{k} {per(cat, k).mean():+6.1f} ± {per(cat, k).std(ddof=1):.1f}" for k in "xyz"))
    print("\nheight (z) differences, paired over participants")
    tests = []
    for a, b in (("scene", "body"), ("scene", "face"), ("scene", "early"), ("body", "early"), ("face", "early"),
                 ("body", "face")):
        d = per(a, "z") - per(b, "z"); t, p = stats.ttest_1samp(d, 0)
        tests.append((f"z {a} - {b}", d.mean(), d.std(ddof=1), t, p, int((d > 0).sum())))
    for a, b in (("early", "scene"), ("early", "body"), ("early", "face")):
        d = per(a, "x") - per(b, "x"); t, p = stats.ttest_1samp(d, 0)
        tests.append((f"|x| {a} - {b}", d.mean(), d.std(ddof=1), t, p, int((d > 0).sum())))
    import paper_style as P
    q = P.bh([t_[4] for t_ in tests])
    for (nm, m, sd, t, p, npos), qq in zip(tests, q):
        lo_, hi_ = stats.t.interval(0.95, 7, loc=m, scale=sd / np.sqrt(8))
        print(f"  {nm:18s} {m:+5.1f} mm, 95% CI [{lo_:+.1f}, {hi_:+.1f}], t(7) = {t:+.2f}, p = {p:.3g}, q = {qq:.3g}, {npos}/8")
    print("\ndistance to Guest et al.'s seed voxels (mm, mean over hemispheres then participants)")
    for cat, key in (("early", "dist_contrast_seed"), ("body", "dist_body_seed"), ("face", "dist_body_seed"),
                     ("scene", "dist_body_seed"), ("scene", "dist_contrast_seed")):
        v = per(cat, key)
        print(f"  {cat:6s} to {key.split('_')[1]:8s} seed: {np.nanmean(v):.1f} ± {np.nanstd(v, ddof=1):.1f} mm")
    print("\ndistance between hotspots (mm, mean over participant x hemisphere)")
    for a, b in (("scene", "body"), ("scene", "face")):
        d = [np.linalg.norm(np.array([abs(ra["x"]) - abs(rb["x"]), ra["y"] - rb["y"], ra["z"] - rb["z"]]))
             for ra in rows if ra["category"] == a for rb in rows
             if rb["category"] == b and rb["subj"] == ra["subj"] and rb["hemi"] == ra["hemi"]]
        print(f"  {a} - {b}: {np.nanmean(d):.1f} mm")
    print("\nlabel of the hotspot voxels (participant x hemisphere)")
    for cat in CATS4:
        labs = [r["label"] for r in rows if r["category"] == cat]
        print(f"  {cat:6s} " + ", ".join(f"{l} {labs.count(l)}" for l in sorted(set(labs), key=lambda z_: -labs.count(z_))))


if __name__ == "__main__":
    main()
