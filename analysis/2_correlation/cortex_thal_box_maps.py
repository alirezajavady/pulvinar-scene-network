"""Cortical area -> every voxel of the thalamic box, in the participant's own space, moved to MNI.

    python analysis/2_correlation/cortex_thal_box_maps.py [subj01 ...]

Source = a cortical area's mean signal (cache; each area for both hemispheres and each hemisphere alone), target =
every voxel of the box around the thalamus (not only NSD's thalamic voxels, so that the linear warp to MNI is exact at
the edge of the thalamus). Different-trial correlation, averaged over the 6 ordered pairs of presentations. The result
is moved to MNI with NSD's transform (analysis/1_data/warp_check.py). partial_early_maps.py uses its maps as a check,
and guest_peak_voxels.py reads them at Guest et al.'s seed voxels.
Output  {OUT}/mni_maps/{subj}_box_r.npz (r [source, box voxel]), {OUT}/mni_maps/{subj}/mni/*.nii.gz
"""
import sys, time
import numpy as np, nibabel as nib
from scipy import sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

# the cortical areas used as sources (cache area means), and the hemisphere versions of each
SEEDS = {
    "V1v": ("prf-visualrois", ["V1v"]), "V1d": ("prf-visualrois", ["V1d"]),
    "V2v": ("prf-visualrois", ["V2v"]), "V2d": ("prf-visualrois", ["V2d"]),
    "V3v": ("prf-visualrois", ["V3v"]), "V3d": ("prf-visualrois", ["V3d"]),
    "hV4": ("prf-visualrois", ["hV4"]),
    "OFA": ("floc-faces", ["OFA"]), "FFA-1": ("floc-faces", ["FFA-1"]), "FFA-2": ("floc-faces", ["FFA-2"]),
    "EBA": ("floc-bodies", ["EBA"]), "FBA-1": ("floc-bodies", ["FBA-1"]), "FBA-2": ("floc-bodies", ["FBA-2"]),
    "OPA": ("floc-places", ["OPA"]), "PPA": ("floc-places", ["PPA"]), "RSC": ("floc-places", ["RSC"]),
    "OWFA": ("floc-words", ["OWFA"]), "VWFA-1": ("floc-words", ["VWFA-1"]), "VWFA-2": ("floc-words", ["VWFA-2"]),
    "IPS": ("Kastner2015", ["IPS0", "IPS1", "IPS2", "IPS3", "IPS4", "IPS5"]),   # Kastner labels 18-23
}
HEMIS = {"both": "both", "L": "lh", "R": "rh"}

OUT = C.F1MM_OUT / "mni_maps"
LOG = C.F1MM_LOGS / "cortex_thal_box_maps.log"
TPS = C.TRIALS_PER_SESSION
MNI_SHAPE = (182, 218, 182)
MNI_AFFINE = np.array([[1., 0, 0, -91], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])
GUEST16 = ["V1", "V2", "V3", "hV4", "OFA", "FFA", "aTL-faces", "EBA", "FBA", "PPA", "VWFA", "MT", "IPS", "FEF",
           "OPA", "RSC"]
GCOMP = {"V1": ("prf-visualrois", ["V1v", "V1d"]), "V2": ("prf-visualrois", ["V2v", "V2d"]),
         "V3": ("prf-visualrois", ["V3v", "V3d"]), "hV4": ("prf-visualrois", ["hV4"]),
         "OFA": ("floc-faces", ["OFA"]), "FFA": ("floc-faces", ["FFA-1", "FFA-2"]),
         "EBA": ("floc-bodies", ["EBA"]), "FBA": ("floc-bodies", ["FBA-1", "FBA-2"]),
         "PPA": ("floc-places", ["PPA"]), "VWFA": ("floc-words", ["VWFA-1", "VWFA-2"]),
         "MT": ("Kastner2015", ["TO1", "TO2"]), "IPS": ("Kastner2015", ["IPS1", "IPS2", "IPS3", "IPS4", "IPS5"]),
         "FEF": ("Kastner2015", ["FEF"]), "OPA": ("floc-places", ["OPA"]), "RSC": ("floc-places", ["RSC"])}
WIN = ["V1", "V2", "V3", "hV4", "OFA", "FFA", "EBA", "FBA", "PPA", "VWFA", "OPA", "RSC"]   # label = index + 1
ZWIN = 1.96


def seed_matrix(subj, rows):
    names, Xs = [], []
    for nm, (atlas, labs) in list(SEEDS.items()) + [(f"G:{k}", v) for k, v in GCOMP.items()]:
        for tag, hemi in HEMIS.items():
            s, n = F.roi_series(subj, atlas, labs, hemi)
            if n >= 10:
                names.append(f"{nm}_{tag}"); Xs.append(s[rows])
    return names, np.stack(Xs, 2)                                   # [K, 3, nseed]


def to_mni(vals, W, wm, nearest=False):
    """vals [n_box, m] -> [n_brick, m] (NaN outside the warp's full support)."""
    if nearest:
        idx = np.asarray(W.argmax(axis=1)).ravel()
        out = vals[idx].astype(np.float64)
    else:
        out = np.asarray(W @ vals)
    out[~wm["full"]] = np.nan
    return out


def save_brick(col, wm, path, dtype=np.float32):
    lo, hi = wm["brick_lo"], wm["brick_hi"]
    bdim = tuple(int(x) for x in hi - lo + 1)
    vol = np.zeros(MNI_SHAPE, dtype)
    vol[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = np.nan_to_num(col).reshape(bdim, order="F")
    nib.save(nib.Nifti1Image(vol, MNI_AFFINE), str(path))


def winner(subj, X, names, rows, r_box, tc):
    """Winner over the bilateral Guest-set seeds at the thalamic voxels, with the bootstrap test."""
    ci = [names.index(f"G:{w}_both") for w in WIN]
    Yz, lab, side = F.thal_z(subj)
    yh = np.stack([F.znorm(Yz[rows[:, B]].astype(np.float64)) for B in range(3)], 1)   # [K, 3, nvox]
    xh = np.stack([F.znorm(X[:, B][:, ci]) for B in range(3)], 1)                     # [K, 3, 12]
    Xs = [xh.sum(1) - xh[:, B] for B in range(3)]
    r = sum(Xs[B].T @ yh[:, B] for B in range(3)) / 6.0                              # [12, nvox]
    chk = np.abs(r - r_box[ci][:, tc]).max()
    o = np.argsort(-r, 0)
    top, sec = o[0], o[1]
    K = rows.shape[0]
    z = np.empty(r.shape[1])
    for v in range(r.shape[1]):
        q = sum((Xs[B][:, top[v]] - Xs[B][:, sec[v]]) * yh[:, B, v] for B in range(3)) / 6.0
        z[v] = (r[top[v], v] - r[sec[v], v]) / max(np.sqrt(K) * q.std(), 1e-12)
    labels = np.where((z > ZWIN) & (r[top, np.arange(r.shape[1])] > 0), top + 1, 0)
    return dict(r=r, top=top + 1, second=sec + 1, z=z, label=labels, thal_label=lab, thal_side=side), chk


def run(subj, say):
    t0 = time.time()
    M = F.meta(subj)
    T = F.trials(subj)
    keep, rows = F.complete_rows(T)
    K = keep.size
    names, X = seed_matrix(subj, rows)
    Xn = X - X.mean(0, keepdims=True)
    Xn /= np.maximum(np.linalg.norm(Xn, axis=0, keepdims=True), 1e-12)
    Wb = [Xn.sum(1) - Xn[:, B] for B in range(3)]                   # [K, nseed] per target presentation
    pos = -np.ones(T["img"].size, np.int64)                         # trial -> image row in [0, K)
    pres = -np.ones(T["img"].size, np.int64)
    for B in range(3):
        pos[rows[:, B]] = np.arange(K); pres[rows[:, B]] = B
    box = np.load(F.path(subj, "box_raw.npy"), mmap_mode="r")
    with np.load(F.path(subj, "stats.npz")) as st:
        mu, sd = st["box_mu"], st["box_sd"]
    nb = box.shape[1]
    num = np.zeros((3, len(names), nb)); S = np.zeros((3, nb)); SS = np.zeros((3, nb))
    for s in range(C.F1MM_SESSIONS[subj]):
        a, b = s * TPS, (s + 1) * TPS
        Z = (np.asarray(box[a:b], np.float32) - mu[s]) / np.where(sd[s] > 0, sd[s], 1.0)
        for B in range(3):
            m = pres[a:b] == B
            if not m.any():
                continue
            Zb = Z[m].astype(np.float64)
            num[B] += Wb[B][pos[a:b][m]].T @ Zb
            S[B] += Zb.sum(0); SS[B] += np.einsum("ij,ij->j", Zb, Zb)
    norm = np.sqrt(np.maximum(SS - S * S / K, 1e-12))               # [3, nb]
    r = (num / norm[:, None, :]).sum(0) / 6.0                       # [nseed, nb]
    # optional check against an earlier thalamic-voxel-only run (cortex_seed_thal/), if one is on disk
    tc = M["thal_cols"]
    dmax = float("nan")
    a32p = C.F1MM_OUT / "cortex_seed_thal" / f"{subj}_cortex_seed_thal.npz"
    if a32p.exists():
        a32 = np.load(a32p)
        sd32 = [str(x) for x in a32["seeds"]]
        common = [n for n in names if n in sd32]
        dmax = max(np.abs(r[names.index(n), tc] - a32["diff"][sd32.index(n)]).max() for n in common)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{subj}_box_r.npz", r=r.astype(np.float32), seeds=np.array(names),
                        box_ijk=M["box_ijk"], box_lo=M["box_lo"], box_hi=M["box_hi"], thal_cols=tc, n_images=K)
    W = sparse.load_npz(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_W.npz").tocsr()
    wm = dict(np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_meta.npz"))
    rm = to_mni(r.T, W, wm)                                         # [n_brick, nseed]
    od = OUT / subj / "mni"; od.mkdir(parents=True, exist_ok=True)
    gd = OUT / "prepared" / subj / "mni"; gd.mkdir(parents=True, exist_ok=True)
    for c, n in enumerate(names):
        if not n.startswith("G:"):
            save_brick(rm[:, c], wm, od / f"{n}_r.nii.gz")
            continue
        roi, tag = n[2:].rsplit("_", 1)
        if tag in ("L", "R"):
            save_brick(rm[:, c], wm, gd / f"corr_cor_to_sub_hemi_{1 if tag == 'L' else 2}_label_"
                                          f"{GUEST16.index(roi) + 1}_method_2.nii.gz")
        else:
            save_brick(rm[:, c], wm, od / f"G_{roi}_both_r.nii.gz")
    # winner-take-all: native at the thalamic voxels, then nearest to MNI
    wt, chk = winner(subj, X, names, rows, r, tc)
    np.savez_compressed(OUT / f"{subj}_winner.npz", seeds=np.array(WIN), zcrit=ZWIN, **wt)
    lab_box = np.zeros((nb, 1)); lab_box[tc, 0] = wt["label"]
    save_brick(to_mni(lab_box, W, wm, nearest=True)[:, 0], wm, od / "winner_both.nii.gz", np.int16)
    n_lab = int((wt["label"] > 0).sum())
    say(f"{subj}: DONE {(time.time() - t0) / 60:.1f} min | {len(names)} seeds x {nb} box voxels | "
        f"check vs thalamic-voxel-only run: max |diff| {dmax:.2e}; winner r check {chk:.2e}; "
        f"winner labelled {n_lab}/{tc.size} thalamic voxels")


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "a", buffering=1)
    say = lambda m: (log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}\n"), print(m, flush=True))
    for s in [a for a in sys.argv[1:] if a.startswith("subj")] or list(C.F1MM_SESSIONS):
        try:
            run(s, say)
        except Exception:
            import traceback
            say(f"{s}: ERROR\n{traceback.format_exc()}")
