"""Coupling of the scene-selective areas with every thalamic voxel, before and after removing early visual cortex
(Figure 2, Supplementary Figures 3 and 4).

    python analysis/2_correlation/partial_early_maps.py [subj01 ...]

The statistic of partial_early.py with T = each voxel of the thalamic box (1.0-mm grid, participant's own space) and
S = OPA, PPA or RSC (mean signal of both hemispheres):
    raw    r(T, S), the different-trial correlation
    corr7  r(T, S) - r(T, E)' inv(Sigma_E) r(E, S), E = the 7 early visual areas (eigenvalues < 0.02 dropped)
averaged over the 6 assignments of the three presentations to (T, S, E). The figures average the three scene areas'
maps. Only the resulting maps are moved to MNI, with NSD's transform from the 1.0-mm functional space.
Checks: raw equals cortex_thal_box_maps.py at the thalamic voxels; corr7 at 64 random voxels equals a direct
evaluation of the formula.
Output  {OUT}/partial_maps/{subj}_partial_box.npz, {OUT}/partial_maps/{subj}/mni/{raw,corr7}_{area}_both_r.nii.gz
"""
import itertools, sys, time
import numpy as np, nibabel as nib
from scipy import sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F

OUT = C.F1MM_OUT / "partial_maps"
PREP = C.F1MM_OUT / "mni_maps" / "prepared_partial"
LOG = C.F1MM_LOGS / "partial_early_maps.log"
TPS = C.TRIALS_PER_SESSION
SCENE = ["OPA", "PPA", "RSC"]
EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]
GLAB = {"OPA": 15, "PPA": 10, "RSC": 16}                     # Guest's label numbers (fig6c NAMES16 + 1)
ASSIGN = list(itertools.permutations(range(3)))              # (a, b, c): T from a, S from b, E from c
CONDS = ("raw", "corr1", "corr7")
MNI_SHAPE = (182, 218, 182)
MNI_AFFINE = np.array([[1., 0, 0, -91], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])


def zn(x):
    x = x - x.mean(0)
    return x / np.linalg.norm(x, axis=0)


def combine(rts, rte, rte7, rse, rse7, relE, Sinv):
    """One assignment: rts [nS, n], rte [n], rte7 [7, n], rse [nS], rse7 [nS, 7] -> raw, corr1, corr7."""
    return rts, rts - rse[:, None] * rte[None, :] / relE, rts - (rse7 @ Sinv) @ rte7


def run(subj, say):
    t0 = time.time()
    M = F.meta(subj)
    T = F.trials(subj)
    keep, rows = F.complete_rows(T)
    K = rows.shape[0]
    snames = [f"{s}_{tag}" for s in SCENE for tag in ("L", "both")]
    cols = [F.roi_series(subj, "floc-places", [s], h)[0] for s in SCENE for h in ("lh", "both")]
    cols += [F.roi_series(subj, "prf-visualrois", EARLY, "both")[0]]
    cols += [F.roi_series(subj, "prf-visualrois", [e], "both")[0] for e in EARLY]
    X = np.stack(cols, 1)[rows].astype(np.float64)            # [K, 3, nx]: 6 scene, E, 7 early areas
    nS, iE, iE7 = len(snames), len(snames), list(range(len(snames) + 1, len(snames) + 8))
    Xn = np.stack([zn(X[:, p, :]) for p in range(3)], 1)       # centred, unit norm over images
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    relE = float(np.mean([Xn[:, i, iE] @ Xn[:, j, iE] for i, j in pairs]))
    Sig = np.mean([Xn[:, i][:, iE7].T @ Xn[:, j][:, iE7] for i, j in pairs], 0)
    Sig = (Sig + Sig.T) / 2
    w, V = np.linalg.eigh(Sig)
    kw = w > 0.02
    Sinv = (V[:, kw] / w[kw]) @ V[:, kw].T
    # ---- one pass over the box: corr(T at presentation a, every seed at presentation b), a != b
    pos = -np.ones(T["img"].size, np.int64)
    pres = -np.ones(T["img"].size, np.int64)
    for p in range(3):
        pos[rows[:, p]] = np.arange(K); pres[rows[:, p]] = p
    box = np.load(F.path(subj, "box_raw.npy"), mmap_mode="r")
    with np.load(F.path(subj, "stats.npz")) as st:
        mu, sd = st["box_mu"], st["box_sd"]
    nb, nx = box.shape[1], X.shape[2]
    num = np.zeros((3, 3, nx, nb)); s1 = np.zeros((3, nb)); s2 = np.zeros((3, nb))
    for s in range(C.F1MM_SESSIONS[subj]):
        a0, a1 = s * TPS, (s + 1) * TPS
        Z = np.asarray(box[a0:a1], np.float32)
        Z -= mu[s]
        Z /= np.where(sd[s] > 0, sd[s], 1.0)
        for a in range(3):
            m = pres[a0:a1] == a
            if not m.any():
                continue
            Za = Z[m].astype(np.float64)
            s1[a] += Za.sum(0); s2[a] += np.einsum("ij,ij->j", Za, Za)
            k = pos[a0:a1][m]
            for b in range(3):
                if b != a:
                    num[a, b] += Xn[k, b, :].T @ Za
        del Z
    Cc = num / np.sqrt(np.maximum(s2 - s1 * s1 / K, 1e-12))[:, None, None, :]   # [3, 3, nx, nb]
    del num
    res = {c: np.zeros((nS, nb)) for c in CONDS}
    for a, b, c in ASSIGN:
        sb, ec, e7c = Xn[:, b, :nS], Xn[:, c, iE], Xn[:, c][:, iE7]
        out = combine(Cc[a, b, :nS], Cc[a, c, iE], Cc[a, c][iE7], sb.T @ ec, sb.T @ e7c, relE, Sinv)
        for cond, v in zip(CONDS, out):
            res[cond] += v / len(ASSIGN)
    # ---- checks
    tc = M["thal_cols"]
    a35 = np.load(C.F1MM_OUT / "mni_maps" / f"{subj}_box_r.npz")
    s35 = [str(x) for x in a35["seeds"]]
    chk_raw = max(np.abs(res["raw"][snames.index(f"{s}_both"), tc] - a35["r"][s35.index(f"{s}_both"), tc]).max()
                  for s in SCENE)
    Yz = F.thal_z(subj)[0]
    rng = np.random.default_rng(0)
    pick = rng.choice(tc.size, 64, replace=False)
    Tv = Yz[:, pick][rows].astype(np.float64)                  # [K, 3, 64]
    direct = {c: np.zeros((nS, 64)) for c in CONDS}
    for a, b, c in ASSIGN:
        t = zn(Tv[:, a, :])
        sb, ec, e7c = Xn[:, b, :nS], Xn[:, c, iE], Xn[:, c][:, iE7]
        out = combine(sb.T @ t, ec @ t, e7c.T @ t, sb.T @ ec, sb.T @ e7c, relE, Sinv)
        for cond, v in zip(CONDS, out):
            direct[cond] += v / len(ASSIGN)
    chk = {c: float(np.abs(direct[c] - res[c][:, tc[pick]]).max()) for c in CONDS}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{subj}_partial_box.npz", seeds=np.array(snames), relE=relE,
                        early_dims_kept=int(kw.sum()), thal_cols=tc, n_images=K,
                        **{c: res[c].astype(np.float32) for c in CONDS})
    # ---- warp the RESULT (NSD's transform, linear) and write
    W = sparse.load_npz(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_W.npz").tocsr()
    wm = np.load(C.F1MM_OUT / "warp" / f"{subj}_box_to_mni_meta.npz")
    lo, hi, full = wm["brick_lo"], wm["brick_hi"], wm["full"]
    bdim = tuple(int(x) for x in hi - lo + 1)

    def write(col, path):
        vol = np.zeros(MNI_SHAPE, np.float32)
        col = np.where(full, col, 0.0)
        vol[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = col.reshape(bdim, order="F")
        nib.save(nib.Nifti1Image(vol, MNI_AFFINE), str(path))

    for cond in CONDS:
        rm = np.asarray(W @ res[cond].T)                         # [n_brick, nS]
        gd = PREP / cond / subj / "mni"; gd.mkdir(parents=True, exist_ok=True)
        od = OUT / subj / "mni"; od.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(snames):
            roi, tag = n.rsplit("_", 1)
            if tag == "L":
                write(rm[:, i], gd / f"corr_cor_to_sub_hemi_1_label_{GLAB[roi]}_method_2.nii.gz")
            else:
                write(rm[:, i], od / f"{cond}_{roi}_both_r.nii.gz")
    say(f"{subj}: DONE {(time.time() - t0) / 60:.1f} min | {nb} box voxels | rel E {relE:.3f}, early dims "
        f"{int(kw.sum())}/7 | raw vs cortex_thal_box_maps max |diff| {chk_raw:.1e} | direct check " +
        ", ".join(f"{c} {v:.1e}" for c, v in chk.items()))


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
