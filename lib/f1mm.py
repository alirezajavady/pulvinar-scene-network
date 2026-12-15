"""Shared input / output and statistics for NSD's 1.0-mm functional data.

The cache is built once by analysis/1_data/build_cache.py from NSD's single-trial betas (version 3, GLMsingle) in the
1.0-mm volume of each participant's own space; every analysis reads it instead of the session files.

Per participant, in config.F1MM_CACHE:
    {subj}_box_raw.npy      int16   [n_trials, n_box]     a box around the thalamus (raw betas)
    {subj}_cortex_raw.npy   int16   [n_trials, n_cortex]  the cortical regions of interest (raw betas)
    {subj}_thal_z.npy       float32 [n_trials, n_thal]    NSD's thalamic regions, z-scored within each session
    {subj}_stats.npz        per-session mean and SD of every stored voxel
    {subj}_roimeans.npy     float32 [n_trials, n_roi]     mean of the z-scored voxels of each cortical area
    {subj}_nuisance.npy     float32 [n_trials, 3]         white matter, ventricles and whole-brain mean signals
    {subj}_meta.npz         voxel indices and labels, area names, MNI brick, provenance

Rows are trials in acquisition order, and every trial is kept. trials() gives (session, image, presentation) and
complete_rows() the [images x 3 presentations] layout used by the different-trial correlation. z-scores are computed
on load from the per-session mean and SD.

Each analysis computes the different-trial correlation itself (source and target from different presentations of the
same image, Pearson correlation across images, averaged over the 6 ordered pairs of the 3 presentations), with znorm()
and the shared null:
    shift_perms()  the session-preserving null: for each presentation, the images are ordered by the time they were
                   shown and, inside each session, the order is rotated by a random number of positions
"""
import numpy as np
import scipy.io as sio
import config as C

N_REPS = 3
N_SUBJ_IMAGES = 10000


def trials(subj):
    """Trial table for the subject's sessions, acquisition order (one entry per beta).

    `img` is the 0-based index into the subject's 10 000 images; `nsd_id` is the 0-based 73k id
    (NSD's nsdId = subjectim - 1). The fsaverage arrays' meta stores nsd_id 1-BASED (subjectim):
    subtract 1 before matching (thal_seed_guest_fsavg.fsavg_order does)."""
    nsess = C.F1MM_SESSIONS[subj]
    E = sio.loadmat(str(C.EXPDESIGN))
    img = E["masterordering"].ravel()[: nsess * C.TRIALS_PER_SESSION].astype(np.int64) - 1
    nsd_id = E["subjectim"][int(subj[-2:]) - 1, img].astype(np.int64) - 1
    pres = np.empty(img.size, np.int8)
    cnt = np.zeros(N_SUBJ_IMAGES, np.int64)
    for t, im in enumerate(img):                    # presentation index = order of occurrence
        pres[t] = cnt[im]
        cnt[im] += 1
    t = np.arange(img.size)
    return dict(session=(t // C.TRIALS_PER_SESSION + 1).astype(np.int16),
                tis=(t % C.TRIALS_PER_SESSION).astype(np.int16),
                img=img, nsd_id=nsd_id, pres=pres, npres=cnt[img].astype(np.int8),
                shared=np.isin(nsd_id, E["sharedix"].ravel() - 1))


def complete_rows(T):
    """Images with all 3 presentations -> (images [K], trial rows [K, 3]); rows sorted by image,
    columns = presentation 1/2/3."""
    keep = np.unique(T["img"][T["npres"] >= N_REPS])
    rows = np.full((N_SUBJ_IMAGES, N_REPS), -1, np.int64)
    m = T["pres"] < N_REPS
    rows[T["img"][m], T["pres"][m]] = np.nonzero(m)[0]
    return keep, rows[keep]


def path(subj, name):
    return C.F1MM_CACHE / f"{subj}_{name}"


def meta(subj):
    with np.load(path(subj, "meta.npz"), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def thal_z(subj):
    """(z [n_trials, n_thal] float32, labels [n_thal] 1..5, side [n_thal] -1 L / +1 R)."""
    m = meta(subj)
    return np.load(path(subj, "thal_z.npy")), m["thal_label"], m["thal_side"]


def roi_series(subj, atlas, labels, hemi="both", _cache={}):
    """Per-trial mean of per-session z-scored voxels over the union of `labels` (label NAMES, e.g.
    ['IPS0', 'IPS1']) of one atlas; hemi 'both' | 'lh' | 'rh'. Exact: labels of one atlas are
    disjoint, so the union mean is the voxel-weighted mean of the stored per-label means.
    Returns (series [n_trials] float64, n_voxels); (None, 0) if no label is present."""
    if subj not in _cache:
        m = meta(subj)
        _cache.clear()
        _cache[subj] = (np.load(path(subj, "roimeans.npy")), list(m["roi_names"]), m["roi_nvox"])
    means, names, nvox = _cache[subj]
    cols = [names.index(f"{atlas}/{lab}/{hemi}") for lab in labels if f"{atlas}/{lab}/{hemi}" in names]
    if not cols:
        return None, 0
    w = nvox[cols].astype(np.float64)
    return means[:, cols].astype(np.float64) @ (w / w.sum()), int(w.sum())


# ---------------------------------------------------------------- the different-trial statistic


def znorm(a):
    """Centre and unit-norm over images (axis 0), so a correlation is a dot product."""
    a = a - a.mean(0)
    n = np.linalg.norm(a, axis=0)
    n[n == 0] = 1.0
    return a / n


def shift_perms(T, rows, n, rng):
    """Session-preserving circular-shift null.

    For target presentation B the images are ordered by the time of their B-th presentation and
    rotated by a random non-zero offset WITHIN each session. Returns [3, n, K] int32 with
    perm[B, p, k] = the image whose seed replaces image k's when the target is presentation B."""
    K = rows.shape[0]
    out = np.empty((N_REPS, n, K), np.int32)
    for B in range(N_REPS):
        order = np.argsort(rows[:, B], kind="stable")
        sess = T["session"][rows[order, B]]
        blocks = [order[sess == s] for s in np.unique(sess)]
        for p in range(n):
            pm = np.empty(K, np.int32)
            for blk in blocks:
                k = int(rng.integers(1, blk.size)) if blk.size > 1 else 0
                pm[blk] = np.roll(blk, -k)
            out[B, p] = pm
    return out


