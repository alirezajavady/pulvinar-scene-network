"""Coupling of each thalamic region with each cortical area, with its null (Figure 1B, Supplementary Table 1).

    python analysis/2_correlation/thal_cortex_roi.py [subj01 ...]       env NPERM (default 10000)

Value = the different-trial correlation of thal_seed_guest_fsavg.py averaged over the vertices of an area (each
participant's own area labels on fsaverage). Because this value is linear in the source signal, every area reduces to
one vector per presentation, and the null costs a few small matrix products per shift.
Null: 10,000 session-preserving shifts of the thalamic signal (lib/f1mm.shift_perms). Check: for one participant the
area values equal the mean of the vertex maps.
Output  {OUT}/thal_cortex/{subj}_a31.npz   obs [source, area] and the null (mean, SD and every shift for the named areas)
"""
import os, sys, time
import numpy as np, nibabel as nib
from scipy import sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
from thal_seed_guest_fsavg import fsavg_order

NPERM = int(os.environ.get("NPERM", 10000))
NV, NREP, VB = 163842, 3, 2000
OUT = C.F1MM_OUT / "thal_cortex"
LOG = C.F1MM_LOGS / "thal_cortex_roi.log"
HEMIS = ("lh", "rh")


def ctab(path):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 2 and p[0].isdigit() and int(p[0]) > 0:
            out[int(p[0])] = p[1]
    return out


def mgz(path):
    return np.asarray(nib.load(str(path)).dataobj).ravel().astype(int)


def columns(subj):
    """ROI columns and one sparse averaging matrix per hemisphere [ncol, NV]."""
    lab_dir, grp_dir = C.FSAVG_DIR / f"label_{subj}", C.FSAVG_DIR / "label"
    masks = {}                                                    # name -> {hemi: bool[NV]}
    for atlas in ("prf-visualrois", "floc-faces", "floc-bodies", "floc-places", "floc-words"):
        names = ctab(lab_dir / f"{atlas}.mgz.ctab")
        lab = {h: mgz(lab_dir / f"{h}.{atlas}.mgz") for h in HEMIS}
        for k, nm in names.items():
            masks[nm] = {h: lab[h] == k for h in HEMIS}
    early3 = {h: np.isin(mgz(lab_dir / f"{h}.prf-visualrois.mgz"), [1, 2, 3, 4, 5, 6]) for h in HEMIS}
    ecc = {h: mgz(lab_dir / f"{h}.prf-eccrois.mgz") for h in HEMIS}
    for k, nm in ctab(lab_dir / "prf-eccrois.mgz.ctab").items():     # eccentricity bins inside V1-V3
        masks[f"ecc:{nm}"] = {h: (ecc[h] == k) & early3[h] for h in HEMIS}
    kas = {h: mgz(grp_dir / f"{h}.Kastner2015.mgz") for h in HEMIS}
    masks["IPS"] = {h: (kas[h] >= 18) & (kas[h] <= 23) for h in HEMIS}  # Kastner2015 labels 18-23 = IPS0-5
    hcp = {h: mgz(grp_dir / f"{h}.HCP_MMP1.mgz") for h in HEMIS}
    for k, nm in ctab(grp_dir / "HCP_MMP1.mgz.ctab").items():
        masks[f"HCP:{nm}"] = {h: hcp[h] == k for h in HEMIS}
    cols, chem, nvert, entries = [], [], [], {h: ([], [], []) for h in HEMIS}
    for nm, m in masks.items():
        for hemi in ("lh", "rh", "both"):
            use = HEMIS if hemi == "both" else (hemi,)
            n = sum(int(m[h].sum()) for h in use)
            if n < 10:
                continue
            j = len(cols)
            cols.append(f"{nm}/{hemi}"); chem.append(hemi); nvert.append(n)
            for h in use:
                v = np.flatnonzero(m[h])
                entries[h][0].extend([j] * v.size); entries[h][1].extend(v.tolist())
                entries[h][2].extend([1.0 / n] * v.size)
    M = {h: sparse.csr_matrix((entries[h][2], (entries[h][0], entries[h][1])), shape=(len(cols), NV))
         for h in HEMIS}
    return cols, np.array(chem), np.array(nvert), M


def roi_vectors(subj, M, K, nsd_id, say):
    """w [ncol, 3, K]: mean over each ROI's vertices of the per-presentation normalised betas."""
    W = np.zeros((M["lh"].shape[0], NREP, K))
    for h in HEMIS:
        arr = np.load(C.FSAVG_BETAS / f"{subj}_{h}_fsaverage_reps.npy", mmap_mode="r")
        order = fsavg_order(subj, h, nsd_id)
        t0 = time.time()
        for v0 in range(0, NV, VB):
            v1 = min(v0 + VB, NV)
            Mb = M[h][:, v0:v1]
            if Mb.nnz == 0:
                continue
            Y = np.asarray(arr[v0:v1], np.float32) / 1000.0              # [nv, K, 3]
            if order is not None:
                Y = Y[:, order]
            Y -= Y.mean(1, keepdims=True)
            Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
            for B in range(NREP):
                W[:, B, :] += Mb @ Y[:, :, B]
        say(f"{subj} {h} pass {(time.time() - t0) / 60:.1f} min")
    return W


def run(subj, say):
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / f"{subj}_a31.npz"
    if out_p.exists():
        say(f"{subj}: done - skip"); return
    t0 = time.time()
    sd = np.load(C.F1MM_OUT / "guest_fsavg" / f"{subj}_seeds.npz", allow_pickle=True)
    S, labels, nsd_id = sd["S"].astype(np.float64), [str(x) for x in sd["labels"]], sd["nsd_id"]
    K = S.shape[1]
    T = F.trials(subj)
    keep, rows = F.complete_rows(T)
    assert rows.shape[0] == K and np.array_equal(T["nsd_id"][rows[:, 0]], nsd_id)
    cols, chem, nvert, M = columns(subj)
    say(f"{subj}: K={K}, {len(cols)} ROI columns")
    W = roi_vectors(subj, M, K, nsd_id, say)                           # [ncol, 3, K]
    X = S.transpose(1, 0, 2)                                           # [K, 15, 3]
    X = X - X.mean(0, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
    Xs = [X.sum(2) - X[:, :, B] for B in range(NREP)]                  # sum over A != B, [K, 15]
    obs = sum(Xs[B].T @ W[:, B, :].T for B in range(NREP)) / 6.0       # [15, ncol]
    named = np.array([not c.startswith("HCP:") for c in cols])
    null_named = np.empty((NPERM, len(labels), int(named.sum())), np.float32)
    s1 = np.zeros_like(obs); s2 = np.zeros_like(obs)
    rng = np.random.default_rng(0)
    Wt = [np.ascontiguousarray(W[:, B, :].T) for B in range(NREP)]     # [K, ncol]
    for p0 in range(0, NPERM, 200):
        nb = min(200, NPERM - p0)
        perms = F.shift_perms(T, rows, nb, rng)                        # [3, nb, K]
        for q in range(nb):
            d = sum(Xs[B][perms[B, q]].T @ Wt[B] for B in range(NREP)) / 6.0
            s1 += d; s2 += d * d
            null_named[p0 + q] = d[:, named]
    nm = s1 / NPERM
    nsd = np.sqrt(np.maximum(s2 / NPERM - nm * nm, 0))
    np.savez_compressed(out_p, cols=np.array(cols), col_hemi=chem, col_nvert=nvert, seeds=np.array(labels),
                        obs=obs, null_named=null_named, named=named, null_mean=nm, null_sd=nsd, n_images=K,
                        nperm=NPERM, subj=subj, null="session-preserving circular shift")
    # self-check against thal_seed_guest_fsavg.py's vertex maps (same seeds, same statistic)
    g = np.load(C.F1MM_OUT / "guest_fsavg" / f"{subj}_guest.npz", allow_pickle=True)
    rv = g["r"][0]                                                     # diff, [15, 2NV]
    j = cols.index("PPA/both") if "PPA/both" in cols else 0
    ml = np.asarray(M["lh"][j].todense()).ravel(); mr = np.asarray(M["rh"][j].todense()).ravel()
    chk = rv[:, :NV] @ ml + rv[:, NV:] @ mr
    say(f"{subj}: DONE {(time.time() - t0) / 60:.1f} min | self-check vs vertex maps ({cols[j]}): "
        f"max |diff| {np.abs(chk - obs[:, j]).max():.2e}")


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
