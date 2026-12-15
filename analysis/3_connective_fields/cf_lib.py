"""Connective-field modelling: shared code (Figure 3; Haak et al., 2013).

For each cortical area and each thalamic voxel, the best patch of the area: patches are Gaussian-weighted averages of
the fsaverage betas on the participant's own mid-gray surface, centred on the participant's vertices that correspond to
the vertices of fsaverage's regular ico6 grid (~2 mm apart) inside the area, in both hemispheres, with widths 1, 2, 4,
8 and 16 mm of geodesic distance. A native vertex carries the betas of its fsaverage copy (NSD's fsaverage betas are
nearest-vertex copies of the native betas). The correlation of a patch with a voxel is the different-trial correlation
(6 ordered pairs of presentations). The images are split at random into two halves (seed 0): the best patch is chosen
on one half and scored on the other, and the two directions are averaged (cross-validated best-spot correlation).
Null: session-preserving shifts of the thalamic signal (lib/f1mm.shift_perms), with the whole search repeated per shift.
"""
import time
import numpy as np, nibabel as nib, torch
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
from guest_rois import validix
from thal_seed_guest_fsavg import fsavg_order

NV, ICO6 = 163842, 40962
HEMIS = ("lh", "rh")
CSIZES = (1.0, 2.0, 4.0, 8.0, 16.0)          # mm along the subject's own mid-grey surface
OUT = C.F1MM_OUT / "connective_field"

# cortical sources: name -> [(atlas, [label names or Kastner ids])]
PARTS = {**{n: [("prf-visualrois", [n])] for n in ("V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4")},
         **{n: [("floc-faces", [n])] for n in ("OFA", "FFA-1", "FFA-2", "mTL-faces", "aTL-faces")},
         **{n: [("floc-bodies", [n])] for n in ("EBA", "FBA-1", "FBA-2", "mTL-bodies")},
         **{n: [("floc-places", [n])] for n in ("OPA", "PPA", "RSC")},
         **{n: [("floc-words", [n])] for n in ("OWFA", "VWFA-1", "VWFA-2", "mfs-words", "mTL-words")},
         "IPS": [("Kastner2015", [18, 19, 20, 21, 22, 23])]}
MERGED = {"V1": [("prf-visualrois", ["V1v", "V1d"])], "V2": [("prf-visualrois", ["V2v", "V2d"])],
          "V3": [("prf-visualrois", ["V3v", "V3d"])], "FBA": [("floc-bodies", ["FBA-1", "FBA-2"])],
          "FFA": [("floc-faces", ["FFA-1", "FFA-2"])], "VWFA": [("floc-words", ["VWFA-1", "VWFA-2"])]}
CORTEX_SOURCES = {**PARTS, **MERGED}
FIG3 = ["V1", "V2", "V3", "hV4", "OPA", "PPA", "RSC", "EBA", "FBA", "OFA", "FFA"]   # the areas of Figure 3
# thalamic sources: name -> thalamus.nii.gz labels (cache thal_label); 'pulvinar' = the three subdivisions as one


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------------------------------------ native cortex
def _mgz(p):
    return np.asarray(nib.load(str(p)).dataobj).ravel()


def _ctab(p):
    out = {}
    for line in open(p):
        q = line.split()
        if len(q) >= 2 and q[0].isdigit() and int(q[0]) > 0:
            out[q[1]] = int(q[0])
    return out


def native_roi(subj, name, h):
    """bool over the subject's native vertices of hemisphere h."""
    d = C.fs_label_dir(subj)
    m = None
    for atlas, labs in CORTEX_SOURCES[name]:
        lab = _mgz(d / f"{h}.{atlas}.mgz").astype(int)
        ids = labs if atlas == "Kastner2015" else [_ctab(d / f"{atlas}.mgz.ctab")[l] for l in labs
                                                   if l in _ctab(d / f"{atlas}.mgz.ctab")]
        mm = np.isin(lab, ids)
        m = mm if m is None else (m | mm)
    return m


_GEOM = {}


def native_geometry(subj, h):
    """(graph csr with edge lengths on the native mid-grey mesh, validix [NV] (fsaverage -> native),
    first fsaverage copy of each native vertex (-1 = none))."""
    if (subj, h) not in _GEOM:
        xyz, faces = nib.freesurfer.read_geometry(str(C.NSD / "nsddata" / "freesurfer" / subj / "surf" / f"{h}.graymid"))
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        w = np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1)
        G = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(xyz.shape[0],) * 2).tocsr()
        G = G.maximum(G.T)
        vix = validix(subj, h)
        first = -np.ones(xyz.shape[0], np.int64)
        order = np.arange(NV)[::-1]                                   # assign in reverse so the lowest index wins
        first[vix[order]] = order
        _GEOM[(subj, h)] = (G, vix, first, xyz)
    return _GEOM[(subj, h)]


def cortex_candidates(subj, name, h, sizes=CSIZES):
    """Patches of ROI `name` in hemisphere h -> dict(fs_rows [nd] fsaverage rows of the data vertices, data_native [nd],
    W [n_cand, nd] float32 (rows sum to 1), centre [n_cand] native vertex, sigma [n_cand], mean_w [nd])."""
    G, vix, first, _ = native_geometry(subj, h)
    roi = native_roi(subj, name, h)
    rv = np.flatnonzero(roi)
    if rv.size == 0:
        return None
    data = rv[first[rv] >= 0]
    cen = np.unique(vix[:ICO6][roi[vix[:ICO6]]])                     # native images of ico6 vertices inside the ROI
    if data.size < 5 or cen.size == 0:
        return None
    loc = -np.ones(G.shape[0], np.int64); loc[rv] = np.arange(rv.size)
    Gs = G[rv][:, rv]
    D = dijkstra(Gs, directed=False, indices=loc[cen], limit=3 * max(sizes))[:, loc[data]]   # [n_cen, nd]
    W, cc, ss = [], [], []
    for s in sizes:
        g = np.where(np.isfinite(D) & (D <= 3 * s), np.exp(-np.nan_to_num(D, posinf=1e9) ** 2 / (2 * s ** 2)), 0.0)
        g /= g.sum(1, keepdims=True)
        W.append(g.astype(np.float32)); cc.append(cen); ss.append(np.full(cen.size, s, np.float32))
    return dict(fs_rows=first[data], data_native=data, W=np.vstack(W), centre=np.concatenate(cc),
                sigma=np.concatenate(ss), mean_w=np.full(data.size, 1.0 / data.size, np.float32))


def cortex_rows(subj, h, fs_rows, nsd_id, block=512):
    """Responses [3, n, K] float32 (presentation-major) of fsaverage rows, in the cache's image order, per-presentation
    centred over images."""
    arr = np.load(C.FSAVG_BETAS / f"{subj}_{h}_fsaverage_reps.npy", mmap_mode="r")
    order = fsavg_order(subj, h, nsd_id)
    srt = np.argsort(fs_rows)
    out = np.empty((3, fs_rows.size, len(nsd_id)), np.float32)
    for b0 in range(0, fs_rows.size, block):
        idx = srt[b0:b0 + block]
        Y = np.asarray(arr[fs_rows[idx]], np.float32) / 1000.0          # [nb, K', 3]
        if order is not None:
            Y = Y[:, order]
        Y -= Y.mean(1, keepdims=True)
        out[:, idx] = Y.transpose(2, 0, 1)
    return out


# ------------------------------------------------------------------------------------------------ thalamus
def thal_targets(subj):
    """(T [3, q, K] float32 thal_z by presentation, labels [q], side [q], rows [K, 3], nsd_id [K], trials)."""
    Tr = F.trials(subj)
    keep, rows = F.complete_rows(Tr)
    Z, lab, side = F.thal_z(subj)
    T = np.stack([np.ascontiguousarray(Z[rows[:, B]].T) for B in range(3)])
    T -= T.mean(2, keepdims=True)
    return T, lab, side, rows, Tr["nsd_id"][rows[:, 0]], Tr




# ------------------------------------------------------------------------------------------------ the engine
def zn(X):
    """Centre and unit-norm the last axis (images)."""
    X = X - X.mean(-1, keepdim=True)
    return X / X.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def halves_of(K, seed=0):
    p = np.random.default_rng(seed).permutation(K)
    return [np.sort(p[: K // 2]), np.sort(p[K // 2:])]


class Tracker:
    """Running best candidate per target, for the observed data (index 0) and every permutation (1..P), both halves.
    R_h [c, P1, q] = different-trial r of chunk candidates on half h -> keep, per half: best value on h, its candidate
    index, and its value on the other half (the cross-validated score)."""
    def __init__(self, P1, q, dev):
        self.val = torch.full((2, P1, q), -np.inf, device=dev)
        self.idx = torch.zeros((2, P1, q), dtype=torch.long, device=dev)
        self.test = torch.zeros((2, P1, q), device=dev)

    def update(self, R, offset, pslice):
        for h in (0, 1):
            v, a = R[h].max(0)                                           # [nb, q]
            t = torch.gather(R[1 - h], 0, a.unsqueeze(0)).squeeze(0)
            better = v > self.val[h, pslice]
            self.val[h, pslice] = torch.where(better, v, self.val[h, pslice])
            self.idx[h, pslice] = torch.where(better, a + offset, self.idx[h, pslice])
            self.test[h, pslice] = torch.where(better, t, self.test[h, pslice])


def sums_by_target_pres(Sn):
    """Sn [3, c, k] normalised per presentation -> [3, c, k] with entry B = sum over A != B (for target presentation B)."""
    return Sn.sum(0, keepdim=True) - Sn
