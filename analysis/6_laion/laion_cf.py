"""LAION-fMRI: connective fields, cortical area -> every voxel of the participant's FreeSurfer pulvinar and LGN.

    python analysis/6_laion/laion_cf.py run   sub-XX 1000 --tag _p1000 --device auto   all images (GPU)
    python analysis/6_laion/laion_cf.py group sub-XX --tag _p1000                      region tables and MNI maps

The method of Figure 3 (cf_lib.py), adapted to LAION-fMRI:
  sources    early V1, V2, V3, hV4 (the dataset's retinotopic labels, ventral and dorsal combined), scene OPA, PPA, RSC
             (= MPA), body EBA, FBA, face OFA, FFA
  patches    Gaussian patches along the participant's own mid-thickness surface, centred on the vertices that match
             fsaverage's ico6 grid, widths 1, 2, 4, 8 and 16 mm; a vertex carries the 1.8-mm voxel under it
  targets    the voxels of the participant's FreeSurfer pulvinar and LGN (laion_fs_nuclei.py)
  statistic  different-trial correlation over the 12 ordered pairs of 4 presentations; best patch chosen on one random
             half of the images and scored on the other, both ways (cross-validated best-spot correlation)
  null       session-preserving shifts of the thalamic signal, the search repeated per shift
The run on all images is needed by laion_cf_sets.py (checks) and by the group step (the nucleus labels).
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, torch
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import cf_lib as L
import laion_prep as LF

R = LF.R
CSIZES = L.CSIZES
PARTS = {"V1": ["V1v", "V1d"], "V2": ["V2v", "V2d"], "V3": ["V3v", "V3d"], "hV4": ["hV4"], "OPA": ["OPA"], "PPA": ["PPA"],
         "RSC": ["RSC"], "EBA": ["EBA"], "FBA": ["FBA"], "OFA": ["OFA"], "FFA": ["FFA-1", "FFA-2"]}
ROIS = list(PARTS)
CATS = {"early": ["V1", "V2", "V3", "hV4"], "scene": ["OPA", "PPA", "RSC"], "body": ["EBA", "FBA"], "face": ["OFA", "FFA"]}
C4 = list(CATS)
TCLS = ["LGN", "PuA", "PuI", "PuL", "PuM"]
ATLAS = ["LGN", "vPul", "dlPul", "dmPul"]                         # columns of {sub}_thal_weights.npz W
CFD = LF.OUT / "cf"


def cfd(tag=""):
    """output folder of a run: cf (the 100-shift runs) or cf{tag}, e.g. cf_p1000"""
    return LF.OUT / f"cf{tag}"
FIGD = L.C.F1MM_OUT / "figures" / "laion"
LOG = L.C.F1MM_LOGS / "laion_cf.log"
log = lambda m: L.log(m, LOG)


# ------------------------------------------------------------------------------------------------ inputs
def image_rows(s):
    T = pd.read_csv(LF.OUT / f"{s}_trials.tsv", sep="\t")
    T["idx"] = np.arange(len(T))
    _, rows = LF.rows_R(T)
    return rows, T["ses"].to_numpy()


def read_rows(path, rows, cols, block=1000):
    """[K, R, len(cols)] float32 from an [n_trials, n] .npy: one sequential pass over the file, keeping the trials in
    `rows` and the columns `cols`."""
    cols = np.asarray(cols)
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        hdr = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        (n_tr, n), fortran, dt = hdr(f)
        assert not fortran
        where = -np.ones((n_tr, 2), np.int64)                         # trial -> (image k, presentation B)
        for B in range(R):
            where[rows[:, B]] = np.c_[np.arange(rows.shape[0]), np.full(rows.shape[0], B)]
        out = np.empty((rows.shape[0], R, cols.size), np.float32)
        for t0 in range(0, n_tr, block):
            nb = min(block, n_tr - t0)
            buf = np.frombuffer(f.read(nb * n * dt.itemsize), dt).reshape(nb, n)
            w = where[t0:t0 + nb]
            m = w[:, 0] >= 0
            out[w[m, 0], w[m, 1]] = buf[m][:, cols]
    return out


def targets(s):
    """FreeSurfer pulvinar / LGN voxels of the thalamic box -> dict(col [q] box column, cls [q] index into TCLS,
    side [q] 0 left / 1 right, ijk, mni, W atlas weights [q, 4])."""
    F_ = np.load(LF.OUT / "fs_nuclei" / f"{s}_fs_frac.npz", allow_pickle=True)
    cls = list(F_["cls"])
    fr = F_["frac"][:, :, [cls.index(c) for c in TCLS]]               # [nbox, 2, 5]
    col = np.flatnonzero(fr.sum((1, 2)) >= 0.5)
    sub = fr[col]
    th = np.load(LF.OUT / f"{s}_thal_weights.npz")
    return dict(col=col, cls=sub.sum(1).argmax(1), side=sub.sum(2).argmax(1), ijk=th["ijk"][col], mni=th["mni"][col],
                W=th["W"][col])


_SURF = {}


def surface(s, h):
    """(graph with edge lengths on the mid-thickness mesh, beta voxel under each vertex, native vertex of each fsaverage
    vertex) for hemisphere h."""
    if (s, h) not in _SURF:
        fs = LF.ROOT / f"derivatives/freesurfer/{s}/surf"
        wv, faces = nib.freesurfer.read_geometry(str(fs / f"{h}.white"))
        pv, _ = nib.freesurfer.read_geometry(str(fs / f"{h}.pial"))
        mid = (wv + pv) / 2
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        w = np.linalg.norm(mid[e[:, 0]] - mid[e[:, 1]], axis=1)
        G = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(mid.shape[0],) * 2).tocsr()
        G = G.maximum(G.T)
        cm = np.load(LF.OUT / f"{s}_cortex_map.npz")
        assert cm[f"{h}_vox"].size == mid.shape[0], (h, cm[f"{h}_vox"].size, mid.shape)
        _SURF[(s, h)] = (G, cm[f"{h}_vox"], cm[f"{h}_fsavg_to_native"])
    return _SURF[(s, h)]


def roi_voxels(s):
    """(sorted union of the ROI voxels = columns of {sub}_roivox_z.npy, {dataset ROI name: its voxels})."""
    cm = np.load(LF.OUT / f"{s}_cortex_map.npz")
    rois = {k[4:]: cm[k] for k in cm.files if k.startswith("roi_")}
    roivox = np.unique(np.concatenate(list(rois.values())))
    cols = json.load(open(LF.OUT / f"{s}_roivox_cols.json"))
    for k, v in rois.items():                                         # same column order as laion_prep.prep
        assert np.array_equal(np.searchsorted(roivox, v), np.sort(np.array(cols[k]))), k
    return roivox, rois


def candidates(s, roi, h, roivox, rois):
    """Patches of `roi` in hemisphere h -> dict(cols [nd] roivox columns, W [n_cand, nd] (rows sum to 1), centre,
    sigma, mean_w [nd]) or None."""
    G, vox, fs2nat = surface(s, h)
    parts = [rois[p] for p in PARTS[roi] if p in rois]
    if not parts:
        return None
    inroi = (vox >= 0) & np.isin(vox, np.concatenate(parts))
    rv = np.flatnonzero(inroi)
    if rv.size < 5:
        return None
    ico = fs2nat[:L.ICO6]
    cen = np.unique(ico[inroi[ico]])
    if cen.size == 0:
        return None
    loc = -np.ones(G.shape[0], np.int64)
    loc[rv] = np.arange(rv.size)
    D = dijkstra(G[rv][:, rv], directed=False, indices=loc[cen], limit=3 * max(CSIZES))      # [n_cen, n_vert]
    D = np.nan_to_num(D, posinf=1e9)
    vc = np.searchsorted(roivox, vox[rv])
    ucol, inv = np.unique(vc, return_inverse=True)
    A = sparse.csr_matrix((np.ones(rv.size), (np.arange(rv.size), inv)), shape=(rv.size, ucol.size))
    W = []
    for sg in CSIZES:
        g = np.where(D <= 3 * sg, np.exp(-D ** 2 / (2 * sg ** 2)), 0.0)
        g /= g.sum(1, keepdims=True)
        W.append((sparse.csr_matrix(g) @ A).toarray().astype(np.float32))
    mw = np.asarray(A.sum(0)).ravel() / rv.size
    return dict(cols=ucol, W=np.vstack(W), centre=np.tile(cen, len(CSIZES)),
                sigma=np.repeat(np.array(CSIZES, np.float32), cen.size), mean_w=mw.astype(np.float32), n_vert=rv.size)


# ------------------------------------------------------------------------------------------------ engine (R = 4)
def score_chunk(S, Tt, halves, PM, pblock, trk, offset):
    """S [R, c, K] candidate responses; Tt [R, q, K]; PM [R, P1, K] -> tracker update (cf_c2t.score_chunk for R = 4)."""
    SS = [L.sums_by_target_pres(L.zn(S[:, :, idx])) for idx in halves]           # [R, c, k]
    P1, q = PM.shape[1], Tt.shape[1]
    for b0 in range(0, P1, pblock):
        b1 = min(b0 + pblock, P1)
        Rr = []
        for hh, idx in enumerate(halves):
            acc = None
            for B in range(R):
                Tn = L.zn(Tt[B][:, PM[B, b0:b1][:, idx]]).permute(1, 0, 2).reshape((b1 - b0) * q, -1)
                r = SS[hh][B] @ Tn.T
                acc = r if acc is None else acc + r
            Rr.append((acc / len(LF.PAIRS)).view(-1, b1 - b0, q))
        trk.update(Rr, offset, slice(b0, b1))


def run(s, nperm=100, chunk=None, pblock=None, rois=None, outdir=None, device="cpu", tag=""):
    od = Path(outdir) if outdir else cfd(tag) / s
    od.mkdir(parents=True, exist_ok=True)
    if (od / "targets.npz").exists():                   # never mix shift counts in one folder (runs resume per ROI)
        old = int(np.load(od / "targets.npz")["nperm"])
        if old != nperm:
            raise SystemExit(f"{od} holds a run with {old} shifts, not {nperm}: use another --tag")
    dev = torch.device(device)
    chunk = chunk or (3000 if dev.type == "cuda" else 1500)
    pblock = pblock or (20 if dev.type == "cuda" else 4)
    t0 = time.time()
    rows, session = image_rows(s)
    K = rows.shape[0]
    tg = targets(s)
    X = read_rows(LF.OUT / f"{s}_box_z.npy", rows, tg["col"])                     # [K, R, q]
    ok = X.std((0, 1)) > 0
    if not ok.all():
        log(f"{s}: {int((~ok).sum())} target voxels without signal dropped")
        X = X[..., ok]
        tg = {k: v[ok] for k, v in tg.items()}
    Tt = torch.as_tensor(np.ascontiguousarray(X.transpose(1, 2, 0))).to(dev)            # [R, q, K]
    Tt -= Tt.mean(2, keepdim=True)
    del X
    hv = L.halves_of(K)
    halves = [torch.as_tensor(h, device=dev) for h in hv]
    PMn = np.concatenate([np.broadcast_to(np.arange(K), (R, 1, K)),
                          LF.shift_perms_R(session, rows, nperm, np.random.default_rng(0))], 1)
    PM = torch.as_tensor(PMn, dtype=torch.long, device=dev)
    np.savez(od / "targets.npz", nperm=nperm, K=K, halves0=hv[0], **tg)
    roivox, rois_ = roi_voxels(s)
    ncls = ", ".join(f"{c} {int((tg['cls'] == i).sum())}" for i, c in enumerate(TCLS))
    log(f"{s}: K {K}, {Tt.shape[1]} targets ({ncls}), "
        f"nperm {nperm}, ROI voxels {roivox.size}, device {dev}, chunk {chunk}, pblock {pblock}  "
        f"[{(time.time() - t0) / 60:.1f} min]")
    cand = {(r, h): candidates(s, r, h, roivox, rois_) for r in (rois or ROIS) for h in L.HEMIS}
    need = np.unique(np.concatenate([c["cols"] for c in cand.values() if c is not None]))
    Yall = read_rows(LF.OUT / f"{s}_roivox_z.npy", rows, need)                  # [K, R, n_need]
    log(f"{s}: candidates " + ", ".join(f"{r} {sum(cand[(r, h)]['W'].shape[0] for h in L.HEMIS if cand[(r, h)] is not None)}"
                                        for r in (rois or ROIS)) + f"; ROI data read  [{(time.time() - t0) / 60:.1f} min]")
    for roi in (rois or ROIS):
        if (od / f"{roi}.npz").exists():
            log(f"{s} {roi}: done already"); continue
        ts = time.time()
        trk = L.Tracker(PM.shape[1], Tt.shape[1], dev)
        base = L.Tracker(PM.shape[1], Tt.shape[1], dev)
        centre, hemi, sigma, means, present, offset = [], [], [], [], [], 0
        for hi, h in enumerate(L.HEMIS):
            c = cand[(roi, h)]
            if c is None:
                continue
            Y = torch.as_tensor(np.ascontiguousarray(Yall[..., np.searchsorted(need, c["cols"])].transpose(1, 2, 0))).to(dev)
            Y -= Y.mean(2, keepdim=True)                                         # [R, nd, K]
            W = torch.as_tensor(c["W"]).to(dev)
            means.append(torch.einsum("d,bdk->bk", torch.as_tensor(c["mean_w"]).to(dev), Y)); present.append(hi)
            for c0 in range(0, W.shape[0], chunk):
                S = torch.einsum("cd,bdk->bck", W[c0:c0 + chunk], Y)
                score_chunk(S, Tt, halves, PM, pblock, trk, offset + c0)
                del S
            centre.append(c["centre"]); sigma.append(c["sigma"]); hemi.append(np.full(c["centre"].size, hi))
            offset += W.shape[0]
            del Y, W
        score_chunk(torch.stack(means, 1), Tt, halves, PM, pblock, base, 0)
        bh = np.array(present)[base.idx.cpu().numpy()]
        centre, hemi, sigma = np.concatenate(centre), np.concatenate(hemi), np.concatenate(sigma)
        idx = trk.idx.cpu().numpy()
        cv, bcv = trk.test.mean(0).cpu().numpy(), base.test.mean(0).cpu().numpy()
        res = dict(cv_r=cv.astype(np.float32), base_cv_r=bcv.astype(np.float32),
                   centre=centre[idx].transpose(1, 0, 2).astype(np.int32), hemi=hemi[idx].transpose(1, 0, 2).astype(np.int8),
                   sigma=sigma[idx].transpose(1, 0, 2).astype(np.float16), base_hemi=bh.transpose(1, 0, 2).astype(np.int8),
                   train_r=trk.val[:, 0].cpu().numpy().astype(np.float32), n_cand=np.int64(centre.size))
        tmp = od / f"{roi}.npz.part"
        with open(tmp, "wb") as fh:
            np.savez(fh, **res)
        tmp.replace(od / f"{roi}.npz")
        log(f"{s} {roi}: {centre.size} patches, {(time.time() - ts) / 60:.1f} min; mean cv r {cv[0].mean():+.4f} "
            f"(shifts {cv[1:].mean():+.4f}), ROI mean {bcv[0].mean():+.4f}")
    log(f"{s}: run done  [{(time.time() - t0) / 60:.1f} min]")


# ------------------------------------------------------------------------------------------------ Figure 3 summaries
def load_cv(s, tag="", root=None):
    """root: the folder that holds {s}/ (default cfd(tag); laion_cf_sets.py passes a per-image-set folder)"""
    d = Path(root) if root else cfd(tag)
    tg = dict(np.load(d / s / "targets.npz"))
    A = np.stack([np.load(d / s / f"{r}.npz")["cv_r"] for r in ROIS])                 # [11, 1+P, q]
    return tg, A


def winners(A):
    """[1+P, q] category index of the winning ROI."""
    cat_of = np.array([C4.index(next(c for c, v in CATS.items() if r in v)) for r in ROIS])
    return cat_of[A.argmax(0)]


def mni_points_to_native(s, pts):
    return LF.apply_field(LF.load_field(LF.OUT / f"{s}_def_nat2mni.nii.gz"), pts)


def fs_labels_mni(s, lo, shp):
    """FreeSurfer nucleus class (1..5 = TCLS, 0 = other) at every MNI voxel of the brick lo + shp (nearest sample of
    ThalamicNuclei.mgz at the native point that the SynthMorph field maps the MNI voxel to)."""
    import laion_fs_nuclei as FN
    im = FN.label_img(s)
    lab = np.asarray(im.dataobj).astype(np.int32)
    ijk = np.indices(shp).reshape(3, -1).T + lo
    pts = ijk @ LF.CF.MNI_AFF[:3, :3].T + LF.CF.MNI_AFF[:3, 3]
    q = mni_points_to_native(s, pts)
    inv = np.linalg.inv(im.affine)
    v = np.rint(q @ inv[:3, :3].T + inv[:3, 3]).astype(np.int64)
    okk = np.all((v >= 0) & (v < np.array(lab.shape)), 1)
    L_ = np.zeros(len(v), np.int32)
    L_[okk] = lab[v[okk, 0], v[okk, 1], v[okk, 2]]
    out = np.zeros(len(v), np.int8)
    for i, c in enumerate(TCLS):
        code = FN.NUC[c][0]
        out[(L_ >= 8100) & (L_ < 8300) & (L_ % 100 == code)] = i + 1
    return out.reshape(shp)


def perm_p(obs, null):
    return (1 + (null >= obs - 1e-12).sum(0)) / (1 + null.shape[0])


def group(s, tag="", root=None, csv_path=None, mni_path=None, fs=None, quiet=False):
    """Region table + MNI maps of one participant. Defaults = the all-image run (cfd(tag), FIGD); laion_cf_sets_group.py
    passes a per-image-set folder (root), its own output paths and the FreeSurfer label brick of the all-image run (fs,
    the same for every set) so it is not recomputed."""
    tg, A = load_cv(s, tag, root)
    P1 = A.shape[1]
    win = winners(A)                                                              # [1+P, q]
    V = np.stack([A[[ROIS.index(r) for r in CATS[c]]].mean(0) for c in C4])       # [4, 1+P, q] category r
    rows = []
    sets = [("FreeSurfer", nm, (tg["cls"] == i).astype(float)) for i, nm in enumerate(TCLS)]
    sets += [("atlas", nm, np.where(tg["W"][:, k] >= 0.1, tg["W"][:, k], 0.0)) for k, nm in enumerate(ATLAS)]
    for kind, nm, w in sets:
        if w.sum() == 0:
            continue
        for ci, c in enumerate(C4):
            sh = ((win == ci) * w).sum(1) / w.sum()                               # [1+P]
            rv = (V[ci] * w).sum(1) / w.sum()
            rows.append(dict(kind=kind, region=nm, n_vox=int((w > 0).sum()), category=c, share=sh[0], chance=sh[1:].mean(),
                             p_share=perm_p(sh[0], sh[1:]), r=rv[0], r_null=rv[1:].mean(), p_r=perm_p(rv[0], rv[1:])))
    for kind in ("FreeSurfer", "atlas"):
        sel = [r for r in rows if r["kind"] == kind]
        for key in ("share", "r"):
            q = LF.bh(np.array([r[f"p_{key}"] for r in sel]))
            for r, qq in zip(sel, q):
                r[f"pfdr_{key}"] = float(qq)
    csv_path = Path(csv_path) if csv_path else FIGD / f"{s}_cf_regions{tag}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    # MNI maps (linear warp of per-voxel values; NaN outside the targets)
    mp = {}
    for ci, c in enumerate(C4):
        mp[f"share_{c}"] = LF.warp_to_mni(s, (win[0] == ci).astype(np.float32), tg["ijk"])
        mp[f"chance_{c}"] = LF.warp_to_mni(s, (win[1:] == ci).mean(0).astype(np.float32), tg["ijk"])
        mp[f"r_{c}"] = LF.warp_to_mni(s, V[ci, 0].astype(np.float32), tg["ijk"])
    inv = np.linalg.inv(LF.CF.MNI_AFF)
    B = LF.CF.BOX
    lo = np.floor(np.array([B["x"][0], B["y"][0], B["z"][0]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) - 2
    hi = np.ceil(np.array([B["x"][1], B["y"][1], B["z"][1]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) + 3
    shp = tuple(hi - lo)
    crop = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, shp))
    if fs is None:
        fs = fs_labels_mni(s, lo, shp)
    assert fs.shape == shp, (fs.shape, shp)
    mni_path = Path(mni_path) if mni_path else cfd(tag) / f"{s}_mni.npz"
    mni_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mni_path, lo=lo, shp=np.array(shp), fs=fs, **{k: v[crop] for k, v in mp.items()})
    if quiet:
        return rows
    print(f"\n{s}: share of each region's voxels won by each category (chance; permutation p, BH within the set)")
    for kind in ("FreeSurfer", "atlas"):
        for nm in (TCLS if kind == "FreeSurfer" else ATLAS):
            sel = [r for r in rows if r["kind"] == kind and r["region"] == nm]
            if sel:
                print(f"  {kind[:5]} {nm:6s} n {sel[0]['n_vox']:4d}  " + "  ".join(
                    f"{r['category']} {r['share']:.2f}/{r['chance']:.2f} (p {r['pfdr_share']:.3f})" for r in sel))
    print("\nmean best-patch r per category (shift-null mean; p BH)")
    for kind in ("FreeSurfer", "atlas"):
        for nm in (TCLS if kind == "FreeSurfer" else ATLAS):
            sel = [r for r in rows if r["kind"] == kind and r["region"] == nm]
            if sel:
                print(f"  {kind[:5]} {nm:6s} " + "  ".join(
                    f"{r['category']} {r['r']:+.4f}/{r['r_null']:+.4f} (p {r['pfdr_r']:.3f})" for r in sel))


def cli(argv, default_subject):
    """run|group|fig SUB [nperm] [--device auto|cpu|cuda] [--tag _p1000] [--chunk N] [--pblock N] [--rois V1,OPA]"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="run", choices=["run", "group", "fig", "fsmap"])
    ap.add_argument("subject", nargs="?", default=default_subject)
    ap.add_argument("nperm", nargs="?", type=int, default=100)
    ap.add_argument("--device", default="cpu", help="auto = cuda if available")
    ap.add_argument("--tag", default="", help="output folder cf{tag} and file suffix, e.g. _p1000")
    ap.add_argument("--chunk", type=int, default=None, help="patches per block (default 3000 on cuda, 1500 on cpu)")
    ap.add_argument("--pblock", type=int, default=None, help="shifts per block (default 20 on cuda, 4 on cpu)")
    ap.add_argument("--rois", default=None)
    a = ap.parse_args(argv)
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    return a


if __name__ == "__main__":
    a = cli(sys.argv[1:], "sub-01")
    if a.mode == "run":
        run(a.subject, a.nperm, chunk=a.chunk, pblock=a.pblock, device=a.device, tag=a.tag,
            rois=a.rois.split(",") if a.rois else None)
    elif a.mode == "group":
        group(a.subject, a.tag)
    elif a.mode == "fig":
        import laion_cf_fig
        laion_cf_fig.main(a.subject, cfd=cfd(a.tag), tag=a.tag,
                          nshift=int(np.load(cfd(a.tag) / a.subject / "targets.npz")["nperm"]))
