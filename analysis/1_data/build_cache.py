"""Build the per-participant cache of NSD's single-trial betas (1.0-mm volume, participant's own space).

    python analysis/1_data/build_cache.py --all [--workers 3]     all 8 participants
    python analysis/1_data/build_cache.py subj05 [subj01 ...]     the listed participants
    python analysis/1_data/build_cache.py --verify subj01 [1]     compare one streamed session with nibabel (exact)

Input: NSD's betas_fithrf_GLMdenoise_RR (version 3, GLMsingle) for every session, and NSD's region files
(thalamus, prf-visualrois, prf-eccrois, floc-faces, floc-bodies, floc-places, floc-words, Kastner2015, nsdgeneral).
Stored (layout in lib/f1mm.py): the raw betas of a box around the thalamus and of the cortical regions, with each
session's mean and SD so that betas are z-scored within each session on load; the z-scored voxels of NSD's thalamic
regions; the mean of the z-scored voxels of every cortical area (left, right, both hemispheres). Every trial is kept,
in acquisition order. A voxel's hemisphere comes from NSD's lh./rh. region files.
Each session file is read as a gzip stream, one volume at a time. The run can be resumed: finished sessions are kept.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, gc, gzip, struct, time, io, traceback, multiprocessing
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage, sparse
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
import warnings; warnings.filterwarnings("ignore")

ATLASES = ["prf-visualrois", "prf-eccrois", "floc-faces", "floc-bodies", "floc-places",
           "floc-words", "Kastner2015", "nsdgeneral"]
GUEST_PAD = ((5, 5), (10, 5), (5, 5))   # PREPAREDATA.m subcortexpad = [5 5 10 5 5 5] -> (lo, hi) per axis
MNI_PAD = 4                             # mm around the MNI thalamus bbox whose warp support is cached
TPS = C.TRIALS_PER_SESSION
CHUNK = 8192                            # voxel block for the end-of-session statistics
VERSION = "1.0"


def vol(p):
    return np.asanyarray(nib.load(str(p)).dataobj)


def ctab(subj, atlas):
    """label number -> name, from NSD's FreeSurfer .ctab (thalamus names from config)."""
    if atlas == "thalamus":
        return dict(C.THAL_NAMES)
    names = {}
    with open(C.fs_label_dir(subj) / f"{atlas}.mgz.ctab") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit() and int(p[0]) > 0:
                names[int(p[0])] = p[1]
    return names


def mni_brick():
    """Inclusive voxel bbox (lo, hi) of the 8 subjects' MNI thalamus atlases (NSD's 182x218x182 grid)."""
    U = None
    for s in C.SUBJECTS:
        a = vol(C.GUEST / f"subj{s:02d}" / "mni" / "thalamus.nii.gz") > 0
        U = a if U is None else U | a
    ii = np.argwhere(U)
    return ii.min(0), ii.max(0)


def voxel_sets(subj):
    """Every voxel index, label and ROI definition the pass needs (deterministic; saved as meta)."""
    R = C.f1mm_roi_dir(subj)
    timg = nib.load(str(R / "thalamus.nii.gz"))
    shape, aff = tuple(int(x) for x in timg.shape), timg.affine
    th = np.asanyarray(timg.dataobj).astype(np.int16)
    fl = lambda m: np.flatnonzero(m.ravel(order="F"))              # sorted Fortran-order indices
    side = lambda lhf, rhf, ref: np.where(ref > 0, np.where(vol(lhf) > 0, -1, np.where(vol(rhf) > 0, 1, 0)), 0)

    # thalamic box: Guest's padded bbox, extended to the warp support of the MNI brick
    ii = np.argwhere(th > 0)
    lo = ii.min(0) - [p[0] for p in GUEST_PAD]
    hi = ii.max(0) + [p[1] for p in GUEST_PAD]
    m0, m1 = mni_brick()
    m0, m1 = m0 - MNI_PAD, m1 + MNI_PAD
    T = vol(C.transforms_dir(subj) / "func1pt0-to-MNI.nii.gz")[m0[0]:m1[0] + 1, m0[1]:m1[1] + 1, m0[2]:m1[2] + 1]
    T = T.reshape(-1, 3).astype(np.float64) - 1.0                  # NSD stores 1-based source coords
    ok = np.all((T > -1) & (T < 9000), 1)                           # 9999 = no source data
    lo = np.maximum(np.minimum(lo, np.floor(T[ok].min(0)).astype(int)), 0)
    hi = np.minimum(np.maximum(hi, np.floor(T[ok].max(0)).astype(int) + 1), np.array(shape) - 1)
    box = np.zeros(shape, bool)
    box[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = True

    labs = {a: vol(R / f"{a}.nii.gz") for a in ATLASES}
    cortex = np.zeros(shape, bool)
    for a in ATLASES:
        cortex |= labs[a] > 0
    aseg = vol(C.f1mm_dir(subj) / "aseg.nii.gz")
    wm = ndimage.binary_erosion(np.isin(aseg, [2, 41]), iterations=2)
    csf = ndimage.binary_erosion(np.isin(aseg, [4, 43]), iterations=1)
    brain = vol(C.f1mm_dir(subj) / "brainmask.nii.gz") > 0

    idx = {"box": fl(box), "cortex": fl(cortex)}
    ijk = {k: np.stack(np.unravel_index(v, shape, order="F"), 1).astype(np.int16) for k, v in idx.items()}
    at = lambda arr, part: arr.ravel(order="F")[idx[part]]

    # per-voxel labels and sides (from NSD's lh./rh. region files), with a consistency report per atlas
    report, lab_of, side_of = [], {}, {}
    for atlas, part in [("thalamus", "box")] + [(a, "cortex") for a in ATLASES]:
        ref = th if atlas == "thalamus" else labs[atlas]
        s = side(R / f"lh.{atlas}.nii.gz", R / f"rh.{atlas}.nii.gz", ref)
        both = (vol(R / f"lh.{atlas}.nii.gz") > 0) & (vol(R / f"rh.{atlas}.nii.gz") > 0)
        extra = (ref <= 0) & ((vol(R / f"lh.{atlas}.nii.gz") > 0) | (vol(R / f"rh.{atlas}.nii.gz") > 0))
        report.append(f"{atlas}: unassigned {int(((ref > 0) & (s == 0)).sum())}, in both lh&rh "
                      f"{int(both.sum())}, in lh/rh only {int(extra.sum())}")
        lab_of[atlas] = np.where(at(ref, part) > 0, at(ref, part), 0).astype(np.int16)
        side_of[atlas] = at(s, part).astype(np.int8)

    rois = []                                                       # (name, part, columns)
    for atlas, part in [("thalamus", "box")] + [(a, "cortex") for a in ATLASES]:
        L, S = lab_of[atlas], side_of[atlas]
        for k, nm in sorted(ctab(subj, atlas).items()):
            for hemi, sel in (("lh", S == -1), ("rh", S == 1), ("both", np.ones(S.size, bool))):
                cols = np.flatnonzero((L == k) & sel)
                if cols.size:
                    rois.append((f"{atlas}/{nm}/{hemi}", part, cols))

    thal_cols = np.flatnonzero(lab_of["thalamus"] > 0)
    return dict(shape=shape, affine=aff, idx=idx, ijk=ijk, box_lo=lo, box_hi=hi, mni_lo=m0, mni_hi=m1,
                nuis={"wm": fl(wm), "csf": fl(csf), "brain": fl(brain)[::8]}, rois=rois,
                lab_of=lab_of, side_of=side_of, thal_cols=thal_cols, report=report)


def averaging_matrix(V, part):
    """Sparse [n_part_voxels, n_roi_of_part]; column r averages ROI r (equal weights)."""
    sel = [(j, cols) for j, (_, p, cols) in enumerate(V["rois"]) if p == part]
    r = np.concatenate([cols for _, cols in sel])
    c = np.concatenate([np.full(cols.size, i) for i, (_, cols) in enumerate(sel)])
    w = np.concatenate([np.full(cols.size, 1.0 / cols.size) for _, cols in sel])
    A = sparse.csr_matrix((w, (r, c)), shape=(V["idx"][part].size, len(sel)))
    return A, np.array([j for j, _ in sel])


def read_header(f, shape):
    h = f.read(352)
    if struct.unpack("<i", h[:4])[0] != 348:
        raise IOError("not a little-endian NIfTI-1 header")
    dim = struct.unpack("<8h", h[40:56])
    dtype = struct.unpack("<h", h[70:72])[0]
    off = int(struct.unpack("<f", h[108:112])[0])
    if dim[0] != 4 or tuple(dim[1:4]) != tuple(shape) or dim[4] != TPS or dtype != 4 or off < 352:
        raise IOError(f"unexpected header: dim={dim} datatype={dtype} vox_offset={off}")
    if off > 352:
        f.read(off - 352)                                           # header extensions


def stream(path, shape):
    """Yield (t, v) for the 750 volumes of a session; v is a flat int16 view, reused between yields."""
    nb = int(np.prod(shape)) * 2
    buf = bytearray(nb)
    mv = memoryview(buf)
    v = np.frombuffer(buf, "<i2")
    with gzip.open(path, "rb") as f:
        read_header(f, shape)
        for t in range(TPS):
            got = 0
            while got < nb:
                n = f.readinto(mv[got:])
                if not n:
                    raise IOError(f"{path}: short read at volume {t}")
                got += n
            yield t, v


def npy_header(shape, dtype):
    b = io.BytesIO()
    np.lib.format.write_array_header_1_0(b, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
                                             "fortran_order": False, "shape": tuple(int(x) for x in shape)})
    return b.getvalue()


def session_stats(B, A=None):
    """B [750, n] int16 -> (mu, sd) float64 [n], and ROI means [750, n_roi] of the z-scored columns."""
    n = B.shape[1]
    mu, sd = np.empty(n), np.empty(n)
    roi = np.zeros((A.shape[1], B.shape[0])) if A is not None else None
    for c0 in range(0, n, CHUNK):                                   # float32 blocks, float64 sums:
        X = B[:, c0:c0 + CHUNK].astype(np.float32)                  # keeps the worker small (commit
        m = X.mean(0, dtype=np.float64)                             # limit)
        X -= m.astype(np.float32)
        s = np.sqrt((X * X).mean(0, dtype=np.float64))              # population SD (ddof = 0)
        mu[c0:c0 + CHUNK], sd[c0:c0 + CHUNK] = m, s
        if A is not None:
            X /= np.where(s > 0, s, 1.0)                            # sd == 0 -> z = 0
            roi += A[c0:c0 + CHUNK].T @ X.T
    return mu, sd, (roi.T if A is not None else None)


def build(subj):
    C.F1MM_CACHE.mkdir(parents=True, exist_ok=True)
    C.F1MM_LOGS.mkdir(parents=True, exist_ok=True)
    log = open(C.F1MM_LOGS / f"build_cache_{subj}.log", "a", buffering=1)
    say = lambda s: log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {subj}  {s}\n")
    finals = ["meta.npz", "stats.npz", "roimeans.npy", "nuisance.npy", "box_raw.npy", "cortex_raw.npy", "thal_z.npy"]
    if all(F.path(subj, f).exists() for f in finals):
        say("already complete — nothing to do")
        return f"{subj}: already complete"
    try:
        t_start = time.time()
        nsess = C.F1MM_SESSIONS[subj]
        bdir = C.f1mm_betas_dir(subj)
        files = [bdir / f"betas_session{s:02d}.nii.gz" for s in range(1, nsess + 1)]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing sessions: {missing}")
        V = voxel_sets(subj)
        T = F.trials(subj)
        n_trials = T["img"].size
        assert n_trials == nsess * TPS
        Abox, rbox = averaging_matrix(V, "box")
        Actx, rctx = averaging_matrix(V, "cortex")
        n_roi = len(V["rois"])
        nb, nc, nt = V["idx"]["box"].size, V["idx"]["cortex"].size, V["thal_cols"].size
        keep, _ = F.complete_rows(T)
        say(f"start v{VERSION}: {nsess} sessions, {n_trials} trials, {keep.size} complete images | box {nb} "
            f"(ijk {V['box_lo'].tolist()}..{V['box_hi'].tolist()}) cortex {nc} thal {nt} | {n_roi} ROI means | "
            f"WM {V['nuis']['wm'].size} CSF {V['nuis']['csf'].size} brain {V['nuis']['brain'].size}")
        for line in V["report"]:
            say("  hemi " + line)

        # meta: everything needed to interpret the arrays, written first (it is deterministic)
        rp = np.cumsum([0] + [c.size for _, _, c in V["rois"]])
        np.savez(F.path(subj, "meta.npz"), version=VERSION, subj=subj, shape=np.array(V["shape"]),
                 affine=V["affine"], box_ijk=V["ijk"]["box"], cortex_ijk=V["ijk"]["cortex"],
                 box_lo=V["box_lo"], box_hi=V["box_hi"], mni_brick_lo=V["mni_lo"], mni_brick_hi=V["mni_hi"],
                 thal_cols=V["thal_cols"], thal_label=V["lab_of"]["thalamus"][V["thal_cols"]],
                 thal_side=V["side_of"]["thalamus"][V["thal_cols"]],
                 box_thal_label=V["lab_of"]["thalamus"], box_thal_side=V["side_of"]["thalamus"],
                 atlases=np.array(ATLASES), cortex_label=np.stack([V["lab_of"][a] for a in ATLASES], 1),
                 cortex_side=np.stack([V["side_of"][a] for a in ATLASES], 1),
                 roi_names=np.array([n for n, _, _ in V["rois"]]),
                 roi_part=np.array([p for _, p, _ in V["rois"]]),
                 roi_nvox=np.array([c.size for _, _, c in V["rois"]]),
                 roi_cols=np.concatenate([c for _, _, c in V["rois"]]), roi_ptr=rp,
                 nuisance_names=np.array(["wm_eroded2", "ventricles_eroded1", "brainmask_1in8"]),
                 nuisance_nvox=np.array([V["nuis"][k].size for k in ("wm", "csf", "brain")]),
                 scale=C.F1MM_SCALE, hemi_report=np.array(V["report"]),
                 source_bytes=np.array([p.stat().st_size for p in files]),
                 **{f"trial_{k}": v for k, v in T.items()})

        # raw arrays: hand-written .npy header + sequential appends (never open_memmap for writing)
        parts = {"box": (nb, np.int16), "cortex": (nc, np.int16), "thal_z": (nt, np.float32)}
        fh, done = {}, nsess
        for name, (ncol, dt) in parts.items():
            p = F.path(subj, f"{name}{'_raw' if name != 'thal_z' else ''}.npy.part")
            hdr = npy_header((n_trials, ncol), dt)
            rowb = ncol * np.dtype(dt).itemsize
            if p.exists():
                with open(p, "rb") as f:
                    ok = f.read(len(hdr)) == hdr
                rows = (p.stat().st_size - len(hdr)) // rowb if ok else 0
            if not p.exists() or not ok:
                with open(p, "wb") as f:
                    f.write(hdr)
                rows = 0
            done = min(done, rows // TPS)
            fh[name] = (p, len(hdr), rowb)
        while done > 0 and not F.path(subj, f"side_s{done:02d}.npz").exists():
            done -= 1
        for s in range(1, done + 1):
            if not F.path(subj, f"side_s{s:02d}.npz").exists():
                done = s - 1
                break
        files_open = {}
        for name, (p, hl, rowb) in fh.items():
            f = open(p, "r+b")
            f.truncate(hl + done * TPS * rowb)
            f.seek(hl + done * TPS * rowb)
            files_open[name] = f
        if done:
            say(f"resuming after session {done}")

        ib, ic = V["idx"]["box"], V["idx"]["cortex"]
        nidx = [V["nuis"][k] for k in ("wm", "csf", "brain")]
        nbuf = [np.empty(i.size, np.int16) for i in nidx]
        Bb = np.empty((TPS, nb), np.int16)
        Bc = np.empty((TPS, nc), np.int16)
        def one_session(s):
            t0 = time.time()
            nu = np.zeros((TPS, 3))
            for t, v in stream(files[s - 1], V["shape"]):
                np.take(v, ib, out=Bb[t])
                np.take(v, ic, out=Bc[t])
                for j in range(3):
                    np.take(v, nidx[j], out=nbuf[j])
                    nu[t, j] = nbuf[j].sum(dtype=np.int64)
            t1 = time.time()
            mub, sdb, rmb = session_stats(Bb, Abox)
            muc, sdc, rmc = session_stats(Bc, Actx)
            zt = ((Bb[:, V["thal_cols"]] - mub[V["thal_cols"]]) / np.where(sdb[V["thal_cols"]] > 0, sdb[V["thal_cols"]], 1.0)).astype(np.float32)
            rm = np.zeros((TPS, n_roi), np.float32)
            rm[:, rbox], rm[:, rctx] = rmb, rmc
            nu /= np.array([i.size for i in nidx]) * C.F1MM_SCALE
            for name, arr in (("box", Bb), ("cortex", Bc), ("thal_z", zt)):
                f = files_open[name]
                f.write(memoryview(np.ascontiguousarray(arr)))
                f.flush()
                os.fsync(f.fileno())
            np.savez(F.path(subj, f"side_s{s:02d}.npz"), box_mu=mub.astype(np.float32), box_sd=sdb.astype(np.float32),
                     cortex_mu=muc.astype(np.float32), cortex_sd=sdc.astype(np.float32),
                     roimeans=rm, nuisance=nu.astype(np.float32))
            return t0, t1
        times = []
        for s in range(done + 1, nsess + 1):
            start = {name: f.tell() for name, f in files_open.items()}
            for attempt in range(1, 61):
                try:
                    t0, t1 = one_session(s)
                    break
                except MemoryError:
                    for name, f in files_open.items():
                        f.truncate(start[name])
                        f.seek(start[name])
                    say(f"s{s:02d}: MemoryError (system commit limit) - retry {attempt}/60 in 60 s")
                    gc.collect()
                    time.sleep(60)
            else:
                raise MemoryError(f"session {s}: still out of memory after 60 retries")
            times.append(time.time() - t0)
            eta = np.mean(times[-5:]) * (nsess - s) / 60
            say(f"s{s:02d}/{nsess}  {times[-1]:5.1f} s (stream {t1 - t0:4.1f}, stats {time.time() - t1:4.1f})  ETA {eta:5.1f} min")
        for f in files_open.values():
            f.close()

        # finalise: merge side files, rename parts
        S = [np.load(F.path(subj, f"side_s{s:02d}.npz")) for s in range(1, nsess + 1)]
        np.savez(F.path(subj, "stats.npz"), **{k: np.stack([d[k] for d in S]) for k in
                                                ("box_mu", "box_sd", "cortex_mu", "cortex_sd")})
        np.save(F.path(subj, "roimeans.npy"), np.concatenate([d["roimeans"] for d in S]))
        np.save(F.path(subj, "nuisance.npy"), np.concatenate([d["nuisance"] for d in S]))
        for d in S:
            d.close()
        for name, (p, _, _) in fh.items():
            os.replace(p, Path(str(p)[:-5]))
        for s in range(1, nsess + 1):
            F.path(subj, f"side_s{s:02d}.npz").unlink()
        say(f"DONE in {(time.time() - t_start) / 60:.1f} min")
        return f"{subj}: done"
    except Exception:
        say("ERROR\n" + traceback.format_exc())
        return f"{subj}: ERROR (see log)"
    finally:
        log.close()


def verify(subj, sess):
    """Stream one session with this reader and compare EVERY volume with nibabel; time the gathers."""
    p = C.f1mm_betas_dir(subj) / f"betas_session{sess:02d}.nii.gz"
    img = nib.load(str(p), keep_file_open=True)
    shape = img.shape[:3]
    V = voxel_sets(subj)
    print(f"{subj} s{sess:02d}: shape {img.shape}, box {V['idx']['box'].size}, cortex {V['idx']['cortex'].size}, "
          f"thal {V['thal_cols'].size}, ROIs {len(V['rois'])}")
    for line in V["report"]:
        print("  hemi", line)
    names = [n for n, _, _ in V["rois"]]
    print("  ROI sample:", names[:4], "...", names[-3:])
    sets = [V["idx"]["box"], V["idx"]["cortex"]] + [V["nuis"][k] for k in ("wm", "csf", "brain")]
    bufs = [np.empty(i.size, np.int16) for i in sets]
    bad, tg, ts, tn = 0, 0.0, 0.0, 0.0
    t0 = time.time()
    it = stream(p, shape)
    while True:
        a = time.time()
        try:
            t, v = next(it)
        except StopIteration:
            break
        b = time.time()
        for i, o in zip(sets, bufs):
            np.take(v, i, out=o)
        c = time.time()
        ref = np.asarray(img.dataobj[..., t])
        d = time.time()
        if ref.dtype != np.int16 or not np.array_equal(v.reshape(shape, order="F"), ref):
            bad += 1
        ts, tg, tn = ts + b - a, tg + c - b, tn + d - c
    print(f"volumes differing from nibabel: {bad} of {TPS}   (nibabel dtype {ref.dtype})")
    print(f"time: my stream {ts:.1f} s, gathers {tg:.1f} s, nibabel {tn:.1f} s, total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--verify" in a:
        s = next(x for x in a if x.startswith("subj"))
        n = [int(x) for x in a if x.isdigit()]
        verify(s, n[0] if n else 1)
        sys.exit()
    subs = list(C.F1MM_SESSIONS) if "--all" in a else [x for x in a if x.startswith("subj")]
    subs.sort(key=lambda s: (-C.F1MM_SESSIONS[s], s))
    W = int(a[a.index("--workers") + 1]) if "--workers" in a else 1
    print(time.strftime("%H:%M:%S"), "building", subs, "workers", W, flush=True)
    if W > 1:
        with multiprocessing.Pool(W, maxtasksperchild=1) as P:
            for r in P.imap_unordered(build, subs):
                print(time.strftime("%H:%M:%S"), r, flush=True)
    else:
        for s in subs:
            print(time.strftime("%H:%M:%S"), build(s), flush=True)
