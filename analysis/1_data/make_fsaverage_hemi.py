"""NSD's fsaverage betas as one array per participant and hemisphere.

    python analysis/1_data/make_fsaverage_hemi.py --all
    python analysis/1_data/make_fsaverage_hemi.py subj05 [lh|rh]

Input   NSD's betas on fsaverage (nsddata_betas/ppdata/{subj}/fsaverage/betas_fithrf_GLMdenoise_RR, .mgh per session)
Output  {NSD}/derivatives/fsaverage_betas/{subj}_{hemi}_fsaverage_reps.npy   [163842 vertices, n_images, 3] int16
        (z-scored within each session, x 1000), and {subj}_{hemi}_fsaverage_meta.npz (image ids).
Images seen three times are kept, with their three presentations. The output is written sequentially in vertex
blocks, so the memory use stays small.
"""
import sys, os, gc, time, csv, h5py, numpy as np, scipy.io as sio
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
import warnings; warnings.filterwarnings('ignore')

FS       = str(C.NSD / 'nsddata' / 'freesurfer')
SURFROOT = str(C.NSD / 'nsddata_betas' / 'ppdata')
OUTROOT  = str(C.FSAVG_BETAS)
NSESS    = {'subj01': 40, 'subj02': 40, 'subj03': 32, 'subj04': 30,
            'subj05': 40, 'subj06': 32, 'subj07': 40, 'subj08': 30}
NVERT_FS = 163842
N_REPS, TPS, BETA_SCALE, INT_SCALE = 3, 750, 300.0, 1000.0
MGH_HEADER = 284             # MGH data starts here; a 16-byte footer follows the data
MIN_FREE_RAM_GB  = 3.0       # refuse to start below this
MIN_FREE_DISK_GB = 25.0
BUFFER_FRACTION  = 0.35      # of currently-available RAM


def avail_ram_gb():
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 1e9
    except Exception:
        return 8.0


def free_disk_gb(path):
    try:
        import shutil; return shutil.disk_usage(path).free / 1e9
    except Exception:
        return 1e9


# ---------------------------------------------------------------- sources

def official_path(subj, hemi, ss):
    return (rf'{SURFROOT}\{subj}\fsaverage\betas_fithrf_GLMdenoise_RR'
            rf'\{hemi}.betas_session{ss:02d}.mgh')


def native_path(subj, hemi, ss):
    return (rf'{SURFROOT}\{subj}\nativesurface\betas_fithrf_GLMdenoise_RR'
            rf'\{hemi}.betas_session{ss:02d}.hdf5')


def have_sessions(subj, hemi, which):
    f = official_path if which == 'official' else native_path
    return [s for s in range(1, NSESS[subj] + 1) if os.path.exists(f(subj, hemi, s))]


def pick_source(subj, hemi, requested):
    """Return 'official' or 'native' - whichever is COMPLETE, preferring official."""
    n = NSESS[subj]
    if requested in ('official', 'native'):
        return requested if len(have_sessions(subj, hemi, requested)) == n else None
    if len(have_sessions(subj, hemi, 'official')) == n:
        return 'official'
    if len(have_sessions(subj, hemi, 'native')) == n:
        return 'native'
    return None


def check_mgh(subj, hemi, ss):
    """Validate the MGH header matches the fsaverage surface layout we assume."""
    h = np.fromfile(official_path(subj, hemi, ss), dtype='>i4', count=7)
    W, H, D, F, T = int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5])
    if not (W == NVERT_FS and H == 1 and D == 1 and F == TPS and T == 3):
        raise ValueError(f'{subj}/{hemi} s{ss}: unexpected MGH header '
                         f'W={W} H={H} D={D} nframes={F} type={T}')


def load_index(subj, hemi, n_native):
    """fsaverage vertex -> native vertex, 0-based. Index is ALWAYS 1-based in the file; verified
    against NSD's own fsaverage betas on subj05 (corr 1.00000000 vs 0.67 for 0-based)."""
    p = rf'{FS}\{subj}\surf\{hemi}.orig_to_fsaverage.mat'
    try:
        ix = sio.loadmat(p)['validix'].ravel().astype(np.int64)     # classic .mat (e.g. subj01)
    except NotImplementedError:
        with h5py.File(p, 'r') as f:                                # MATLAB v7.3 (e.g. subj05)
            ix = np.array(f['validix']).ravel().astype(np.int64)
    ix -= 1
    if ix.min() < 0 or ix.max() >= n_native:
        raise ValueError(f'{subj}/{hemi}: index range [{ix.min()},{ix.max()}] vs n_native {n_native}')
    return ix


def read_block(subj, hemi, ss, src, v0, v1, ix):
    """One session's z-scored betas for fsaverage vertices [v0, v1) -> float32 [750, v1-v0]."""
    if src == 'official':
        mm = np.memmap(official_path(subj, hemi, ss), dtype='>f4', mode='r',
                       offset=MGH_HEADER, shape=(TPS, NVERT_FS))
        Y = np.asarray(mm[:, v0:v1], np.float32)      # already fsaverage; no mapping, no /300
        del mm
    else:
        with h5py.File(native_path(subj, hemi, ss), 'r') as f:
            Yfull = np.asarray(f['betas'][:], np.float32) / BETA_SCALE
        Y = Yfull[:, ix[v0:v1]].copy(); del Yfull
    Y -= Y.mean(0)
    sd = Y.std(0); sd[sd == 0] = 1.0
    Y /= sd
    return Y


def trial_map(nsess):
    MO = sio.loadmat(str(C.EXPDESIGN))['masterordering'].ravel() - 1
    img_of_trial = MO[:nsess * TPS]
    slot = np.full(img_of_trial.size, -1, np.int8); cnt = np.zeros(10000, np.int32)
    for t, im in enumerate(img_of_trial):
        if cnt[im] < N_REPS: slot[t] = cnt[im]
        cnt[im] += 1
    keep = np.nonzero(cnt >= N_REPS)[0]
    pos = -np.ones(10000, np.int64); pos[keep] = np.arange(keep.size)
    return img_of_trial, slot, keep, pos


def write_meta(subj, hemi, keep, K, src):
    ED = sio.loadmat(str(C.EXPDESIGN))
    nsd_id = ED['subjectim'][int(subj[-2:]) - 1, keep].astype(np.int32)
    is_shared = np.isin(nsd_id, ED['sharedix'].ravel())
    coco_id = np.full(K, -1, np.int64); coco_split = [''] * K
    try:
        by = {}
        with open(str(C.NSD / 'nsddata' / 'experiments' / 'nsd' / 'nsd_stim_info_merged.csv'),
                  newline='') as fh:
            for row in csv.DictReader(fh):
                by[int(row['nsdId'])] = (int(row['cocoId']), row['cocoSplit'])
        for i, nid in enumerate(nsd_id):
            hit = by.get(int(nid) - 1)                 # csv nsdId is 0-based, subjectim is 1-based
            if hit: coco_id[i], coco_split[i] = hit
    except Exception as e:
        print(f'    (coco lookup skipped: {e})', flush=True)
    np.savez(rf'{OUTROOT}\{subj}_{hemi}_fsaverage_meta.npz',
             image_slot=(keep + 1).astype(np.int32), nsd_id=nsd_id, coco_id=coco_id,
             coco_split=np.array(coco_split), is_shared=is_shared,
             n_images=K, n_repeats=N_REPS, n_vertices=NVERT_FS, hemi=hemi, source=src,
             int_scale=INT_SCALE, dtype='int16',
             note='array[v,i,r] = int16/int_scale; per-session z-scored; column i is nsd_id[i]')
    return int(is_shared.sum()), int((coco_id > 0).sum())


def build(subj, hemi, requested='auto'):
    nsess = NSESS[subj]
    src = pick_source(subj, hemi, requested)
    if src is None:
        no = (f'{len(have_sessions(subj, hemi, "official"))}/{nsess} official, '
              f'{len(have_sessions(subj, hemi, "native"))}/{nsess} native')
        print(f'  {subj}/{hemi}: no COMPLETE source ({no}) - SKIP'); return
    os.makedirs(OUTROOT, exist_ok=True)
    out = rf'{OUTROOT}\{subj}_{hemi}_fsaverage_reps.npy'
    if os.path.exists(out) and os.path.exists(rf'{OUTROOT}\{subj}_{hemi}_fsaverage_meta.npz'):
        print(f'  {subj}/{hemi}: already built - SKIP'); return

    img_of_trial, slot, keep, pos = trial_map(nsess)
    K = keep.size
    need_gb = NVERT_FS * K * N_REPS * 2 / 1e9
    ram, disk = avail_ram_gb(), free_disk_gb(OUTROOT)
    if ram < MIN_FREE_RAM_GB:
        print(f'  ABORT: only {ram:.1f} GB RAM available (need >{MIN_FREE_RAM_GB})'); return
    if disk < need_gb + MIN_FREE_DISK_GB:
        print(f'  ABORT: only {disk:.0f} GB disk free, need {need_gb:.1f}+{MIN_FREE_DISK_GB}'); return

    ix = None
    if src == 'official':
        check_mgh(subj, hemi, 1)
    else:
        with h5py.File(native_path(subj, hemi, 1), 'r') as f:
            n_native = f['betas'].shape[1]
        ix = load_index(subj, hemi, n_native)

    vblock = int(max(4000, min(NVERT_FS, (ram * BUFFER_FRACTION * 1e9) / (K * N_REPS * 2))))
    nblk = -(-NVERT_FS // vblock)
    print(f'  {subj}/{hemi}: [{NVERT_FS}, {K}, {N_REPS}] int16 = {need_gb:.1f} GB  '
          f'source={src.upper()}', flush=True)
    print(f'    RAM avail {ram:.1f} GB -> vblock {vblock} ({vblock*K*N_REPS*2/1e9:.1f} GB buffer), '
          f'{nblk} blocks x {nsess} sessions', flush=True)

    t0 = time.time()
    tmp = out + '.part'
    with open(tmp, 'wb') as fo:
        np.lib.format.write_array_header_1_0(
            fo, {'descr': np.lib.format.dtype_to_descr(np.dtype(np.int16)),
                 'fortran_order': False, 'shape': (NVERT_FS, K, N_REPS)})
        for bi, v0 in enumerate(range(0, NVERT_FS, vblock)):
            v1 = min(v0 + vblock, NVERT_FS)
            buf = np.zeros((v1 - v0, K, N_REPS), np.int16)
            for ss in range(1, nsess + 1):
                Y = read_block(subj, hemi, ss, src, v0, v1, ix)
                s0 = (ss - 1) * TPS
                for r in range(N_REPS):
                    m = np.where(slot[s0:s0 + TPS] == r)[0]
                    if m.size == 0: continue
                    cols = pos[img_of_trial[s0 + m]]; ok = cols >= 0
                    buf[:, cols[ok], r] = np.clip(np.round(Y[m[ok]] * INT_SCALE),
                                                  -32768, 32767).astype(np.int16).T
                del Y; gc.collect()
            fo.write(buf.tobytes())                 # sequential append - no page-cache build-up
            fo.flush(); os.fsync(fo.fileno())
            del buf; gc.collect()
            el = (time.time() - t0) / 60
            print(f'    block {bi+1}/{nblk}  vertices {v0}-{v1}  {el:.1f} min '
                  f'(eta {el/(bi+1)*(nblk-bi-1):.0f} min)  RAM avail {avail_ram_gb():.1f} GB', flush=True)
    os.replace(tmp, out)
    ns, nc = write_meta(subj, hemi, keep, K, src)
    print(f'  {subj}/{hemi}: DONE in {(time.time()-t0)/60:.1f} min  '
          f'({K} images, {ns} shared, {nc} coco ids, source={src}) -> {out}', flush=True)


if __name__ == '__main__':
    argv = sys.argv[1:]
    requested = 'auto'
    if '--source' in argv:
        i = argv.index('--source'); requested = argv[i + 1]; del argv[i:i + 2]
    a = [x for x in argv if not x.startswith('-')]
    subs = list(NSESS) if ('--all' in argv or not a) else a
    hemis = ['lh', 'rh']
    if a and a[-1] in ('lh', 'rh'):
        hemis = [a[-1]]; subs = a[:-1] or list(NSESS)
    print(f'RAM available {avail_ram_gb():.1f} GB   disk free {free_disk_gb(OUTROOT):.0f} GB   '
          f'source={requested}')
    for s in subs:
        for h in hemis:
            build(s, h, requested)
