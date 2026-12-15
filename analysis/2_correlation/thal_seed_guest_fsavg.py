"""Coupling of each thalamic region with every vertex of the cortex (Figure 1A, Supplementary Figure 1).

    python analysis/2_correlation/thal_seed_guest_fsavg.py --all          all 8 participants (~1 h each)
    python analysis/2_correlation/thal_seed_guest_fsavg.py --group        the group file
    python analysis/2_correlation/thal_seed_guest_fsavg.py --render       Figure 1A flat-map inputs -> render_diff.npz
    python analysis/2_correlation/thal_seed_guest_fsavg.py subj05 --validate

Source = the mean of a thalamic region's z-scored voxels (LGN, vPul, dlPul, dmPul, SC; both hemispheres, left, right);
target = every fsaverage vertex (NSD's fsaverage betas). Different-trial correlation: source and target from different
presentations of the same image, Pearson correlation across images, averaged over the 6 ordered pairs.
Reliability: the correlation is a mean of per-image terms, so its bootstrap standard error over images has a closed
form (SD of the terms / sqrt(number of images)); a vertex is reliable in a participant when r > 1.645 SE (95 %,
one-sided). --validate compares the closed form with 1000 real bootstrap resamples. The group map (Figure 1A) is the
mean r of the 8 participants at the vertices reliable in at least 5 of them (Guest et al., 2026).
Output  {OUT}/guest_fsavg/{subj}_guest.npz (r, SE, reliable), {subj}_seeds.npz (source signals), group_guest.npz
"""
import os, sys, time, numpy as np
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C, f1mm as F
import warnings; warnings.filterwarnings('ignore')

NV, N_REPS, INT_SCALE = 163842, 3, 1000.0
CRIT = 1.645                              # 95% one-sided
FSAVG = str(C.FSAVG_BETAS)
OUT = str(C.F1MM_OUT / 'guest_fsavg')
VB = int(os.environ.get('VBLOCK', 2000))   # vertices per block (memory)
ALL = ['subj%02d' % i for i in range(1, 9)]


def get_seeds(subj):
    """[15, K, 3] thalamic seeds (5 subregions x {both, L, R}) from the func1mm cache, plus the
    nsd_id of each of the K complete images (the key used to align the fsaverage rows)."""
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, subj + '_seeds.npz')
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return (z['S'], [str(x) for x in z['labels']], int(z['n_images']), z['nvox'], z['r01'],
                z['nsd_id'])
    Z, lab, side = F.thal_z(subj)
    T = F.trials(subj)
    keep, rows = F.complete_rows(T)
    S, labels, nvox, r01 = [], [], [], []
    for k, nm in C.THAL_NAMES.items():
        for tag, sel in (('both', lab == k), ('L', (lab == k) & (side == -1)), ('R', (lab == k) & (side == 1))):
            x = Z[:, sel].mean(1)[rows]                               # [K, 3]
            S.append(x); labels.append('%s_%s' % (nm, tag)); nvox.append(int(sel.sum()))
            r01.append(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    S = np.stack(S).astype(np.float32)                                 # [15, K, 3]
    nsd_id = T['nsd_id'][rows[:, 0]]
    np.savez(p, S=S, labels=np.array(labels), nvox=np.array(nvox), r01=np.array(r01),
             n_images=keep.size, nsd_id=nsd_id, subj=subj, space='func1mm')
    return S, labels, keep.size, np.array(nvox), np.array(r01), nsd_id


def fsavg_order(subj, hemi, nsd_id):
    """Row order that puts the fsaverage array's images in the cache's order (None = identical)."""
    m = np.load(os.path.join(FSAVG, '%s_%s_fsaverage_meta.npz' % (subj, hemi)))
    fs = m['nsd_id'].astype(np.int64) - 1        # fsaverage meta: 1-based (subjectim); cache: 0-based
    if fs.shape == nsd_id.shape and np.array_equal(fs, nsd_id):
        return None
    pos = {int(v): i for i, v in enumerate(fs)}
    missing = [int(v) for v in nsd_id if int(v) not in pos]
    if missing:
        raise RuntimeError('%s %s: %d cache images absent from fsaverage' % (subj, hemi, len(missing)))
    return np.array([pos[int(v)] for v in nsd_id])


def run(subj, validate=False):
    """The different-trial correlation of every thalamic source with every fsaverage vertex, in one pass over the
    fsaverage arrays: source presentation A vs cortex presentation B != A, mean of the 6 ordered pairs, with the
    closed-form bootstrap SE (r is a sample mean of per-image terms q)."""
    out_p = os.path.join(OUT, subj + '_guest.npz')
    if os.path.exists(out_p) and not validate:
        print('%s: already done - SKIP' % subj, flush=True); return
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    S, LABELS, K, nvox, r01, NSD_ID = get_seeds(subj)
    nC = len(LABELS)
    X = S.transpose(1, 0, 2).astype(np.float64)                  # [K, 15, 3]
    unit = lambda a, ax: a / np.maximum(np.linalg.norm(a, axis=ax, keepdims=True), 1e-12)
    Xd = unit(X - X.mean(0, keepdims=True), 0)                  # per presentation, over images
    Wd = np.stack([Xd.sum(2) - Xd[:, :, B] for B in range(N_REPS)], 1).transpose(2, 1, 0)
    Wd = np.ascontiguousarray(Wd, dtype=np.float32)              # [15, 3, K]
    print('%s: K=%d, %d sources, seeds ready [%.1f min]' % (subj, K, nC, (time.time()-t0)/60), flush=True)

    KINDS = ('diff',)                                            # kept as an axis so readers index kinds.index('diff')
    R = np.zeros((1, nC, 2 * NV), np.float32)
    SE = np.zeros((1, nC, 2 * NV), np.float32)
    val = None
    for hi, hemi in enumerate(('lh', 'rh')):
        arr = np.load(os.path.join(FSAVG, '%s_%s_fsaverage_reps.npy' % (subj, hemi)),
                      mmap_mode='r')
        order = fsavg_order(subj, hemi, NSD_ID)
        ok = arr.shape[0] == NV and arr.shape[2] == N_REPS and (order is not None or arr.shape[1] == K)
        assert ok, '%s vs K=%d' % (arr.shape, K)
        th = time.time()
        for v0 in range(0, NV, VB):
            v1 = min(v0 + VB, NV)
            Y0 = np.asarray(arr[v0:v1], np.float32) / INT_SCALE  # [nv, K, 3]
            if order is not None:
                Y0 = Y0[:, order]
            sl = slice(hi * NV + v0, hi * NV + v1)
            Y = Y0 - Y0.mean(1, keepdims=True)                     # centred, unit norm over images, per presentation
            Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
            for c in range(nC):
                # einsum contracts the presentation axis directly into [nv, K]; the obvious
                # broadcast-and-sum materialises [nv, K, 3] once per source
                q = np.einsum('vib,bi->vi', Y, Wd[c], optimize=True) * (K / 6.0)
                R[0, c, sl] = q.mean(1)
                SE[0, c, sl] = q.std(1) / np.sqrt(K)
                if validate and val is None and c == nC - 1:
                    val = _validate(q[:min(600, q.shape[0])], K)
                del q
            del Y
            del Y0
            if (v0 // VB) % 20 == 0:
                print('  %s %6d/%d  %5.1f min' % (hemi, v1, NV, (time.time()-th)/60), flush=True)
        print('  %s done %.1f min' % (hemi, (time.time()-th)/60), flush=True)

    reliable = R > CRIT * np.maximum(SE, 1e-12)
    np.savez_compressed(out_p, r=R, se_boot=SE, reliable=reliable, kinds=np.array(KINDS),
                        seeds=np.array(LABELS), nvox=nvox, r01=r01, n_images=K, subj=subj, crit=CRIT,
                        nverts=np.array([NV, NV]), space='func1mm->fsaverage(direct)')
    print('%s: DONE %.1f min' % (subj, (time.time()-t0)/60))
    for c, lab in enumerate(LABELS):
        if lab.endswith('_both'):
            print('   %-12s mean r %+.5f  reliable %.2f%%' % (lab, R[0, c].mean(), 100 * reliable[0, c].mean()),
                  flush=True)
    if val:
        print('   BOOTSTRAP CHECK (%d vertices, %d resamples): closed-form SE vs empirical SE '
              'corr %.6f, median ratio %.4f;  closed-form 5th pct vs empirical, median '
              'abs diff %.2e' % val, flush=True)


def _validate(q, K, B=1000, seed=0):
    """genuine multinomial bootstrap on a vertex subset, vs the closed form"""
    rng = np.random.default_rng(seed)
    se_cf = q.std(1) / np.sqrt(K)
    r_cf = q.mean(1)
    boots = np.empty((B, q.shape[0]), np.float64)
    for b in range(B):
        c = rng.multinomial(K, np.full(K, 1.0 / K))
        boots[b] = (q * c).sum(1) / K
    se_emp = boots.std(0)
    p5_emp = np.percentile(boots, 5, axis=0)
    p5_cf = r_cf - CRIT * se_cf
    return (q.shape[0], B, float(np.corrcoef(se_cf, se_emp)[0, 1]),
            float(np.median(se_cf / np.maximum(se_emp, 1e-12))),
            float(np.median(np.abs(p5_cf - p5_emp))))


def group():
    Rs, Rel, subs, LAB = [], [], [], None
    for s in ALL:
        p = os.path.join(OUT, s + '_guest.npz')
        if not os.path.exists(p):
            print('%s: missing - skipped' % s); continue
        z = np.load(p, allow_pickle=True)
        lab = [str(x) for x in z['seeds']]
        if LAB is None: LAB = lab
        elif lab != LAB: raise RuntimeError('%s config order differs' % s)
        k = [str(x) for x in z['kinds']].index('diff')
        Rs.append(z['r'][k:k + 1]); Rel.append(z['reliable'][k:k + 1]); subs.append(s)   # [1 kind, 15, 2NV]
    Rsub = np.stack(Rs); Relsub = np.stack(Rel)
    NS = len(subs); MAJ = NS // 2 + 1
    mean_r = Rsub.mean(0)
    nrel = Relsub.sum(0).astype(np.int8)
    mask = nrel >= MAJ
    np.savez_compressed(os.path.join(OUT, 'group_guest.npz'), Rsub=Rsub.astype(np.float32),
                        mean_r=mean_r.astype(np.float32), nrel=nrel, guest_mask=mask,
                        seeds=np.array(LAB), subjects=np.array(subs), majority=MAJ, crit=CRIT)
    print('\nGUEST FORMAT, computed directly in fsaverage, %d subjects (majority >= %d):' % (NS, MAJ))
    print('%-6s %-12s %10s %8s %14s %14s' % ('kind', 'config', 'vertices', '%cortex', 'mean r in mask', 'max mean r'))
    for k, kind in enumerate(('diff',)):
        for c, lab in enumerate(LAB):
            if not lab.endswith('_both'): continue
            m = mask[k, c]
            print('%-6s %-12s %10d %7.2f%% %+14.5f %+14.5f'
                  % (kind, lab, int(m.sum()), 100 * m.mean(),
                     mean_r[k, c][m].mean() if m.any() else np.nan, mean_r[k, c].max()))


def render(kind="diff"):  # kind: name of the output file only
    """group inputs for the Figure 1A flat maps -> guest_fsavg/render_{kind}.npz (the pycortex side reads this small file)."""
    from scipy import stats
    KI = 0                                                     # the group file holds the diff kind only
    D = C.F1MM_OUT / "guest_fsavg"
    Z = np.load(D / "group_guest.npz", allow_pickle=True)
    labels = [str(x) for x in Z["seeds"]]
    keep = [i for i, s in enumerate(labels) if s.endswith("_both")]
    Rk = np.asarray(Z["Rsub"][:, KI][:, keep], np.float32)
    t = np.zeros((len(labels), Rk.shape[2]), np.float32)
    sig = np.zeros(t.shape, bool)
    tk, pk = stats.ttest_1samp(Rk, 0.0, axis=0)
    for j, i in enumerate(keep):
        t[i] = np.nan_to_num(tk[j])
        f = np.nan_to_num(pk[j], nan=1.0); o = np.argsort(f); m = f.size
        q = np.empty(m); q[o] = np.minimum.accumulate((f[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        sig[i] = q < 0.05
    np.savez(D / f"render_{kind}.npz", seeds=Z["seeds"], subjects=Z["subjects"],
             mean_r=Z["mean_r"][KI].astype(np.float32), nrel=Z["nrel"][KI], guest_mask=Z["guest_mask"][KI],
             t=t, sig=sig, kind=kind)
    print(f"render_{kind}.npz written ({len(keep)} bilateral seeds tested)")


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x.startswith('subj')]
    if '--group' in sys.argv:
        group()
    elif '--render' in sys.argv:
        render()
    else:
        for s in (ALL if ('--all' in sys.argv or not a) else a):
            run(s, validate='--validate' in sys.argv)
