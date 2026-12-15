"""LAION-fMRI: registration to MNI and the per-participant data used by the connective fields.

    python analysis/6_laion/laion_prep.py register sub-01   SynthMorph (Linux / WSL): T1w <-> NSD's MNI template
    python analysis/6_laion/laion_prep.py check    sub-01   registration check (moved T1w vs the template)
    python analysis/6_laion/laion_prep.py prep     sub-01   cortical areas, thalamic box, z-scored betas

* Betas: LAION-fMRI's GLMsingle single-trial estimates, native T1w space, 1.8 mm; trial labels from each session's
  trials table. Each voxel is z-scored within each session.
* Presentations: images seen at least four times; the first four presentations are used, so the different-trial
  correlation averages 12 ordered pairs of presentations, and the session-preserving shifts (shift_perms_R) rotate the
  image order within each session for each presentation.
* Areas: the dataset's own OPA, PPA, MPA (= RSC), face and body areas, and its retinotopic V1-hV4.
* MNI: the participant's T1w is registered to NSD's MNI template (mean T1 of the 8 NSD participants) with FreeSurfer's
  SynthMorph, once in each direction; maps are computed in native space and only the results are moved to MNI.
"""
import gzip, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd
from scipy.ndimage import map_coordinates

import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import config as C
import laion_common as CF                                # zn, pval, bh, group_prob, MNI grid, BOX, THAL

ROOT = Path(os.environ.get("LAION_ROOT", str(C.BASE / "LAION-fMRI")))     # data (bucket layout); e.g. on another drive
OUT = Path(os.environ.get("LAION_OUT", str(C.F1MM_OUT / "laion")))        # working files (~7.5 GB per participant)
R = 4
PAIRS = [(a, b) for a in range(R) for b in range(R) if a != b]
EARLY = ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4"]
SCENE = ["OPA", "PPA", "RSC"]
ROIS = {"OPA": ("place", "OPA"), "PPA": ("place", "PPA"), "RSC": ("place", "MPA"), "EBA": ("body", "EBA"),
        "FBA": ("body", "FBA"), "FFA-1": ("face", "FFA-1"), "FFA-2": ("face", "FFA-2"), "OFA": ("face", "OFA")}
ROIS.update({a: ("retinotopy", a) for a in EARLY})
MEAN_T1 = C.F1MM_OUT / "pulvinar_anat" / "mean_T1_mni.nii.gz"
log = CF.log
bh = CF.bh                                                # used by laion_cf.py


def read_voxels(path, ijk):
    """values of a (3-D or 4-D) .nii.gz at the voxel indices ijk [n, 3] -> [n, n_vol] float32, streaming one volume at a
    time. The header is read from the file itself (nibabel's in-memory header reports vox_offset 0)."""
    with gzip.open(str(path), "rb") as f:
        hdr = nib.Nifti1Header.from_fileobj(f)
        shp, dt, off = hdr.get_data_shape(), hdr.get_data_dtype(), int(hdr["vox_offset"])
        slope, inter = hdr.get_slope_inter()
        nvol = shp[3] if len(shp) > 3 else 1
        nb = int(np.prod(shp[:3])) * dt.itemsize
        lin = np.ravel_multi_index(np.asarray(ijk, np.int64).T, shp[:3], order="F")
        f.seek(off)
        out = np.empty((len(lin), nvol), np.float32)
        for k in range(nvol):
            out[:, k] = np.frombuffer(f.read(nb), dt)[lin]
    if slope is not None and np.isfinite(slope) and (slope != 1 or (inter or 0) != 0):
        out = out * slope + (inter or 0)
    return out


def sessions(s):
    """sessions with both the beta file and the trial table on disk."""
    d = ROOT / "derivatives" / "glmsingle-tedana" / s
    return sorted(p.name for p in d.glob("ses-*") if p_betas(s, p.name).exists() and p_trials(s, p.name).exists())


def p_betas(s, ses):
    return ROOT / f"derivatives/glmsingle-tedana/{s}/{ses}/func/{s}_{ses}_task-images_space-T1w_stat-effect_desc-SingletrialBetas_statmap.nii.gz"


def p_trials(s, ses):
    return ROOT / f"derivatives/glmsingle-tedana/{s}/{ses}/func/{s}_{ses}_task-images_desc-SingletrialBetas_trials.tsv"


def p_t1_orig(s):
    return ROOT / f"derivatives/anatomical/{s}/ses-PrismaAnat/anat/{s}_ses-PrismaAnat_space-T1w_T1w.nii.gz"


def p_t1(s):
    """the T1w (0.8 mm, 320^3) resampled to 1 mm (the grid SynthMorph expects) and skull-stripped with the dataset's
    brain mask, because NSD's MNI template (mean T1 of the 8 NSD participants) is skull-stripped; same world space."""
    out = OUT / f"{s}_T1w_1mm_brain.nii.gz"
    if not out.exists():
        from nibabel.processing import resample_to_output, resample_from_to
        OUT.mkdir(parents=True, exist_ok=True)
        t1 = resample_to_output(nib.load(str(p_t1_orig(s))), voxel_sizes=(1.0, 1.0, 1.0), order=1)
        mk = nib.load(str(p_t1_orig(s)).replace("_T1w.nii.gz", "_desc-brain_mask.nii.gz"))
        mk = resample_from_to(mk, t1, order=0)
        d = np.asarray(t1.dataobj, np.float32) * (np.asarray(mk.dataobj) > 0)
        nib.save(nib.Nifti1Image(d, t1.affine), str(out))
    return out


def beta_grid(s):
    """(shape, affine) of the 1.8 mm beta grid; cached in {OUT}/{s}_beta_grid.npz so analyses that start from the
    extracted arrays need no beta file."""
    cache = OUT / f"{s}_beta_grid.npz"
    if cache.exists():
        z = np.load(cache)
        return tuple(int(v) for v in z["shape"]), z["affine"]
    h = nib.load(str(p_betas(s, sessions(s)[0])))
    np.savez(cache, shape=np.array(h.shape[:3]), affine=h.affine)
    return h.shape[:3], h.affine


# ------------------------------------------------------------------------------------------------ registration
# SynthMorph runs in Linux. On Windows it is called through WSL: WSL_DISTRO (default: WSL's default distribution) and
# FREESURFER_HOME inside it (default /usr/local/freesurfer/7.4.1); on Linux the command runs directly.
FS_HOME = os.environ.get("FREESURFER_HOME_WSL", os.environ.get("FREESURFER_HOME", "/usr/local/freesurfer/7.4.1"))


def linux_cmd(cmd):
    if os.name != "nt":
        return ["bash", "-lc", cmd]
    distro = os.environ.get("WSL_DISTRO")
    return ["wsl.exe"] + (["-d", distro] if distro else []) + ["-e", "bash", "-lc", cmd]


def wsl(path):
    p = str(Path(path).resolve()).replace("\\", "/")
    return p if os.name != "nt" else "/mnt/" + p[0].lower() + p[2:]


def register(s):
    """two SynthMorph deformable registrations (CPU, WSL). Each writes the field + the moved image for validation."""
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("nat2mni", p_t1(s), MEAN_T1), ("mni2nat", MEAN_T1, p_t1(s))]      # (name, moving, fixed)
    for name, mov, fix in jobs:
        tr, moved = OUT / f"{s}_def_{name}.nii.gz", OUT / f"{s}_moved_{name}.nii.gz"
        if tr.exists():
            continue
        aff = OUT / f"{s}_aff_{name}.txt"
        cmd = (f"export FREESURFER_HOME={FS_HOME}; source $FREESURFER_HOME/SetUpFreeSurfer.sh >/dev/null; "
               f"mri_synthmorph -m affine -j 2 -t {wsl(aff)} {wsl(mov)} {wsl(fix)} && "
               f"mri_synthmorph -m deform -e 192 -j 2 -i {wsl(aff)} -t {wsl(tr)} -o {wsl(moved)} {wsl(mov)} {wsl(fix)}")
        # affine first, then deformable from it; output = full transform
        t0 = time.time()
        r = subprocess.run(linux_cmd(cmd), capture_output=True)
        log(f"  SynthMorph {name}: exit {r.returncode} [{(time.time() - t0) / 60:.1f} min] "
            f"{r.stderr.decode(errors='ignore').replace(chr(0), '')[-300:]}")
        if os.name == "nt":
            subprocess.run(["wsl.exe", "--shutdown"], capture_output=True)       # frees the VM's memory
    check_registration(s)


def load_field(path):
    im = nib.load(str(path))
    D = np.asarray(im.dataobj, np.float32).reshape(im.shape[:3] + (3,))
    return D, im.affine


def apply_field(field, pts):
    """SynthMorph displacement (RAS mm, fixed grid): fixed-space points -> moving-space points."""
    D, aff = field
    inv = np.linalg.inv(aff)
    vi = (pts @ inv[:3, :3].T + inv[:3, 3]).T
    d = np.stack([map_coordinates(D[..., k], vi, order=1, mode="nearest") for k in range(3)], 1)
    return pts + d


def resample_with(field, src, ref_shape, ref_aff, chunk=400_000):
    data = np.asanyarray(src.dataobj, np.float32)
    inv = np.linalg.inv(src.affine)
    ijk = np.indices(ref_shape).reshape(3, -1).T
    out = np.empty(ijk.shape[0], np.float32)
    for a in range(0, ijk.shape[0], chunk):
        w = ijk[a:a + chunk] @ ref_aff[:3, :3].T + ref_aff[:3, 3]
        q = apply_field(field, w)
        out[a:a + chunk] = map_coordinates(data, (q @ inv[:3, :3].T + inv[:3, 3]).T, order=1, mode="constant", cval=0)
    return out.reshape(ref_shape)


def check_registration(s):
    """my field reader must reproduce SynthMorph's own moved images, and native -> MNI -> native must round-trip."""
    res = {}
    for name, mov, fix in (("nat2mni", p_t1(s), MEAN_T1), ("mni2nat", MEAN_T1, p_t1(s))):
        f = nib.load(str(fix))
        X = resample_with(load_field(OUT / f"{s}_def_{name}.nii.gz"), nib.load(str(mov)), f.shape, f.affine)
        Y = np.asarray(nib.load(str(OUT / f"{s}_moved_{name}.nii.gz")).dataobj, np.float32)
        m = (X != 0) & (Y != 0)
        res[f"own_vs_synthmorph_{name}"] = float(np.corrcoef(X[m], Y[m])[0, 1])
        Fi = np.asarray(f.dataobj, np.float32)
        m2 = (X != 0) & (Fi > np.percentile(Fi, 30))
        res[f"moved_vs_fixed_{name}"] = float(np.corrcoef(X[m2], Fi[m2])[0, 1])
    a, b = load_field(OUT / f"{s}_def_mni2nat.nii.gz"), load_field(OUT / f"{s}_def_nat2mni.nii.gz")
    rng = np.random.default_rng(0)
    p = rng.uniform([-25, -40, -10], [25, -5, 25], (3000, 3))      # MNI points around the thalamus
    q = apply_field(a, apply_field(b, p))                          # MNI -> native -> MNI
    e = np.linalg.norm(q - p, axis=1)
    res["roundtrip_mm_median"], res["roundtrip_mm_p95"] = float(np.median(e)), float(np.percentile(e, 95))
    json.dump(res, open(OUT / f"{s}_registration_check.json", "w"), indent=1)
    log(f"{s}: registration check {res}")


# ------------------------------------------------------------------------------------------------ prep
def native_to_mni(s, pts, n_iter=30):
    """native points -> MNI points by inverting the single nat2mni field (fixed = MNI: MNI points -> native points) with a
    fixed-point iteration. Start from the affine part; returns MNI points and the residual |f(m) - n| (mm)."""
    fld = load_field(OUT / f"{s}_def_nat2mni.nii.gz")
    A = np.loadtxt(OUT / f"{s}_aff_nat2mni.txt")                      # MNI -> native (RAS, 4x4)
    Ai = np.linalg.inv(A)
    m = pts @ Ai[:3, :3].T + Ai[:3, 3]
    for _ in range(n_iter):
        m = m + (pts - apply_field(fld, m))
    return m, np.linalg.norm(apply_field(fld, m) - pts, axis=1)


def thal_weights(s):
    shp, aff = beta_grid(s)
    ijk = np.indices(shp).reshape(3, -1).T
    w = ijk @ aff[:3, :3].T + aff[:3, 3]
    B = CF.BOX
    pre = ((w[:, 0] > B["x"][0] - 20) & (w[:, 0] < B["x"][1] + 20) & (w[:, 1] > B["y"][0] - 25) & (w[:, 1] < B["y"][1] + 25)
           & (w[:, 2] > B["z"][0] - 25) & (w[:, 2] < B["z"][1] + 25))
    ijk, w = ijk[pre], w[pre]
    mni, res = native_to_mni(s, w)
    log(f"  inverse of the nat2mni field: residual median {np.median(res):.3f} mm, max {res.max():.3f} mm")
    inb = ((mni[:, 0] >= B["x"][0]) & (mni[:, 0] <= B["x"][1]) & (mni[:, 1] >= B["y"][0]) & (mni[:, 1] <= B["y"][1])
           & (mni[:, 2] >= B["z"][0]) & (mni[:, 2] <= B["z"][1]))
    ijk, w, mni = ijk[inb], w[inb], mni[inb]
    P = CF.group_prob()
    inv = np.linalg.inv(CF.MNI_AFF)
    vs = float(abs(aff[0, 0]))
    off = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]) * vs / 3
    W = np.zeros((len(ijk), 4))
    for o in off:
        q, _ = native_to_mni(s, w + o)
        vi = (q @ inv[:3, :3].T + inv[:3, 3]).T
        for k in range(4):
            W[:, k] += map_coordinates(P[k], vi, order=1, mode="constant", cval=0.0)
    return ijk, mni, W / len(off)


def cortex_vertices(s):
    """beta voxel under every midthickness vertex ((white + pial) / 2, FreeSurfer tkr -> scanner via orig.mgz) and the
    fsaverage -> native vertex map (sphere.reg, nearest neighbour)."""
    from scipy.spatial import cKDTree
    shp, aff = beta_grid(s)
    fs = ROOT / f"derivatives/freesurfer/{s}"
    orig = nib.load(str(fs / "mri" / "orig.mgz"))
    tkr2scan = orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())
    inv = np.linalg.inv(aff)
    fsa = C.BASE / "NSD" / "nsddata" / "freesurfer" / "fsaverage" / "surf"
    out = {}
    for h in ("lh", "rh"):
        wv, _ = nib.freesurfer.read_geometry(str(fs / "surf" / f"{h}.white"))
        pv, _ = nib.freesurfer.read_geometry(str(fs / "surf" / f"{h}.pial"))
        mid = (wv + pv) / 2 @ tkr2scan[:3, :3].T + tkr2scan[:3, 3]
        vi = np.rint(mid @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = np.all((vi >= 0) & (vi < np.array(shp)), 1)
        flat = np.where(ok, np.ravel_multi_index(tuple(np.clip(vi, 0, np.array(shp) - 1).T), shp), -1)
        sreg, _ = nib.freesurfer.read_geometry(str(fs / "surf" / f"{h}.sphere.reg"))
        fsph, _ = nib.freesurfer.read_geometry(str(fsa / f"{h}.sphere"))
        nn = cKDTree(sreg / np.linalg.norm(sreg, axis=1, keepdims=True)).query(
            fsph / np.linalg.norm(fsph, axis=1, keepdims=True))[1]
        out[h] = dict(vox=flat, fsavg_to_native=nn)
    return out


def roi_masks(s):
    shp, aff = beta_grid(s)
    m = {}
    for k, (cat, lab) in ROIS.items():
        p = ROOT / f"derivatives/rois/{s}/{cat}/{s}_space-T1w_res-1pt8_label-{lab}_mask.nii.gz"
        if not p.exists():
            log(f"  ROI {k} missing ({p.name})"); continue
        im = nib.load(str(p))
        assert im.shape[:3] == tuple(shp) and np.allclose(im.affine, aff, atol=1e-3), (k, im.shape, shp)
        m[k] = np.flatnonzero(np.asarray(im.dataobj).ravel() > 0)
    return m




def trial_table(s):
    rows = []
    for ses in sessions(s):
        t = pd.read_csv(p_trials(s, ses), sep="\t", dtype={"run": str})
        t["ses"] = int(ses.split("-")[1])
        rows.append(t)
    T = pd.concat(rows, ignore_index=True)
    # volumes are in acquisition order (run-major); beta_index restarts at 0 in every run, so sort by run too

    T = T.sort_values(["ses", "run", "beta_index"], kind="stable").reset_index(drop=True)
    T["blank"] = T["label"].astype(str).str.lower().str.contains("blank") | T["label"].isna()
    T["pres"] = -1
    nb = ~T["blank"]
    T.loc[nb, "pres"] = T[nb].groupby("label").cumcount()
    return T


def prep(s):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    shp, aff = beta_grid(s)
    ijk, mni, W = thal_weights(s)
    cv = cortex_vertices(s)
    rois = roi_masks(s)
    np.savez_compressed(OUT / f"{s}_thal_weights.npz", ijk=ijk, mni=mni, W=W)
    np.savez_compressed(OUT / f"{s}_cortex_map.npz", **{f"{h}_{k}": cv[h][k] for h in cv for k in cv[h]},
                        **{f"roi_{k}": v for k, v in rois.items()})
    log(f"{s}: grid {shp}; thalamic box {len(ijk)} voxels; weights (sum, voxels) "
        + ", ".join(f"{n} {W[:, k].sum():.0f}" for k, n in enumerate(CF.THAL.values())) + f"; ROIs {({k: v.size for k, v in rois.items()})}")
    T = trial_table(s)
    box = np.ravel_multi_index(tuple(ijk.T), shp)
    roivox = np.unique(np.concatenate(list(rois.values())))
    sel = np.unique(np.concatenate([box, roivox]))
    pos = {k: np.searchsorted(sel, v) for k, v in (("box", box), ("roivox", roivox))}
    sel_ijk = np.column_stack(np.unravel_index(sel, shp))
    n_tr = len(T)
    wr = {k: CF._npy_writer(OUT / f"{s}_{k}_z.npy", (n_tr, v.size), np.float32) for k, v in pos.items()}
    for ses in sessions(s):
        n_ses = int((T["ses"] == int(ses.split("-")[1])).sum())
        Z = read_voxels(p_betas(s, ses), sel_ijk).T                   # [n_trials_ses, n_sel]
        assert Z.shape[0] == n_ses, (ses, Z.shape, n_ses)
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1.0)   # z-scored within the session, per voxel
        for k, v in pos.items():
            wr[k].write(Z[:, v].astype(np.float32).tobytes())
        log(f"  {ses}: {n_ses} trials  [{(time.time() - t0) / 60:.1f} min]")
    for w_ in wr.values():
        w_.close()
    json.dump({a: np.flatnonzero(np.isin(roivox, v)).tolist() for a, v in rois.items()}, open(OUT / f"{s}_roivox_cols.json", "w"))
    T.to_csv(OUT / f"{s}_trials.tsv", sep="\t", index=False)
    log(f"{s}: prep done; {n_tr} trials, {int((T.pres >= 0).sum())} non-blank, "
        f"{int((T.groupby('label').pres.max() >= R - 1).sum())} images with >= {R} presentations  [{(time.time() - t0) / 60:.1f} min]")


# ------------------------------------------------------------------------------------------------ statistics (R = 4)
def rows_R(T):
    t = T[(T.pres >= 0) & (T.pres < R)]
    piv = t.pivot_table(index="label", columns="pres", values="idx", aggfunc="first").dropna()
    return piv.index.to_numpy(), piv[list(range(R))].to_numpy().astype(np.int64)


def shift_perms_R(session, rows, n, rng):
    """as lib/f1mm.shift_perms for R presentations: [R, n, K]."""
    K = rows.shape[0]
    out = np.empty((R, n, K), np.int32)
    for B in range(R):
        order = np.argsort(rows[:, B], kind="stable")
        sess = session[rows[order, B]]
        blocks = [order[sess == q] for q in np.unique(sess)]
        for p in range(n):
            pm = np.empty(K, np.int32)
            for blk in blocks:
                k = int(rng.integers(1, blk.size)) if blk.size > 1 else 0
                pm[blk] = np.roll(blk, -k)
            out[B, p] = pm
    return out














def warp_to_mni(s, native_vals, ijk, nearest=False):
    shp, aff = beta_grid(s)
    vol = np.full(shp, np.nan, np.float32)
    vol[tuple(ijk.T)] = native_vals
    f_m2n = load_field(OUT / f"{s}_def_nat2mni.nii.gz")              # fixed = MNI: MNI points -> native points
    inv = np.linalg.inv(CF.MNI_AFF)
    B = CF.BOX
    lo = np.floor(np.array([B["x"][0], B["y"][0], B["z"][0]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) - 2
    hi = np.ceil(np.array([B["x"][1], B["y"][1], B["z"][1]]) @ inv[:3, :3].T + inv[:3, 3]).astype(int) + 3
    sub = np.indices(hi - lo).reshape(3, -1).T + lo
    q = apply_field(f_m2n, sub @ CF.MNI_AFF[:3, :3].T + CF.MNI_AFF[:3, 3])
    ninv = np.linalg.inv(aff)
    vi = (q @ ninv[:3, :3].T + ninv[:3, 3]).T
    ok = np.isfinite(vol)
    if nearest:
        v = map_coordinates(np.nan_to_num(vol), vi, order=0, mode="constant", cval=0.0)
        m = map_coordinates(ok.astype(np.float32), vi, order=0, mode="constant", cval=0.0)
        val = np.where(m > 0.5, v, np.nan)
    else:
        num = map_coordinates(np.where(ok, vol, 0).astype(np.float32), vi, order=1, mode="constant", cval=0.0)
        den = map_coordinates(ok.astype(np.float32), vi, order=1, mode="constant", cval=0.0)
        val = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
    out = np.full(CF.MNI_SHAPE, np.nan, np.float32)
    out[tuple(sub.T)] = val
    return out




if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "prep"
    s = sys.argv[2] if len(sys.argv) > 2 else "sub-01"
    OUT.mkdir(parents=True, exist_ok=True)
    {"register": register, "check": check_registration, "prep": prep}[mode](s)
