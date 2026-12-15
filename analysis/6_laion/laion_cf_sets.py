"""LAION-fMRI: the connective fields of Figure 3 on the LAION web images (Supplementary Figure 6).

    python analysis/6_laion/laion_cf_sets.py sets  sub-XX
    python analysis/6_laion/laion_cf_sets.py refit sub-XX --tag _p1000 --nperm 1000 --device auto     (GPU)

LAION-fMRI showed four kinds of images: LAION web images (~4,883 per participant), THINGS (~705), out-of-distribution
images (~370) and 240 NSD images. 'sets' writes each participant's image sets; 'refit' runs Figure 3's full method on
the LAION web images alone: these images split into two halves (seed 0), the best patch chosen on one half and scored
on the other, both ways, and 1,000 session-preserving shifts that rotate only these images.
Needs the run on all images (laion_cf.py run, same --tag): self-check (hV4 on all images must reproduce it) and the
nucleus labels of the group step.
Output  {LAION_OUT}/cf_sets_p1000/refit/LAION/{sub}/{area}.npz + targets.npz
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import cf_lib as L
import laion_cf as LC
import laion_prep as LF

R = LF.R
SETS = ["LAION", "THINGS", "OOD", "NSD"]                   # the image sets of LAION-fMRI (by file name)
FIT = "LAION"                                              # the set the paper analyses
LOG = L.C.F1MM_LOGS / "laion_cf_sets.log"
log = lambda m: L.log(m, LOG)


def image_set(label):
    """image set of a trial label: the image's file name names its source (LAION, THINGS, OOD or NSD)"""
    if "_NSD_" in label:
        return "NSD"
    if "LAION" in label:
        return "LAION"
    if "THINGS" in label:
        return "THINGS"
    if "_OOD_" in label:
        return "OOD"
    return "other"


def root_of(tag, root=None):
    return Path(root) if root else LF.OUT / f"cf_sets{tag}"


# ------------------------------------------------------------------------------------------------ image sets
def define_sets(s):
    """{name: sorted image indices into laion_cf.image_rows(s)}: 'all' and the four image sets; written to
    {LAION_OUT}/cf_sets/{sub}_sets.npz and checked against that file on every call."""
    T = pd.read_csv(LF.OUT / f"{s}_trials.tsv", sep="\t")
    T["idx"] = np.arange(len(T))
    labels, rows = LF.rows_R(T)
    labels = np.asarray(labels, dtype=str)                       # plain text in the file (no pickled objects)
    rows0, _ = LC.image_rows(s)
    assert np.array_equal(rows, rows0)
    iset = np.array([image_set(l) for l in labels])
    assert (iset != "other").all(), np.unique(iset, return_counts=True)
    S = {"all": np.arange(len(labels))}
    S.update({k: np.flatnonzero(iset == k) for k in SETS})
    path = LF.OUT / "cf_sets" / f"{s}_sets.npz"
    if path.exists():
        old = np.load(path)
        for k, v in S.items():
            if k in old.files:
                assert np.array_equal(old[k], v), f"{path}: {k} differs"
        if set(S) - set(old.files):
            np.savez(path, labels=labels, **{**{k: old[k] for k in old.files if k != "labels"}, **S})
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, labels=labels, **S)
    return S


# ------------------------------------------------------------------------------------------------ data
class Data:
    """One participant's thalamic targets, ROI voxels and candidate patches, loaded once for all image sets."""

    def __init__(self, s, tag, dev, rois=None):
        t0 = time.time()
        self.s, self.dev = s, dev
        self.rows, self.session = LC.image_rows(s)
        self.K = self.rows.shape[0]
        src = LC.cfd(tag) / s / "targets.npz"
        self.src_nperm = self.src_halves0 = None
        if src.exists():                             # the all-image run's target voxels (after its no-signal drop)
            z = np.load(src)
            self.tg = {k: z[k] for k in ("col", "cls", "side", "ijk", "mni", "W")}
            self.src_nperm, self.src_halves0 = int(z["nperm"]), z["halves0"]
            assert int(z["K"]) == self.K, (int(z["K"]), self.K)
        else:
            self.tg = LC.targets(s)
        X = LC.read_rows(LF.OUT / f"{s}_box_z.npy", self.rows, self.tg["col"])           # [K, R, q]
        if not src.exists():
            ok = X.std((0, 1)) > 0
            X = X[..., ok]
            self.tg = {k: v[ok] for k, v in self.tg.items()}
        self.q = X.shape[2]
        self.Tt = torch.as_tensor(np.ascontiguousarray(X.transpose(1, 2, 0)))             # [R, q, K], on the CPU
        del X
        roivox, rois_ = LC.roi_voxels(s)
        self.rois = list(rois or LC.ROIS)
        self.cand = {(r, h): LC.candidates(s, r, h, roivox, rois_) for r in self.rois for h in L.HEMIS}
        self.need = np.unique(np.concatenate([c["cols"] for c in self.cand.values() if c is not None]))
        Y = LC.read_rows(LF.OUT / f"{s}_roivox_z.npy", self.rows, self.need)              # [K, R, n_need]
        if dev.type == "cuda":                       # once on the GPU (~1 GB) and indexed there
            self.Yd, self.Yh = torch.as_tensor(np.ascontiguousarray(Y.transpose(1, 2, 0))).to(dev), None
            del Y
        else:
            self.Yd, self.Yh = None, Y
        log(f"{s}: K {self.K}, {self.q} targets, ROI voxels {self.need.size}, device {dev}  "
            f"[{(time.time() - t0) / 60:.1f} min]")

    def y(self, cols, img=None):
        """[R, nd, k] responses of the ROI voxels `cols` on the images img (None = all, as laion_cf.run), centred over
        those images."""
        j = np.searchsorted(self.need, cols)
        if self.Yd is not None:
            Y = self.Yd[:, torch.as_tensor(j, device=self.dev)]
            if img is not None:
                Y = Y[:, :, torch.as_tensor(img, device=self.dev)]
        elif img is None:
            Y = torch.as_tensor(np.ascontiguousarray(self.Yh[..., j].transpose(1, 2, 0)))
        else:
            Y = torch.as_tensor(np.ascontiguousarray(
                self.Yh[img[:, None, None], np.arange(R)[None, :, None], j[None, None, :]].transpose(1, 2, 0)))
        return Y - Y.mean(2, keepdim=True)

    def targets_t(self, img=None):
        """[R, q, k] thalamic responses on the images img (None = all), centred over those images, on the device"""
        T = self.Tt if img is None else self.Tt[:, :, torch.as_tensor(img)]
        T = T.to(self.dev)
        return T - T.mean(2, keepdim=True)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(path)


def guard(path, nperm):
    """never mix shift counts in one output folder"""
    if path.exists():
        old = int(np.load(path)["nperm"])
        if old != nperm:
            raise SystemExit(f"{path} holds a run with {old} shifts, not {nperm}: use another --tag or --root")


# ------------------------------------------------------------------------------------------------ refit
def fit_subset(D, img, nperm, chunk, pblock, rois, od=None):
    """laion_cf.run restricted to the images img (None = all images, laion_cf.run itself): halves of these images, best
    patch picked on one half and scored on the other, shifts rotating only these images. od: write per-ROI npz files
    there (resumes per ROI); returns {roi: result dict} for the ROIs computed now."""
    dev = D.dev
    k = D.K if img is None else img.size
    Tt = D.targets_t(img)
    hv = L.halves_of(k)
    halves = [torch.as_tensor(h, device=dev) for h in hv]
    rws = D.rows if img is None else D.rows[img]
    PMn = np.concatenate([np.broadcast_to(np.arange(k), (R, 1, k)),
                          LF.shift_perms_R(D.session, rws, nperm, np.random.default_rng(0))], 1)
    PM = torch.as_tensor(PMn, dtype=torch.long, device=dev)
    if od is not None:
        guard(od / "targets.npz", nperm)
        save_npz(od / "targets.npz", nperm=nperm, K=k, images=np.arange(D.K) if img is None else img, halves0=hv[0],
                 **D.tg)
    out = {}
    for roi in rois:
        if od is not None and (od / f"{roi}.npz").exists():
            continue
        trk = L.Tracker(PM.shape[1], D.q, dev)
        base = L.Tracker(PM.shape[1], D.q, dev)
        centre, hemi, sigma, means, present, offset = [], [], [], [], [], 0
        for hi, h in enumerate(L.HEMIS):
            c = D.cand[(roi, h)]
            if c is None:
                continue
            Y = D.y(c["cols"], img)                                                  # [R, nd, k]
            W = torch.as_tensor(c["W"]).to(dev)
            means.append(torch.einsum("d,bdk->bk", torch.as_tensor(c["mean_w"]).to(dev), Y))
            present.append(hi)
            for c0 in range(0, W.shape[0], chunk):
                S = torch.einsum("cd,bdk->bck", W[c0:c0 + chunk], Y)
                LC.score_chunk(S, Tt, halves, PM, pblock, trk, offset + c0)
                del S
            centre.append(c["centre"]); sigma.append(c["sigma"]); hemi.append(np.full(c["centre"].size, hi))
            offset += W.shape[0]
            del Y, W
        LC.score_chunk(torch.stack(means, 1), Tt, halves, PM, pblock, base, 0)
        bh = np.array(present)[base.idx.cpu().numpy()]
        centre, hemi, sigma = np.concatenate(centre), np.concatenate(hemi), np.concatenate(sigma)
        idx = trk.idx.cpu().numpy()
        res = dict(cv_r=trk.test.mean(0).cpu().numpy().astype(np.float32),
                   base_cv_r=base.test.mean(0).cpu().numpy().astype(np.float32),
                   centre=centre[idx].transpose(1, 0, 2).astype(np.int32), hemi=hemi[idx].transpose(1, 0, 2).astype(np.int8),
                   sigma=sigma[idx].transpose(1, 0, 2).astype(np.float16), base_hemi=bh.transpose(1, 0, 2).astype(np.int8),
                   train_r=trk.val[:, 0].cpu().numpy().astype(np.float32), n_cand=np.int64(centre.size))
        if od is not None:
            save_npz(od / f"{roi}.npz", **res)
        out[roi] = res
    return out


def check_refit(D, tag, nperm, chunk, pblock, roi="hV4"):
    """refit on all images for one area must reproduce the stored all-image run (laion_cf.run): same code path."""
    ref = LC.cfd(tag) / D.s / f"{roi}.npz"
    if not ref.exists() or roi not in D.rois:
        return dict(skipped=f"no {ref.name} or {roi} not loaded")
    t0 = time.time()
    res = fit_subset(D, None, nperm, chunk, pblock, [roi])[roi]
    z = np.load(ref)
    full = D.src_nperm == nperm
    sl = slice(None) if full else slice(0, 1)                    # other shift count: the observed data only
    d = float(np.abs(res["cv_r"][sl] - z["cv_r"][sl]).max())
    same = float(np.mean((res["centre"][sl] == z["centre"][sl]) & (res["sigma"][sl] == z["sigma"][sl]) &
                         (res["hemi"][sl] == z["hemi"][sl])))
    out = dict(roi=roi, compared="observed and every shift" if full else "observed only", max_abs_diff_cv_r=d,
               same_patch_share=same, minutes=(time.time() - t0) / 60)
    log(f"{D.s} refit self-check ({roi}, all images, {out['compared']}): max |cv r - stored| {d:.1e}, "
        f"same patch {same:.4%}")
    assert d < 1e-4 and same > 0.99, out
    return out


def refit(s, nperm=1000, tag="_p1000", device="cpu", rois=None, chunk=None, pblock=None, root=None, check=True):
    t0 = time.time()
    dev = torch.device(device)
    chunk = chunk or (3000 if dev.type == "cuda" else 1500)
    pblock = pblock or (20 if dev.type == "cuda" else 4)
    SD = define_sets(s)
    D = Data(s, tag, dev, rois)
    base = root_of(tag, root) / "refit"
    checks = {}
    if check:
        checks["all_images"] = check_refit(D, tag, nperm, chunk, pblock)
    for name in [FIT]:
        ts = time.time()
        od = base / name / s
        todo = [r for r in D.rois if not (od / f"{r}.npz").exists()]
        if not todo:
            log(f"{s} refit {name}: done already"); continue
        res = fit_subset(D, SD[name], nperm, chunk, pblock, D.rois, od)
        log(f"{s} refit {name} ({SD[name].size} images): " + ", ".join(
            f"{r} {v['cv_r'][0].mean():+.4f}" for r, v in res.items()) + f"  [{(time.time() - ts) / 60:.1f} min]")
    if checks:
        save_json(base / "_checks" / f"{s}.json", checks)
    log(f"{s} refit: done  [{(time.time() - t0) / 60:.1f} min]")


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.load(open(path)) if path.exists() else {}
    old.update(obj)
    json.dump(old, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sets", "refit"])
    ap.add_argument("subject")
    ap.add_argument("--nperm", type=int, default=1000, help="shifts")
    ap.add_argument("--tag", default="_p1000", help="the all-image run cf{tag}; outputs go to cf_sets{tag}")
    ap.add_argument("--device", default="auto", help="auto = cuda if available")
    ap.add_argument("--chunk", type=int, default=None, help="patches per block (default 3000 on cuda, 1500 on cpu)")
    ap.add_argument("--pblock", type=int, default=None, help="shifts per block (default 20 on cuda, 4 on cpu)")
    ap.add_argument("--rois", default=None, help="tests only: a subset of cortical areas")
    ap.add_argument("--root", default=None, help="tests only: output folder instead of cf_sets{tag}")
    ap.add_argument("--no-check", action="store_true", help="skip the all-image self-check")
    a = ap.parse_args()
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    rois = a.rois.split(",") if a.rois else None
    if rois and not a.root:
        raise SystemExit("--rois is for tests: give --root so the real output folders stay clean")
    if a.mode == "sets":
        print({k: v.size for k, v in define_sets(a.subject).items()})
    else:
        refit(a.subject, a.nperm, a.tag, a.device, rois, a.chunk, a.pblock, a.root, not a.no_check)

if __name__ == "__main__":
    main()
