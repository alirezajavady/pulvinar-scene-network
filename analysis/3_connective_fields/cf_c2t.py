"""Connective fields, cortical area -> every thalamic voxel (Figure 3).

    python analysis/3_connective_fields/cf_c2t.py [--targets nsd|anat] [--subjects subj01,...]
                                                  [--sources fig3 | V1,OPA] [--nperm 100] [--device auto|cpu|cuda]

Method: cf_lib.py. Sources = the areas of Figure 3 ('fig3': V1, V2, V3, hV4 each with ventral and dorsal parts combined;
OPA, PPA, RSC; EBA, FBA; OFA, FFA). Targets = the voxels of NSD's thalamic regions (1.0-mm
grid, participant's own space); with --targets anat, the anatomical pulvinar and LGN voxels outside NSD's regions
(analysis/1_data/anat_targets.py; class 11 PuA, 12 PuI, 13 PuL, 14 PuM, 15 LGN). Every voxel is fitted independently,
with the same sources, patches, image halves and shifts, so the two runs together form one map. Null = 100
session-preserving shifts of the thalamic signal.
Output  {OUT}/connective_field/c2t/{subj}/{source}.npz   (c2t_anat/ with --targets anat) cv_r [1 + nperm, voxel]
        (index 0 = observed): the cross-validated best-spot correlation; the chosen patch (centre, hemisphere, width)
        per image half
        {OUT}/connective_field/c2t/{subj}/targets.npz    voxel labels, sides, MNI positions, image halves
"""
import argparse, time
from pathlib import Path
import numpy as np, torch
import sys as _sys, pathlib as _pl   # repository paths: lib/ + every analysis/ stage folder
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R / 'lib')] + [str(_p) for _p in sorted((_R / 'analysis').iterdir()) if _p.is_dir()]
import cf_lib as L
import f1mm as F
from voxel_mni import native_mni

OUTD = {"nsd": L.OUT / "c2t", "anat": L.OUT / "c2t_anat"}
LOG = L.C.F1MM_LOGS / "cf_c2t.log"


def anat_targets(subj):
    """the anatomical pulvinar / LGN voxels outside NSD's regions, in cf_lib.thal_targets' format (label = 10 + class)."""
    Tr = F.trials(subj)
    keep, rows = F.complete_rows(Tr)
    Z = np.load(F.path(subj, "anat_z.npy"))
    with np.load(F.path(subj, "anat_meta.npz")) as m:
        cls, side = m["cls"].astype(int), m["side"]
    T = np.stack([np.ascontiguousarray(Z[rows[:, B]].T) for B in range(3)])
    T -= T.mean(2, keepdims=True)
    return T, 10 + cls, side, rows, Tr["nsd_id"][rows[:, 0]], Tr


def anat_mni(subj):
    with np.load(F.path(subj, "anat_meta.npz")) as m:
        return m["mni"]


def perm_matrix(Tr, rows, nperm):
    """[3, 1+P, K] image order per target presentation; row 0 = identity (observed)."""
    K = rows.shape[0]
    ident = np.broadcast_to(np.arange(K), (3, 1, K))
    if nperm == 0:
        return np.ascontiguousarray(ident)
    return np.concatenate([ident, F.shift_perms(Tr, rows, nperm, np.random.default_rng(0))], 1)


def score_chunk(S, Tt, halves, PM, pblock, trk, offset, dev):
    """S [3, c, K] candidate responses (torch, dev); Tt [3, q, K]; PM [3, P1, K] (torch long) -> tracker update."""
    SS = []
    for idx in halves:
        SS.append(L.sums_by_target_pres(L.zn(S[:, :, idx])))           # [3, c, k]
    P1, q = PM.shape[1], Tt.shape[1]
    for b0 in range(0, P1, pblock):
        b1 = min(b0 + pblock, P1)
        R = []
        for hh, idx in enumerate(halves):
            acc = None
            for B in range(3):
                Tn = L.zn(Tt[B][:, PM[B, b0:b1][:, idx]])               # [q, nb, k]
                Tn = Tn.permute(1, 0, 2).reshape((b1 - b0) * q, -1)
                r = SS[hh][B] @ Tn.T                                    # [c, nb*q]
                acc = r if acc is None else acc + r
            R.append((acc / 6.0).view(-1, b1 - b0, q))
        trk.update(R, offset, slice(b0, b1))


def run_source(subj, src, Tt, halves, PM, nsd_id, args, dev):
    trk = L.Tracker(PM.shape[1], Tt.shape[1], dev)
    base = L.Tracker(PM.shape[1], Tt.shape[1], dev)
    centre, hemi, sigma = [], [], []
    means = []
    offset = 0
    for hi, h in enumerate(L.HEMIS):
        cand = L.cortex_candidates(subj, src, h)
        if cand is None:
            means.append(None)
            continue
        Y = torch.as_tensor(L.cortex_rows(subj, h, cand["fs_rows"], nsd_id), device=dev)    # [3, nd, K]
        W = torch.as_tensor(cand["W"], device=dev)
        means.append(torch.einsum("d,bdk->bk", torch.as_tensor(cand["mean_w"], device=dev), Y))
        for c0 in range(0, W.shape[0], args.chunk):
            S = torch.einsum("cd,bdk->bck", W[c0:c0 + args.chunk], Y)                       # [3, c, K]
            score_chunk(S, Tt, halves, PM, args.pblock, trk, offset + c0, dev)
            del S
        centre.append(cand["centre"]); sigma.append(cand["sigma"]); hemi.append(np.full(cand["centre"].size, hi))
        offset += W.shape[0]
        del Y, W
    present = [i for i, m in enumerate(means) if m is not None]        # a hemisphere without the ROI has no mean
    if not present:                                                    # ROI absent in this subject (e.g. mTL-faces)
        return dict(absent=np.bool_(True), n_cand=np.int64(0))
    Sm = torch.stack([means[i] for i in present], 1)                   # [3, n_present, K]
    score_chunk(Sm, Tt, halves, PM, args.pblock, base, 0, dev)
    base.idx = torch.as_tensor(present, device=dev)[base.idx]          # -> hemisphere id
    centre, hemi, sigma = np.concatenate(centre), np.concatenate(hemi), np.concatenate(sigma)
    idx = trk.idx.cpu().numpy()                                        # [2, P1, q]
    cv = trk.test.mean(0).cpu().numpy(); bcv = base.test.mean(0).cpu().numpy()
    M = np.zeros((2, 3, Tt.shape[2]), np.float32)                     # per-hemisphere ROI means (unique variance)
    for i in present:
        M[i] = means[i].cpu().numpy()
    return dict(cv_r=cv.astype(np.float32), base_cv_r=bcv.astype(np.float32), gain=(cv - bcv).astype(np.float32),
                centre=centre[idx].transpose(1, 0, 2).astype(np.int32), hemi=hemi[idx].transpose(1, 0, 2).astype(np.int8),
                sigma=sigma[idx].transpose(1, 0, 2).astype(np.float16), train_r=trk.val[:, 0].cpu().numpy().astype(np.float32),
                base_hemi=base.idx.cpu().numpy().transpose(1, 0, 2).astype(np.int8), n_cand=np.int64(centre.size),
                roi_mean=M, hemi_present=np.array([m is not None for m in means]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default=",".join(L.C.F1MM_SESSIONS))
    ap.add_argument("--sources", default="fig3")
    ap.add_argument("--nperm", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--pblock", type=int, default=3)
    ap.add_argument("--targets", default="nsd", choices=["nsd", "anat"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    targets = L.thal_targets if args.targets == "nsd" else anat_targets
    mni_of = (lambda s: native_mni(s)[0]) if args.targets == "nsd" else anat_mni
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                       ("cpu" if args.device == "auto" else args.device))
    srcs = []
    for s in args.sources.split(","):
        s = s.strip()
        srcs += L.FIG3 if s == "fig3" else [s]
    srcs = list(dict.fromkeys(srcs))
    out = Path(args.out) if args.out else OUTD[args.targets]
    L.log(f"cf_c2t: {args.targets} targets, {len(srcs)} sources, nperm {args.nperm}, device {dev}", LOG)
    for subj in [s.strip() for s in args.subjects.split(",")]:
        od = out / subj
        od.mkdir(parents=True, exist_ok=True)
        todo = [s for s in srcs if not (od / f"{s}.npz").exists()]
        if not todo:
            L.log(f"{subj}: all sources done - skip", LOG); continue
        t0 = time.time()
        T, lab, side, rows, nsd_id, Tr = targets(subj)
        halves = [torch.as_tensor(h, device=dev) for h in L.halves_of(rows.shape[0])]
        PM = torch.as_tensor(perm_matrix(Tr, rows, args.nperm), device=dev, dtype=torch.long)
        Tt = torch.as_tensor(T, device=dev)
        if not (od / "targets.npz").exists():
            mni = mni_of(subj)
            np.savez(od / "targets.npz", label=lab, side=side, mni=mni, halves0=L.halves_of(rows.shape[0])[0],
                     nperm=args.nperm, K=rows.shape[0])
        L.log(f"{subj}: K {rows.shape[0]}, {T.shape[1]} thalamic voxels, {len(todo)} sources to do", LOG)
        for src in todo:
            ts = time.time()
            res = run_source(subj, src, Tt, halves, PM, nsd_id, args, dev)
            tmp = od / f"{src}.npz.part"
            with open(tmp, "wb") as fh:
                np.savez(fh, **res)
            tmp.replace(od / f"{src}.npz")
            if "absent" in res:
                L.log(f"{subj} {src}: ROI absent in both hemispheres - recorded as absent", LOG); continue
            g = res["gain"]
            L.log(f"{subj} {src}: {int(res['n_cand'])} patches, {(time.time() - ts) / 60:.1f} min; mean gain {g[0].mean():+.4f}"
                  f" (null {g[1:].mean():+.4f})" if g.shape[0] > 1 else f"{subj} {src}: {(time.time() - ts) / 60:.1f} min", LOG)
        L.log(f"{subj}: done in {(time.time() - t0) / 60:.1f} min", LOG)


if __name__ == "__main__":
    main()
