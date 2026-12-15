"""Orientation of pycortex's fsaverage flat patch for the cortical flat maps (used by paper_flat.py).

FreeSurfer's flattening returns each hemisphere in an arbitrary rotation. align_flat rotates each hemisphere so that V1
lies at the inner edge (V1 of the left hemisphere beside V1 of the right) and reflects it so that dorsal visual cortex
is above ventral. The landmark is lib/data/fsaverage_align/fsaverage/label/{lh,rh}.prf-visualrois.mgz, a group label
of V1-hV4 derived from NSD's fsaverage probability maps. The rotation is absolute, so running it again changes nothing.
"""
import numpy as np
import nibabel as nib


def align_flat(subj, freesurfer_subject_dir, dorsal_up=True, clear_cache=True, verbose=True):
    """Rotate (and optionally reflect) each hemisphere's stored pycortex flat patch; returns True if a file changed."""
    import cortex, shutil
    from pathlib import Path

    fs = Path(freesurfer_subject_dir) / subj / "label"
    store = Path(cortex.db.filestore) / subj
    changed = False
    for hemi in ("lh", "rh"):
        gii = store / "surfaces" / f"flat_{hemi}.gii"
        if not gii.exists():
            if verbose:
                print(f"  [align_flat] {subj} {hemi}: no flat gii, skip")
            continue
        g = nib.load(str(gii))
        pts = np.asarray(g.darrays[0].data, dtype=np.float64)
        xy = pts[:, :2].copy()
        roi = np.asarray(nib.load(str(fs / f"{hemi}.prf-visualrois.mgz")).dataobj).reshape(-1).astype(int)
        if roi.shape[0] != xy.shape[0]:
            if verbose:
                print(f"  [align_flat] {subj} {hemi}: vertex mismatch, skip")
            continue
        valid = np.isfinite(xy).all(1)
        vis = valid & (roi >= 1) & (roi <= 7)                        # V1v/d .. hV4
        if vis.sum() < 50:
            continue
        # rotate so the vector patch centroid -> V1 centroid points to the midline (+x for lh, -x for rh)
        P = xy[valid].mean(0)
        v1m = valid & np.isin(roi, [1, 2])
        occ = v1m if v1m.sum() >= 20 else vis
        v = xy[occ].mean(0) - P
        if not np.isfinite(v).all() or np.hypot(*v) < 1e-6:
            continue
        target = np.array([1.0, 0.0]) if hemi == "lh" else np.array([-1.0, 0.0])
        theta = np.arctan2(target[1], target[0]) - np.arctan2(v[1], v[0])
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        ct, st = np.cos(theta), np.sin(theta)
        R = np.array([[ct, -st], [st, ct]])
        c = P
        xy = (xy - c) @ R.T + c
        flipped = False
        if dorsal_up:
            dors = valid & np.isin(roi, [2, 4, 6])
            vent = valid & np.isin(roi, [1, 3, 5])
            if dors.any() and vent.any() and xy[dors, 1].mean() < xy[vent, 1].mean():
                xy[:, 1] = 2 * c[1] - xy[:, 1]
                flipped = True
        if abs(np.degrees(theta)) < 0.5 and not flipped:
            if verbose:
                print(f"  [align_flat] {subj} {hemi}: already aligned, skip")
            continue
        pts[:, :2] = xy
        g.darrays[0].data = pts.astype(np.float32)
        nib.save(g, str(gii))
        changed = True
        if verbose:
            print(f"  [align_flat] {subj} {hemi}: rotated {np.degrees(theta):+.1f} deg" + (" + flipped" if flipped else ""))
    if changed and clear_cache:
        cache = store / "cache"
        if cache.exists():
            shutil.rmtree(str(cache))
            cache.mkdir(exist_ok=True)
    return changed
