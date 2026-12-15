"""Voxelwise group test for the thalamus maps in MNI space (Figure 2 and its supplementary figures).

At each voxel that has a value from at least five participants: one-sided one-sample t-test across participants of
the mapped value (> 0), then Benjamini-Hochberg FDR over the tested voxels (the pulvinar and LGN). Significant voxels
are drawn as an outline (paper_mni.sig_outline).
"""
import numpy as np
from scipy import stats

Q = 0.05


def fdr_q(V, domain=None, min_n=5):
    """V [n_participants, ...] per-participant maps (NaN = not covered). Voxels with >= min_n finite values and non-zero
    variance (inside `domain` if given) are tested; returns q with V's spatial shape (NaN where not tested)."""
    V = np.asarray(V, np.float64)
    n = np.isfinite(V).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(np.where(np.isfinite(V), V, np.nan), 0)
        sd = np.nanstd(np.where(np.isfinite(V), V, np.nan), 0, ddof=1)
    ok = (n >= min_n) & np.isfinite(sd) & (sd > 0)
    if domain is not None:
        ok &= np.asarray(domain, bool)
    q = np.full(V.shape[1:], np.nan)
    if ok.any():
        t = m[ok] / (sd[ok] / np.sqrt(n[ok]))
        p = stats.t.sf(t, n[ok] - 1)
        o = np.argsort(p)
        r = p[o] * p.size / np.arange(1, p.size + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty_like(p); qq[o] = np.minimum(r, 1.0)
        q[ok] = qq
    return q


def sig(q):
    """boolean mask of significant voxels from a q volume (NaN = not significant). q == 0 exactly is also not
    significant: the q NIfTIs are zero outside the warp brick (the file is filled only inside it), and BH never gives an
    exact 0 for a t-test with n = 8."""
    q = np.nan_to_num(np.asarray(q, np.float64), nan=1.0)
    return (q < Q) & (q > 0)
