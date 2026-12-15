"""Supplementary Figure 1 - Figure 1A for each participant.

    python figures/figS_participants_fig1.py prep     # flat-map inputs: {OUT}/figures/paper/flat_src/ps1_{subj}_{region}.npz
    python lib/paper_flat.py --dpi 150 --only ps1_    # render them with pycortex (Linux / WSL)
    python figures/figS_participants_fig1.py          # -> {OUT}/figures/paper_code/figS_participants_fig1.{png,pdf}

Each participant's different-trial correlation between a thalamic region (LGN, vPul, dlPul, dmPul; mean signal of
both hemispheres) and every fsaverage vertex, shown where it is reliable in that participant (r > 1.645 bootstrap SE;
analysis/2_correlation/thal_seed_guest_fsavg.py). Rows = participants, columns = regions; one colour scale.
"""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import config as C
import paper_style as P

GF = C.F1MM_OUT / "guest_fsavg"
FLATSRC = P.FIG / "flat_src"
SUBJ = [f"subj0{i}" for i in range(1, 9)]
STRUCT = ["LGN", "vPul", "dlPul", "dmPul"]
VMAX = 0.05


def prep():
    FLATSRC.mkdir(parents=True, exist_ok=True)
    for s in SUBJ:
        with np.load(GF / f"{s}_guest.npz", allow_pickle=True) as z:
            seeds, kinds = [str(x) for x in z["seeds"]], [str(x) for x in z["kinds"]]
            k = kinds.index("diff")
            r, rel = z["r"][k], z["reliable"][k]
        for g in STRUCT:
            i = seeds.index(f"{g}_both")
            d = np.where(rel[i], r[i], np.nan).astype(np.float32)
            np.savez(FLATSRC / f"ps1_{s}_{g}.npz", data=d, vmin=-VMAX, vmax=VMAX, cmap="RdBu_r")
            print(f"  ps1_{s}_{g}: {np.isfinite(d).mean():.1%} of vertices shown, 99th pct r "
                  f"{np.nanpercentile(d, 99) if np.isfinite(d).any() else np.nan:.3f}")
    print("-> now render with: python lib/paper_flat.py --dpi 150 --only ps1_  (pycortex)")


def main():
    P.style()
    W = 183.0
    TOP, ROW, LEFT, BOT = 8.0, 19.2, 9.0, 15.0
    H = TOP + len(SUBJ) * ROW + BOT
    cw = (W - LEFT) / len(STRUCT)
    fx, fy = (lambda mm: mm / W), (lambda mm: mm / H)
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    for c, g in enumerate(STRUCT):
        fig.text(fx(LEFT + (c + 0.5) * cw), fy(H - 4.0), g, ha="center", va="center", fontsize=7, fontweight="bold",
                 color=P.SUB[g])
    for r, s in enumerate(SUBJ):
        yb = H - TOP - (r + 1) * ROW
        fig.text(fx(LEFT - 1.0), fy(yb + ROW / 2), f"P{r + 1}", ha="right", va="center", fontsize=6.5,
                 fontweight="bold", color=P.INK)
        for c, g in enumerate(STRUCT):
            ax = fig.add_axes([fx(LEFT + c * cw), fy(yb + 0.3), fx(cw), fy(ROW - 0.6)])
            ax.imshow(P.flatimg(f"ps1_{s}_{g}")); ax.axis("off")
    cax = fig.add_axes([0.3, fy(BOT - 6.0), 0.4, fy(1.3)])
    cb = fig.colorbar(ScalarMappable(Normalize(-VMAX, VMAX), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-VMAX, 0, VMAX])
    cb.set_label("correlation with the thalamic region (r, different trials); shown where reliable in the participant",
                 fontsize=5.5, labelpad=1.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_participants_fig1.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / "figS_participants_fig1.png")


if __name__ == "__main__":
    prep() if "prep" in sys.argv[1:] else main()
