"""Supplementary Figure 2 - dlPul's coupling with the cortex beyond the other thalamic regions, and theirs beyond dlPul.

    python analysis/2_correlation/partial_beyond_regions.py compute   # once: group maps
    python figures/figS_dlpul_beyond_others.py prep                    # flat-map inputs: {OUT}/figures/paper/flat_src/s05p_*.npz
    python lib/paper_flat.py --allcat                                  # render them with pycortex (Linux / WSL)
    python figures/figS_dlpul_beyond_others.py --allcat                # -> {OUT}/figures/paper_code/figS_dlpul_beyond_others_allcat.{png,pdf}

"dlPul beyond X" = dlPul's coupling with a cortical vertex after removing what dlPul shares with X's image-driven
signal (noise-corrected partial correlation; analysis/2_correlation/partial_beyond_regions.py).
A  dlPul beyond vPul, LGN, dmPul, and all three          B  vPul, LGN and dmPul beyond dlPul
Group mean of 8 participants, shown where at least 7 of 8 participants agree in sign.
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
MAPS = [("dl_vPul", "dlPul", "dlPul beyond vPul"), ("dl_LGN", "dlPul", "dlPul beyond LGN"),
        ("dl_dmPul", "dlPul", "dlPul beyond dmPul"), ("dl_all", "dlPul", "dlPul beyond vPul + LGN + dmPul"),
        ("vPul_dl", "vPul", "vPul beyond dlPul"), ("LGN_dl", "LGN", "LGN beyond dlPul"),
        ("dmPul_dl", "dmPul", "dmPul beyond dlPul")]
VMAX = 0.03


def prep():
    """a, b: group mean where >= 7 of 8 participants agree in sign -> flat_src/s05p_{map}.npz."""
    z = np.load(GF / "s05_partial_maps.npz")
    FLATSRC.mkdir(parents=True, exist_ok=True)
    for name, *_ in MAPS:
        n = z[f"npos__{name}"].astype(int)
        m = np.where((n >= 7) | (n <= 1), z[f"mean__{name}"], np.nan).astype(np.float32)
        np.savez(FLATSRC / f"s05p_{name}.npz", data=m, vmin=-VMAX, vmax=VMAX, cmap="RdBu_r")
        print(f"  s05p_{name}: {np.isfinite(m).mean():.1%} of vertices shown")
    print("-> now render with: python lib/paper_flat.py  (pycortex)")


def main():
    # titles sit ABOVE each flatmap; panel letters above the titles
    P.style()
    H = 144                                               # A and B only (the area-level panel was removed)
    y = lambda mm: mm / H                                 # mm from the bottom -> figure fraction
    top = lambda t, h: y(H - t - h)                       # axes whose top edge is t mm below the figure top
    fig = plt.figure(figsize=(P.W2, H * P.MM))
    fig.text(0.005, y(H - 3.0), "A", fontsize=8, fontweight="bold", va="center")
    for k, (name, _, ttl) in enumerate(MAPS[:4]):
        r, c = divmod(k, 2)
        ax = fig.add_axes([c * 0.5, top(9.5 + r * 45.0, 38), 0.5, y(38)])
        ax.imshow(P.flatimg(f"s05p_{name}")); ax.axis("off")
        ax.text(0.0, 1.02, ttl, transform=ax.transAxes, fontsize=6.3, fontweight="bold", color=P.SUB["dlPul"],
                va="bottom")
    fig.text(0.005, y(H - 97.5), "B", fontsize=8, fontweight="bold", va="center")
    for k, (name, s, ttl) in enumerate(MAPS[4:]):
        ax = fig.add_axes([k / 3, top(103.0, 28), 1 / 3, y(28)])
        ax.imshow(P.flatimg(f"s05p_{name}")); ax.axis("off")
        ax.text(0.03, 1.03, ttl, transform=ax.transAxes, fontsize=6, fontweight="bold", color=P.SUB[s], va="bottom")
    cax = fig.add_axes([0.3, y(H - 135.5), 0.4, y(1.3)])
    cb = fig.colorbar(ScalarMappable(Normalize(-VMAX, VMAX), "RdBu_r"), cax=cax, orientation="horizontal",
                      ticks=[-VMAX, 0, VMAX])
    cb.set_label("coupling left after removing the other region's noise-free signal (r, different trials); "
                 "shown where >= 7 of 8 participants agree", fontsize=5.2, labelpad=1.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5)
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES_OUT / f"figS_dlpul_beyond_others{P.TAG}.{ext}", dpi=600)
    print("->", C.FIGURES_OUT / f"figS_dlpul_beyond_others{P.TAG}.png")


if __name__ == "__main__":
    prep() if "prep" in sys.argv[1:] else main()
