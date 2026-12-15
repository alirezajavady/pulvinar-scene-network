"""Supplementary Table 1 - coupling of each thalamic region with each cortical area.

    python figures/tableS1.py              -> {OUT}/figures/paper_code/tableS1.{csv,md,docx}

Part a: coupling r between the thalamic region's mean signal and the cortical area's mean signal (different
presentations of the same image; the vertex-wise r of analysis/2_correlation/thal_cortex_roi.py averaged over the area's
fsaverage vertices). Combined categories are the equal-weight mean of their areas: early = V1v, V1d, V2v, V2d, V3v,
V3d, hV4; faces = OFA, FFA (FFA-1, FFA-2); bodies = EBA, FBA (FBA-1, FBA-2); scene = OPA, PPA, RSC.
Part b: unique coupling = noise-corrected partial r (analysis/2_correlation/partial_extra.py): early with the three scene
areas removed; scene (and each scene area) with the seven early visual areas removed.
Statistics: mean of 8 participants with its 95 % CI; t(7) on each participant's value minus the mean of their own
session-preserving shift null (10 000 shifts in part a, 1000 in part b); q = BH-FDR within each part; n = participants
whose own test is significant (one-sided p < .05 against their own null; analysis/5_participant_significance/
sigsubj_counts.py).
Inputs: paper_tables/supp_table1.json (analysis/2_correlation/supp_table1_values.py) and sigsubj/fig1.csv, fig1c.csv.
"""
import csv, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "lib")] + [str(p) for p in sorted((R / "analysis").iterdir()) if p.is_dir()]
import config as C

OUT = C.F1MM_OUT
ST = ["LGN", "vPul", "dlPul", "dmPul"]
PART_A = [("early", "early visual (V1–hV4)"), ("faces", "faces (OFA, FFA)"), ("OFA", "OFA"), ("FFA", "FFA"),
          ("bodies", "bodies (EBA, FBA)"), ("EBA", "EBA"), ("FBA", "FBA"), ("scene", "scene (OPA, PPA, RSC)"),
          ("OPA", "OPA"), ("PPA", "PPA"), ("RSC", "RSC")]
PART_B = [("early", "early visual, scene areas removed"), ("scene", "scene, early visual removed"),
          ("OPA", "OPA, early visual removed"), ("PPA", "PPA, early visual removed"),
          ("RSC", "RSC, early visual removed")]


def fmt_p(p):
    """two significant digits (0.24, 0.031, 0.0035, 0.00081); below 0.0001 as '< 0.0001'."""
    if p < 1e-4:
        return "< 0.0001"
    for lim, d in ((0.1, 2), (0.01, 3), (0.001, 4)):
        if p >= lim:
            return f"{p:.{d}f}"
    return f"{p:.5f}"


def rows():
    V = json.load(open(OUT / "paper_tables" / "supp_table1.json"))           # [mean, lo, hi, t, p, n_above, q]
    nsig = {}
    for part, f in (("raw", "fig1.csv"), ("uniq", "fig1c.csv")):
        for r in csv.DictReader(open(OUT / "sigsubj" / f)):
            nsig[(part, r["structure"], r["region"])] = (int(r["n_sig"]), int(r["n"]))
    out = []
    for part, tag, items in (("a", "raw", PART_A), ("b", "uniq", PART_B)):
        for st in ST:
            for key, name in items:
                m, lo, hi, t, p, _, q = V[f"{tag} {st} {key}"]
                k, n = nsig[(tag, st, key)]
                out.append(dict(part=part, thalamus=st, cortex=name, r=f"{m:.4f}", ci=f"[{lo:.4f}, {hi:.4f}]",
                                t=f"{t:.2f}", p=fmt_p(p), q=fmt_p(q), n=f"{k}/{n}"))
    return out


def write_docx(T, path):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt, Mm
    doc = Document()
    sec = doc.sections[0]
    sec.orientation, sec.page_width, sec.page_height = WD_ORIENT.LANDSCAPE, Mm(297), Mm(210)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Mm(15))
    st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(8)
    doc.add_paragraph().add_run("Supplementary Table 1. Coupling of each thalamic region with each cortical area.").bold = True
    for part, title in (("a", "a  Coupling (r)"), ("b", "b  Unique coupling (noise-corrected partial r)")):
        doc.add_paragraph().add_run(title).bold = True
        rows_ = [r for r in T if r["part"] == part]
        hdr = ["thalamic region", "cortical area", "r" if part == "a" else "partial r", "95% CI", "t(7)", "p", "q (FDR)",
               "n significant"]
        tab = doc.add_table(rows=1 + len(rows_), cols=len(hdr))
        tab.style = "Table Grid"
        for j, h in enumerate(hdr):
            tab.cell(0, j).text = h
            tab.cell(0, j).paragraphs[0].runs[0].bold = True
        for i, r in enumerate(rows_, 1):
            for j, k in enumerate(("thalamus", "cortex", "r", "ci", "t", "p", "q", "n")):
                tab.cell(i, j).text = r[k]
    doc.save(str(path))


def main():
    T = rows()
    C.FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    with open(C.FIGURES_OUT / "tableS1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(T[0])); w.writeheader(); w.writerows(T)
    md = ["| part | thalamic region | cortical area | r | 95% CI | t(7) | p | q | n |", "|" + "---|" * 9]
    md += [f"| {r['part']} | {r['thalamus']} | {r['cortex']} | {r['r']} | {r['ci']} | {r['t']} | {r['p']} | {r['q']} | "
           f"{r['n']} |" for r in T]
    (C.FIGURES_OUT / "tableS1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    try:
        write_docx(T, C.FIGURES_OUT / "tableS1.docx")
    except ImportError:
        print("python-docx not installed: tableS1.docx skipped")
    print(len(T), "rows ->", C.FIGURES_OUT / "tableS1.csv")


if __name__ == "__main__":
    main()
