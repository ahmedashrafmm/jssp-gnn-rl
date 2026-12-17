"""Build the Word report (report/JSSP_GNN_RL_Report.docx) from results/ and figures/.

Every number in the report is read from the CSV/JSON files written by the notebook.
Run:  python report/build_report.py
"""
import pathlib

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor, Cm

from common import Results, NAMES, SETS, METHOD_ORDER, RULES, FIG, ROOT
from narrative import NARRATIVE

R = Results()
OUT = ROOT / "report" / "JSSP_GNN_RL_Report.docx"
INK = RGBColor(0x1A, 0x1A, 0x1A)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size in (("Title", 26), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
    s = st[name]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = ACCENT if name != "Title" else INK
    s.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.keep_with_next = True
    rpr = s.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
cap_style = st.add_style("CaptionText", 1)
cap_style.base_style = st["Normal"]
cap_style.font.size = Pt(9.5)
cap_style.font.italic = True
cap_style.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
cap_style.paragraph_format.space_after = Pt(10)

_fig_n, _tab_n = [0], [0]


def para(text, style=None, bold_prefix=None, align=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    _add_inline(p, text)
    if align:
        p.alignment = align
    return p


def _add_inline(p, text):
    """Very small markup: **bold** and *italic*."""
    import re
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if tok.startswith("**"):
            p.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and len(tok) > 1:
            p.add_run(tok[1:-1]).italic = True
        elif tok:
            p.add_run(tok)


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        _add_inline(p, it)


def numbered(items):
    for it in items:
        p = doc.add_paragraph(style="List Number")
        _add_inline(p, it)


def figure(path, caption, width=6.3):
    _fig_n[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    para(f"Figure {_fig_n[0]}. {caption}", style="CaptionText", align=WD_ALIGN_PARAGRAPH.CENTER)
    return _fig_n[0]


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, caption, widths=None, bold_rows=(), font=9.5):
    _tab_n[0] += 1
    cp = para(f"Table {_tab_n[0]}. {caption}", style="CaptionText")
    cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(font)
        _shade(c, "DCE6F0")
    for ri, row in enumerate(rows, start=1):
        for ci, v in enumerate(row):
            c = t.rows[ri].cells[ci]
            c.text = ""
            r = c.paragraphs[0].add_run(str(v)); r.font.size = Pt(font)
            if ri - 1 in bold_rows:
                r.bold = True
            if ci > 0:
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for w, c in zip(widths, row.cells):
                c.width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return _tab_n[0]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_page_number_footer():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind); run._r.append(el)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text; run._r.append(el)


# ---------------------------------------------------------------- title page
add_page_number_footer()
for _ in range(4):
    doc.add_paragraph()
para("UNDERGRADUATE PROJECT — EXPERIMENTAL RESULTS REPORT", align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].font.color.rgb = ACCENT
t = doc.add_paragraph(style="Title"); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run("Graph Reinforcement Learning for Job-Shop Scheduling")
para("Project 2 — Graph RL for Dynamic Job-Shop Scheduling: a GIN + PPO dispatching policy evaluated against "
     "dispatching rules, non-graph and non-RL baselines, and an exact solver", align=WD_ALIGN_PARAGRAPH.CENTER)
for _ in range(3):
    doc.add_paragraph()
for label, value in (("Course / Department", "[Course name — Department]"),
                     ("Students (names / IDs)", "[Student name 1 — ID]   [Student name 2 — ID]"),
                     ("Instructor", "[Instructor name]"),
                     ("Submission date", "[Submission date]"),
                     ("Source code", "https://github.com/ahmedashrafmm/jssp-gnn-rl")):
    p = para(value, bold_prefix=f"{label}:  ", align=WD_ALIGN_PARAGRAPH.CENTER)
page_break()

# ---------------------------------------------------------------- body
for block in NARRATIVE(R):
    kind = block[0]
    if kind == "h1":
        doc.add_heading(block[1], level=1)
    elif kind == "h2":
        doc.add_heading(block[1], level=2)
    elif kind == "p":
        para(block[1])
    elif kind == "bullets":
        bullets(block[1])
    elif kind == "numbered":
        numbered(block[1])
    elif kind == "figure":
        figure(FIG / block[1], block[2], *(block[3:] or []))
    elif kind == "table":
        table(*block[1:])
    elif kind == "pagebreak":
        page_break()
    elif kind == "refs":
        for i, ref in enumerate(block[1], start=1):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.add_run(f"[{i}]  ").bold = True
            _add_inline(p, ref)
            for r in p.runs:
                r.font.size = Pt(10)

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print("saved", OUT, f"({_fig_n[0]} figures, {_tab_n[0]} tables)")
