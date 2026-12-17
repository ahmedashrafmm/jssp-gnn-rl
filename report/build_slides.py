"""Build the presentation (report/JSSP_GNN_RL_Presentation.pptx) from results/ and figures/.

Every number on the slides is read from the files written by the notebook.  Run:  python report/build_slides.py
"""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

from common import Results, SETS, FIG, ROOT
from slides_text import TEXT

R = Results()
T = TEXT(R)
OUT = ROOT / "report" / "JSSP_GNN_RL_Presentation.pptx"

NAVY, NAVY2 = RGBColor(0x14, 0x23, 0x3A), RGBColor(0x24, 0x3B, 0x5E)
AMBER, TEAL = RGBColor(0xF2, 0xA5, 0x41), RGBColor(0x1B, 0xAF, 0x7A)
INK, INK2, MUTED = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x45, 0x45, 0x45), RGBColor(0x77, 0x77, 0x77)
WHITE, CARD = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xF1, 0xF4, 0xF8)
SER = {"GIN-PPO": "2A78D6", "MLP-PPO": "EB6834", "GIN-BC": "1BAF7A", "GIN-PPO-noME": "EDA100", "GIN-PPO-v1": "6250D6",
       "best rule": "8A8A8A", "MOR": "E87BA4", "MWKR": "008300", "SPT": "E34948"}
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        for chunk in (para if isinstance(para, list) else [(para, {})]):
            t, o = chunk if isinstance(chunk, tuple) else (chunk, {})
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25))))
        pPr.set("indent", str(-Emu(Inches(0.25))))
        from pptx.oxml.ns import qn
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        parts = it if isinstance(it, list) else [(it, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.name = BODY
            r.font.color.rgb = o.get("color", color)
    return tb


def card(slide, x, y, w, h, fill=CARD):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def title(slide, t, sub=None):
    text(slide, Inches(0.6), Inches(0.45), Inches(12.1), Inches(0.8), t, size=34, bold=True, font=HEAD, color=NAVY)
    if sub:
        text(slide, Inches(0.6), Inches(1.2), Inches(12.1), Inches(0.5), sub, size=16, color=INK2)


def footer(slide, n):
    text(slide, Inches(0.6), Inches(7.0), Inches(9), Inches(0.3), "Graph RL for Job-Shop Scheduling", size=10, color=MUTED)
    text(slide, Inches(11.7), Inches(7.0), Inches(1.0), Inches(0.3), str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(path), x, y, w, h)


def stat(slide, x, y, w, value, label, color=NAVY):
    text(slide, x, y, w, Inches(0.9), value, size=40, bold=True, color=color, font=HEAD)
    text(slide, x, y + Inches(0.85), w, Inches(0.8), label, size=13, color=INK2)


def style_chart(chart, legend=True):
    chart.font.size = Pt(12)
    chart.font.name = BODY
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.font.color.rgb = INK2
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK2
    ca.format.line.color.rgb = RGBColor(0xAA, 0xAA, 0xAA)


n = 0
# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK); n += 1; bg(s, NAVY)
text(s, Inches(0.8), Inches(1.6), Inches(11.5), Inches(1.6), "Graph Reinforcement Learning for Job-Shop Scheduling",
     size=44, bold=True, color=WHITE, font=HEAD)
text(s, Inches(0.8), Inches(3.2), Inches(11.5), Inches(0.9),
     "A GIN + PPO dispatching policy, evaluated against dispatching rules, non-GNN and non-RL baselines, and an exact solver",
     size=20, color=RGBColor(0xCF, 0xD8, 0xE6))
text(s, Inches(0.8), Inches(5.0), Inches(11.5), Inches(1.4),
     ["Project 2 — Graph RL for Dynamic Job-Shop Scheduling",
      "[Student name 1 — ID]   ·   [Student name 2 — ID]   ·   [Course]   ·   [Instructor]"],
     size=16, color=AMBER)

# 2 ---------------------------------------------------------------- problem
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Scheduling jobs on machines is NP-hard — factories use simple rules")
bullets(s, Inches(0.6), Inches(1.6), Inches(5.6), Inches(4.8), T["problem_bullets"], size=17)
picture(s, FIG / "fig_gantt.png", Inches(6.5), Inches(1.45), h=Inches(5.3))
footer(s, n)

# 3 ---------------------------------------------------------------- questions
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Research questions")
for i, (q, d) in enumerate(T["questions"]):
    x = Inches(0.6 + (i % 2) * 6.15); y = Inches(1.55 + (i // 2) * 2.6)
    card(s, x, y, Inches(5.9), Inches(2.3))
    text(s, x + Inches(0.3), y + Inches(0.25), Inches(5.3), Inches(0.5), q, size=20, bold=True, color=NAVY, font=HEAD)
    text(s, x + Inches(0.3), y + Inches(0.85), Inches(5.3), Inches(1.4), d, size=15, color=INK2)
footer(s, n)

# 4 ---------------------------------------------------------------- graph
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "The partial schedule is a graph that grows with every decision")
picture(s, FIG / "fig_graph_example.png", Inches(0.5), Inches(1.5), w=Inches(7.6))
bullets(s, Inches(8.5), Inches(1.7), Inches(4.3), Inches(5.0), T["graph_bullets"], size=15)
footer(s, n)

# 5 ---------------------------------------------------------------- MDP
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Environment: dispatching as a Markov decision process")
for i, (h_, d) in enumerate(T["mdp_cards"]):
    x = Inches(0.6 + (i % 3) * 4.1); y = Inches(1.55 + (i // 3) * 2.65)
    card(s, x, y, Inches(3.85), Inches(2.4))
    text(s, x + Inches(0.25), y + Inches(0.2), Inches(3.4), Inches(0.45), h_, size=19, bold=True, color=NAVY, font=HEAD)
    text(s, x + Inches(0.25), y + Inches(0.75), Inches(3.4), Inches(1.6), d, size=14, color=INK2)
footer(s, n)

# 6 ---------------------------------------------------------------- architecture
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Proposed model: GIN encoder + actor–critic trained with PPO")
picture(s, FIG / "fig_architecture.png", Inches(0.6), Inches(1.45), w=Inches(12.1))
text(s, Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.6), T["arch_note"], size=14, color=INK2)
footer(s, n)

# 7 ---------------------------------------------------------------- setup
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Experimental setup: fair baselines, 5 seeds, unseen test sets")
card(s, Inches(0.6), Inches(1.55), Inches(6.0), Inches(5.1))
text(s, Inches(0.9), Inches(1.75), Inches(5.4), Inches(0.5), "Compared methods", size=20, bold=True, color=NAVY, font=HEAD)
bullets(s, Inches(0.9), Inches(2.35), Inches(5.5), Inches(4.2), T["methods"], size=14)
card(s, Inches(6.85), Inches(1.55), Inches(5.9), Inches(5.1))
text(s, Inches(7.15), Inches(1.75), Inches(5.4), Inches(0.5), "Protocol", size=20, bold=True, color=NAVY, font=HEAD)
bullets(s, Inches(7.15), Inches(2.35), Inches(5.4), Inches(4.2), T["protocol"], size=14)
footer(s, n)

# 8 ---------------------------------------------------------------- main result chart
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, T["main_title"], T["main_sub"])
cd = CategoryChartData()
cd.categories = [x.replace("Taillard 15x15", "Taillard") for x in SETS]
series = [("GIN + PPO (proposed)", "GIN-PPO"), ("MLP + PPO (no GNN)", "MLP-PPO"), ("GIN + BC (no RL)", "GIN-BC"),
          ("Best rule", "best rule")]
for label, key in series:
    vals = [R.g(st, R.best_rule(st)) if key == "best rule" else R.g(st, key) for st in SETS]
    cd.add_series(label, [round(v, 1) for v in vals])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.75), Inches(8.4), Inches(5.1), cd)
ch = gf.chart
style_chart(ch)
ch.plots[0].gap_width = 70
ch.plots[0].overlap = -5
for ser, (_, key) in zip(ch.series, series):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = RGBColor.from_string(SER[key])
ch.value_axis.has_title = True
ch.value_axis.axis_title.text_frame.text = "optimality gap (%) — lower is better"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
card(s, Inches(9.3), Inches(1.75), Inches(3.45), Inches(5.1))
for i, (v, l) in enumerate(T["main_stats"]):
    stat(s, Inches(9.55), Inches(1.95 + i * 1.65), Inches(3.0), v, l)
footer(s, n)

# 9 ---------------------------------------------------------------- ablation / diagnosis
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, T["abl_title"], T["abl_sub"])
cd = CategoryChartData()
cd.categories = [x.replace("Taillard 15x15", "Taillard") for x in SETS]
abl = [("Final GIN + PPO", "GIN-PPO"), ("w/o machine edges", "GIN-PPO-noME"), ("v1: fixed-scale features", "GIN-PPO-v1")]
for label, key in abl:
    cd.add_series(label, [round(R.g(st, key), 1) for st in SETS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.75), Inches(7.6), Inches(5.1), cd)
ch = gf.chart
style_chart(ch)
ch.plots[0].gap_width = 70
for ser, (_, key) in zip(ch.series, abl):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = RGBColor.from_string(SER[key])
ch.value_axis.has_title = True
ch.value_axis.axis_title.text_frame.text = "optimality gap (%)"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
bullets(s, Inches(8.55), Inches(1.85), Inches(4.25), Inches(5.0), T["abl_bullets"], size=14)
footer(s, n)

# 10 --------------------------------------------------------------- robustness & runtime
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, T["rob_title"], T["rob_sub"])
cd = CategoryChartData()
ks = sorted(R.rob.k.unique())
cd.categories = [f"{k} windows" for k in ks]
rob_series = [("GIN + PPO", "GIN-PPO"), ("MLP + PPO", "MLP-PPO"), ("MWKR rule", "MWKR"), ("MOR rule", "MOR")]
for label, key in rob_series:
    cd.add_series(label, [round(R.rob_val(k, key), 1) for k in ks])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.75), Inches(6.6), Inches(5.0), cd)
ch = gf.chart
style_chart(ch)
for ser, (_, key) in zip(ch.series, rob_series):
    ser.format.line.color.rgb = RGBColor.from_string(SER[key])
    ser.format.line.width = Pt(2.5)
    ser.smooth = False
    ser.marker.size = 9
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = RGBColor.from_string(SER[key])
    ser.marker.format.line.color.rgb = RGBColor.from_string(SER[key])
ch.value_axis.has_title = True
ch.value_axis.axis_title.text_frame.text = "gap to clairvoyant CP-SAT (%)"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
# runtime table
rows = T["runtime_rows"]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(7.6), Inches(1.9), Inches(5.15), Inches(0.42 * (len(rows) + 1))).table
for j, hname in enumerate(["Method", "15×15", "20×15"]):
    c = tbl.cell(0, j); c.text = hname
    c.fill.solid(); c.fill.fore_color.rgb = NAVY2
    for p in c.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(13); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = BODY
for i, row in enumerate(rows, start=1):
    for j, v in enumerate(row):
        c = tbl.cell(i, j); c.text = v
        c.fill.solid(); c.fill.fore_color.rgb = CARD if i % 2 else WHITE
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            for r in p.runs:
                r.font.size = Pt(13); r.font.color.rgb = INK; r.font.name = BODY
tbl.columns[0].width = Inches(2.55); tbl.columns[1].width = Inches(1.3); tbl.columns[2].width = Inches(1.3)
text(s, Inches(7.6), Inches(1.45), Inches(5.2), Inches(0.4), "Time per instance", size=16, bold=True, color=NAVY, font=HEAD)
text(s, Inches(7.6), Inches(2.0) + Inches(0.42 * (len(rows) + 1)), Inches(5.15), Inches(1.4), T["runtime_note"],
     size=13, color=INK2)
footer(s, n)

# 11 --------------------------------------------------------------- conclusion
s = prs.slides.add_slide(BLANK); n += 1; bg(s, NAVY)
text(s, Inches(0.6), Inches(0.45), Inches(12.1), Inches(0.8), "Conclusions, limitations and next steps", size=34,
     bold=True, color=WHITE, font=HEAD)
cols = [("What we found", T["conclusions"]), ("Limitations", T["limitations"]), ("Next steps", T["future"])]
for i, (h_, items) in enumerate(cols):
    x = Inches(0.6 + i * 4.1)
    card(s, x, Inches(1.5), Inches(3.85), Inches(5.2), fill=NAVY2)
    text(s, x + Inches(0.25), Inches(1.7), Inches(3.4), Inches(0.5), h_, size=20, bold=True, color=AMBER, font=HEAD)
    bullets(s, x + Inches(0.25), Inches(2.3), Inches(3.4), Inches(4.3), items, size=14, color=WHITE)

# 12 --------------------------------------------------------------- reproducibility & references
s = prs.slides.add_slide(BLANK); n += 1; bg(s, WHITE)
title(s, "Reproducibility and references")
card(s, Inches(0.6), Inches(1.55), Inches(5.6), Inches(5.1))
text(s, Inches(0.9), Inches(1.75), Inches(5.0), Inches(0.5), "Source code", size=20, bold=True, color=NAVY, font=HEAD)
bullets(s, Inches(0.9), Inches(2.35), Inches(5.0), Inches(4.2), T["repro"], size=14)
text(s, Inches(6.6), Inches(1.6), Inches(6.1), Inches(0.5), "Key references", size=20, bold=True, color=NAVY, font=HEAD)
bullets(s, Inches(6.6), Inches(2.2), Inches(6.1), Inches(4.5), T["refs"], size=13)
footer(s, n)

prs.save(OUT)
print("saved", OUT, n, "slides")
