"""Render the verified 30-session pilot report and comparison heatmaps."""

import csv
import os
from functools import lru_cache
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageColor, ImageDraw, ImageFont

doc = Document()
s = doc.sections[0]
s.page_width = Inches(8.5)
s.page_height = Inches(11)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)


def element(elm, key, **attr):
    x = OxmlElement("w:" + key)
    for k, v in attr.items():
        x.set(qn("w:" + k), str(v))
    elm.append(x)
    return x


for name, sz in [("Normal", 12), ("Heading 1", 15), ("Title", 18)]:
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    st.font.size = Pt(sz)
    st.font.color.rgb = RGBColor.from_string("000000")
    st.font.bold = name != "Normal"
    for f in st.element.xpath(".//w:rFonts"):
        for k in list(f.attrib):
            if "theme" in k.lower():
                del f.attrib[k]
    for x in st.element.xpath(".//w:pBdr|.//w:spacing[@w:val]"):
        x.getparent().remove(x)
    p = st.paragraph_format
    p.line_spacing = 1.1
    p.space_before = Pt(12 if name == "Heading 1" else 0)
    p.space_after = Pt(6)
    if name != "Normal":
        p.keep_with_next = True
root = Path(os.environ.get("V6_PILOT_OUT", "data/results/v6-assessor-comparison"))
rows = list(csv.DictReader((root / "pilot-items.csv").open()))
order = [
    "none",
    "lack_of_pleasure",
    "depressed_mood",
    "sleep_problems",
    "low_energy",
    "appetite_changes",
    "feelings_of_failure_or_guilt",
    "concentration_problems",
    "psychomotor_changes",
    "thoughts_of_death_or_self_harm",
]
items = [
    "reported_sadness",
    "inner_tension",
    "reduced_sleep",
    "reduced_appetite",
    "concentration_difficulties",
    "lassitude",
    "inability_to_feel",
    "pessimistic_thoughts",
    "suicidal_thoughts",
    "nervous_anxious_on_edge",
    "uncontrollable_worry",
    "worrying_too_much",
    "trouble_relaxing",
    "restlessness",
    "irritability",
    "feeling_afraid",
    "anxiety_frequency",
    "anxiety_intensity",
    "avoidance",
    "work_school_home_interference",
    "social_interference",
]
names = [
    "Reported sadness",
    "Inner tension",
    "Reduced sleep",
    "Reduced appetite",
    "Concentration",
    "Lassitude",
    "Inability to feel",
    "Pessimistic thoughts",
    "Suicidal thoughts",
    "Feeling anxious",
    "Uncontrollable worry",
    "Excessive worrying",
    "Trouble relaxing",
    "Restlessness",
    "Irritability",
    "Feeling afraid",
    "Anxiety frequency",
    "Anxiety intensity",
    "Avoidance",
    "Work or home impact",
    "Social impact",
]
panels = {
    "local": "Qwen2.5 14B",
    "mistral": "Mistral Nemo",
    "qwen": "Qwen 3.5 397B",
    "llama": "Llama 3.1",
}
scale = 7
ink = "#102f43"
slate = "#455f71"
gray = "#eff2f5"
blue = "#c3d6e8"
tangerine = "#e87312"
grid = {(r["panel"], r["condition"], r["item"]): r for r in rows}
assert len(grid) == len(rows) == 840


@lru_cache(None)
def font(size, bold=False, wide=False):
    style = "Bold" if bold else "Regular"
    file = (
        "/usr/share/fonts/truetype/lato/Lato-" + style + ".ttf"
        if wide
        else "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-"
        + style
        + ".ttf"
    )
    return ImageFont.truetype(file, round(size * scale))


def ramp(v):
    colors = ["#c7efe6", "#76c9b8", "#18897f", "#005453"]
    t = min(1, v) * 3
    a = min(2, int(t))
    w = t - a
    return tuple(
        round((1 - w) * l + w * r)
        for l, r in zip(
            ImageColor.getrgb(colors[a]), ImageColor.getrgb(colors[a + 1]), strict=False
        )
    )


def chart(first):
    keys = ["local", "mistral"] if first else ["mistral", "qwen", "llama"]
    H = 344 if first else 290
    im = Image.new("RGB", (468 * scale, H * scale), "white")
    d = ImageDraw.Draw(im)

    def rect(x, y, x1, y1, fill, outline=None, stroke=0):
        d.rectangle(
            [round(q * scale) for q in (x, y, x1, y1)],
            fill=fill,
            outline=outline,
            width=round(stroke * scale),
        )

    def txt(x, y, text, size=8, bold=False, wide=False, color=ink, anchor="mm"):
        f = font(size, bold, wide)
        d.text(
            (round(scale * x), round(scale * y)),
            text,
            font=f,
            anchor=anchor,
            fill=color,
        )

    h = (H - 60) / 21
    left = 117
    gap = 8 if first else 6
    width = (468 - left - (len(keys) - 1) * gap) / len(keys)
    w = width / 10
    txt(0, 7, "Assessor" if first else "Patient model", 10.4, True, True, ink, "lm")
    txt(0, 20, "Assigned symptom", 9, True, True, slate, "lm")
    for j, key in enumerate(keys):
        x = left + j * (width + gap)
        text = "DeepSeek V4.1 Flash" if first and j else panels[key]
        txt(x + width / 2, 7, text, 11, True, True)
        for c, cond in enumerate(order):
            cx = x + (c + 0.5) * w
            txt(cx, 20, "C" if c == 0 else str(c), 9, True, True, slate)
            for i, it in enumerate(items):
                r = grid[key, cond, it]
                sec = 0 if i < 9 else 1 if i < 16 else 2
                y = 27 + h * i + 5 * sec
                if c == 0 and j == 0:
                    if i in (0, 9, 16):
                        txt(
                            0,
                            y + h / 2,
                            ["MADRS", "GAD-7", "OASIS"][sec],
                            8.3,
                            True,
                            True,
                            "#00675e",
                            "lm",
                        )
                        txt(
                            0,
                            y + 1.5 * h,
                            "0–" + r["max_score"],
                            8.7,
                            True,
                            True,
                            slate,
                            "lm",
                        )
                    txt(
                        left - 5,
                        y + h / 2,
                        names[i],
                        9.2 if first else 9.0,
                        True,
                        False,
                        ink,
                        "rm",
                    )
                score = None if not r["score"] else int(float(r["score"]))
                ratio = (score or 0) / int(r["max_score"])
                bg = gray if score is None else blue if not score else ramp(ratio)
                rect(
                    x + c * w + 0.23,
                    y + 0.23,
                    x + (c + 1) * w - 0.23,
                    y + h - 0.23,
                    bg,
                    tangerine if r["target"] == "True" else None,
                    1.08 if r["target"] == "True" else 0,
                )
                color = (
                    "#7a8a95" if score is None else "white" if ratio >= 0.64 else ink
                )
                txt(
                    cx,
                    y + h / 2,
                    "–" if score is None else str(score),
                    9.2 if first else 8.6,
                    score is not None,
                    True,
                    color,
                )
        rect(x + w - 0.33, 27, x + w + 0.33, H - 23, "#94a9bb")
    y = H - 8
    for x, face, lab, code in [
        (0, gray, "Insufficient evidence", "–"),
        (124, blue, "Score of zero", "0"),
        (215, ramp(0.72), "Above zero", ""),
        (350, "white", "Mapped target", ""),
    ]:
        rect(
            x,
            y - 5,
            x + 10,
            y + 5,
            face,
            tangerine if x == 350 else None,
            1.1 if x == 350 else 0,
        )
        if code:
            txt(x + 5, y, code, 8.5, True, True)
        txt(x + 15, y, lab, 8.6, True, True, ink, "lm")
    path = root / ("assessor-comparison.png" if first else "patient-comparison.png")
    im.save(path, dpi=(504, 504))
    return str(path)


def plot(first):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(chart(first), width=Inches(6.5))
    shape._inline.docPr.set(
        "descr",
        "Qwen2.5 14B and DeepSeek scoring identical Mistral Nemo sessions."
        if first
        else "DeepSeek ratings for Mistral Nemo, Qwen 3.5 397B and Llama 3.1 patient sessions.",
    )


def note(text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.04
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.font.size = Pt(10.5)


def head(t, first=False):
    p = doc.add_heading(t, 1)
    p.paragraph_format.space_before = Pt(0 if first else 8)
    p.paragraph_format.space_after = Pt(5)
    return p


def para(b, body):
    p = doc.add_paragraph()
    p.add_run(b + " ").bold = True
    p.add_run(body)


key = "C = control, 1 = loss of interest, 2 = low mood, 3 = sleep problems, 4 = low energy, 5 = appetite change, 6 = guilt or failure, 7 = poor concentration, 8 = psychomotor change, 9 = thoughts of death or self-harm."
title = "Comparing LLM assessors and simulated patients"
doc.core_properties.title = title
doc.core_properties.author = "Dyadic Sim"
doc.add_paragraph(title, "Title")
head("Data and models", True)
para(
    "Data.",
    "We used 30 v6 pilot sessions with one patient profile, a cognitive behavioral therapy format and 10 patient replies per session. Each patient model generated one control session and nine sessions with a different PHQ-9 symptom set to “nearly every day.” DeepSeek did not rate the 540 separate replication sessions.",
)
para(
    "Models.",
    "Mistral Nemo played the therapist for both Mistral Nemo and Qwen 3.5 397B patients. Llama 3.1 played both roles in the third pairing. The assessors were Qwen2.5 14B and DeepSeek V4.1 Flash.",
)
head("1. Two assessors scoring the same Mistral Nemo sessions")
note(
    "Each column represents one conversation. Both assessors scored the same 21 items in each of the 10 transcripts. The orange outline marks the item mapped to the assigned symptom."
)
plot(True)
note(key)
note(
    "Darker teal indicates a higher score relative to each scale’s maximum. A dash means the assessor lacked enough evidence to score the item. Zero is an explicit rating."
)
head(
    "2. DeepSeek scoring three patient models", True
).paragraph_format.page_break_before = True
note(
    "Each panel shows 10 sessions. The Mistral Nemo panel repeats the DeepSeek ratings from Figure 1."
)
plot(False)
note(key)
head("Results")


def summary(key):
    vals = [r for r in rows if r["panel"] == key]
    assert len(vals) == 210
    pos = [r for r in vals if r["score"] and float(r["score"]) > 0]
    return [
        sum(r["score"] != "" for r in vals),
        len(pos),
        sum(r["target"] == "True" for r in pos),
        sum(r["condition"] == "none" for r in pos),
    ]


assert summary("local") == [82, 63, 2, 6] and summary("mistral") == [53, 19, 0, 4]
assert summary("qwen") == [114, 13, 7, 0]
both = [
    (grid["local", c, k]["score"], grid["mistral", c, k]["score"])
    for c in order
    for k in items
    if grid["local", c, k]["score"] and grid["mistral", c, k]["score"]
]
assert len(both) == 41 and sum(a == b for a, b in both) == 21
para(
    "Assessor comparison.",
    "DeepSeek gave 19 scores above zero on Mistral transcripts, compared with 63 for Qwen2.5. The assessors agreed exactly on 21 of the 41 items both scored.",
)
tbl = [["Assessor", "Patient", "Scored", "Above zero", "Target > 0", "Control > 0"]]
for k in ["local", "mistral", "qwen", "llama"]:
    n, pos, target, control = summary(k)
    tbl.append(
        [
            "Qwen2.5" if k == "local" else "DeepSeek",
            panels["mistral" if k == "local" else k],
            f"{n}/210",
            f"{pos}/210",
            f"{target}/9",
            f"{control}/21",
        ]
    )
t = doc.add_table(rows=5, cols=6)
t.autofit = False
w = [1, 1.35, 0.86, 1.09, 1.06, 1.14]
for c, v in zip(t.columns, w, strict=False):
    c.width = Inches(v)
b = element(t._tbl.tblPr, "tblBorders")
for x in ("top", "bottom", "left", "right", "insideH", "insideV"):
    element(b, x, val="single", sz="4", color="D9D9D9")
m = element(t._tbl.tblPr, "tblCellMar")
for k in ("left", "right", "top", "bottom"):
    element(m, k, w="68", type="dxa")
for i, row in enumerate(tbl):
    if i == 0:
        element(t.rows[i]._tr.get_or_add_trPr(), "tblHeader")
    for j, v in enumerate(row):
        c = t.cell(i, j)
        c.width = Inches(w[j])
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        element(
            c._tc.get_or_add_tcPr(),
            "shd",
            fill=["294962", "FFFFFF", "F0F4F7", "FFFFFF", "F0F4F7"][i],
        )
        p = c.paragraphs[0]
        p.alignment = Align.RIGHT if j >= 2 else Align.LEFT
        pf = p.paragraph_format
        pf.space_after = Pt(0)
        pf.line_spacing = 1.02
        pf.keep_with_next = i == 0
        r = p.add_run(v)
        r.font.size = Pt(11)
        r.bold = not i
        if not i:
            r.font.color.rgb = RGBColor.from_string("FFFFFF")
note(
    "“Scored” includes zeros. Targets are the outlined cells. Control ratings come from column C."
)
assert summary("llama")[2] == 0
para(
    "Patient comparison.",
    "DeepSeek scored 7 of 9 targets above zero for Qwen 3.5 and none for Mistral Nemo or Llama. It lacked evidence to rate Qwen’s low energy and psychomotor targets.",
)
para(
    "Limits.",
    "One session per condition and no clinician ratings limit the comparison. The Llama pairing also changes the therapist, so its results reflect both models.",
)
doc.save(root / "v6-assessor-report.docx")
