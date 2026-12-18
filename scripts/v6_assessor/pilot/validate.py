import csv
import json
import os
from pathlib import Path

from docx import Document
from pypdf import PdfReader

p = Path(os.environ.get("V6_PILOT_OUT", "data/results/v6-assessor-comparison"))
doc = Document(p / "v6-assessor-report.docx")
pdf = PdfReader(p / "v6-assessor-report.pdf")
assert len(doc.inline_shapes) == 2 and len(pdf.pages) == 2
assert (
    "Results" not in pdf.pages[0].extract_text()
    and "Results" in pdf.pages[1].extract_text()
)
assert len(doc.tables[0].rows) == 5
items = list(csv.DictReader((p / "pilot-items.csv").open()))
assert len(items) == 840
for j, panel in enumerate(["local", "mistral", "qwen", "llama"]):
    t = [r for r in items if r["panel"] == panel]
    assert len(t) == 210 and len({r["session_id"] for r in t}) == 10
    scored = [r for r in t if r["score"]]
    elevated = [r for r in scored if float(r["score"]) > 0]
    v = [
        len(scored),
        len(elevated),
        sum(r["target"] == "True" for r in elevated),
        sum(r["condition"] == "none" for r in elevated),
    ]
    actual = [
        int(cell.text.split("/")[0]) for cell in doc.tables[0].rows[j + 1].cells[2:]
    ]
    print(panel, actual)
    assert actual == v
for model, exp in zip(["v6", "saia"], [(145, 161), (156, 156)], strict=False):
    quotes = []
    for path in (
        Path("data/mistral_v6_1T7Te0OL/data/results/rubric_judge_eval") / model
    ).glob("sessions/*/rubric_scores.json"):
        data = json.loads(path.read_text())
        for test in data["instruments"].values():
            for item in test["items"].values():
                quotes.extend(c["grounded"] for c in item["quote_checks"])
    assert (sum(quotes), len(quotes)) == exp
    print(model, exp)
print("Verified all numeric summaries, both figures and both pages")
