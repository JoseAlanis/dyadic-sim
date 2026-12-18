"""Bundle static figures, session-level counts and a standalone interactive viewer."""

import base64
import json
import os
import zipfile
from pathlib import Path

import pandas as pd

from dyadic_sim.core.vocabulary import KEYS

root = Path(os.environ.get("V6_REPLICATION_OUT", "data/results/v6-symptoms-20261218"))
pages = json.loads((root / "pages.json").read_text())
for page in pages:
    page["src"] = (
        "data:image/png;base64,"
        + base64.b64encode(
            (root / "figures" / (page["name"] + ".png")).read_bytes()
        ).decode()
    )
d = pd.read_csv(root / "targets.csv")
ev = pd.read_csv(root / "evidence.csv").query("speaker=='patient' and panel=='PHQ-9'")
data = []
for r in d.itertuples():
    evidence = ev[
        (ev.session_id == r.session_id) & (ev["item"] == r.target)
    ].sort_values("turn")
    assert bool(len(evidence)) == r.hit
    data.append(
        {
            "pair": r.pair,
            "target": KEYS.index(r.target),
            "level": r.level,
            "rep": r.replication,
            "sid": r.session_id,
            "first": r.first,
            "phrase": r.echo_turn,
            "evidence": evidence[["turn", "matched", "evidence"]]
            .drop_duplicates()
            .values.tolist(),
        }
    )
assert len(data) == 540
html = (
    Path(__file__)
    .with_name("template.html")
    .read_text()
    .replace("/*PAGES*/", json.dumps(pages))
    .replace("/*DATA*/", json.dumps(data).replace("</", "<\\/"))
)
(root / "viewer.html").write_text(html)
with zipfile.ZipFile(root / "v6-plots.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for page in pages:
        for ext in ("svg", "png"):
            name = f"figures/{page['name']}.{ext}"
            z.write(root / name, name)
    for name in (
        "sessions.csv",
        "targets.csv",
        "heatmap-values.csv",
        "matches.csv",
        "evidence.csv",
        "timing.csv",
        "contrasts.csv",
        "embeddings.csv",
        "pages.json",
        "v6-figures.pdf",
        "viewer.html",
    ):
        z.write(root / name, name)
    for name in ("measure.py", "plot.py", "package.py", "template.html"):
        z.write(Path(__file__).with_name(name), name)
    z.write(Path(__file__).resolve().parents[1] / "README.md", "README.md")
