"""Recompute the session measures locally from the verified study index."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from dyadic_sim.analysis.embed_core import (
    ReferenceScorer,
    build_references,
    collapse_units,
)
from dyadic_sim.analysis.lexicon_detect import detect_session, detect_therapist
from dyadic_sim.analysis.naive_prevalence import PANELS, TARGET_OF, _clean_pairs
from dyadic_sim.analysis.sessions import n_tokens, text_units
from dyadic_sim.core.vocabulary import KEYS, REFERENCES
from dyadic_sim.scoring.transcript_parser import build_turn_pairs, load_session_source

out = Path(os.environ.get("V6_REPLICATION_OUT", "data/results/v6-symptoms-20261218"))
out.mkdir(parents=True, exist_ok=True)
study = Path("data/v6_replications")
realism = Path("data/results/realism-replications-20261218")
index = study / "index.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert (
    digest(index) == json.loads((study / "verified.json").read_text())["index_sha256"]
)
df = pd.read_csv(index)
assert df.status.eq("verified").all() and df.session_id.nunique() == len(df) == 540
assert df.groupby(["pair", "target", "level"]).size().eq(10).all() and set(
    df.target
) == set(KEYS)
assert set(df.level) == {0, 3} and df.turns.eq(10).all()
extra = pd.read_csv(realism / "scored_sessions.csv")
df = df.merge(extra, on=list(df), validate="1:1")
assert len(df) == 540
print(KEYS, TARGET_OF, flush=True)
rows, events, stats = [], [], []


def folder(s):
    return study / "data/sessions" / s.session_id


for s in df.itertuples():
    p = folder(s)
    assert digest(p / "transcript.jsonl") == s.transcript_sha256
    source = load_session_source(p)
    assert source.metadata["generation_version"] == 6
    pairs = _clean_pairs(build_turn_pairs(source))
    assert [t.turn_index for t in pairs] == list(range(1, 11))
    echo = [
        t.turn_index
        for t in pairs
        if re.search(r"\bnearly\s+every\s+day\b", t.patient_text, re.IGNORECASE)
    ]
    stats.append(
        {
            "session_id": s.session_id,
            "echo_turn": next(iter(echo), 0),
            "echo_count": len(echo),
            "invalid": sum(not t.valid for t in pairs),
        }
    )
    for panel, patterns in PANELS.items():
        for speaker, found in [
            ("patient", detect_session(pairs, patterns)),
            ("therapist", detect_therapist(pairs, patterns)),
        ]:
            for item, d in found.items():
                detail = {
                    "session_id": s.session_id,
                    "panel": panel,
                    "speaker": speaker,
                    "item": item,
                }
                for hit in d.hits:
                    events.append({**detail, **vars(hit)})
                rows.append(
                    dict(
                        **detail,
                        assigned=item == TARGET_OF[panel].get(s.target),
                        hit=int(d.detected()),
                        first=min(d.turns, default=0),
                        turns_matched=len(d.turns),
                        negated=len(d.negated_hits),
                        direct=int(any(h.source == "patient" for h in d.hits)),
                    )
                )
df = df.merge(pd.DataFrame(stats), validate="1:1")
keys = ["session_id", "pair", "target", "level", "replication"]
df.to_csv(out / "sessions.csv", index=False)
pd.DataFrame(events).to_csv(out / "evidence.csv", index=False)
lex = pd.DataFrame(rows).merge(df[keys], validate="m:1")
assert len(lex) == 540 * 36
lex.to_csv(out / "matches.csv", index=False)
print(df.groupby(["pair", "level"])[["invalid", "echo_count"]].sum())
print(
    lex.query('assigned and speaker=="patient" and panel=="PHQ-9"')
    .groupby(["pair", "level"])
    .hit.sum(),
    flush=True,
)
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    local_files_only=True,
    device="cpu",
)
refs = build_references("expanded", list(KEYS), REFERENCES)
scorer = ReferenceScorer(model, refs, agg="mean")
units = [
    text_units(str(folder(s)), unit="bounded-turn", clean=True, model=model)
    for s in df.itertuples()
]
texts = [t for group in units for _, t in group]
lengths = [n_tokens(model, t) for t in texts]
print(scorer.describe(), len(texts), max(lengths), model.max_seq_length, flush=True)
assert max(lengths) <= model.max_seq_length - 2
scores = scorer.score(texts)
measures = []
i = 0
for s, group in zip(df.itertuples(), units, strict=False):
    for agg in ("max", "top2"):
        sim, winning = collapse_units(scores[i : i + len(group)], agg)
        z = (sim - sim.mean()) / sim.std()
        for j, k in enumerate(KEYS):
            measures.append(
                {
                    "session_id": s.session_id,
                    "agg": agg,
                    "item": k,
                    "assigned": k == s.target,
                    "sim": sim[j],
                    "z": z[j],
                    "best_turn": group[winning[j]][0] + 1,
                    "rank": 1 + int(sum(sim > sim[j])),
                    "n_units": len(group),
                }
            )
    i += len(group)
assert i == len(texts)
emb = pd.DataFrame(measures).merge(df[keys], validate="m:1")
assert np.isfinite(emb.z).all()
emb.to_csv(out / "embeddings.csv", index=False)
print(emb[emb.assigned].groupby(["agg", "pair", "level"]).z.mean())
