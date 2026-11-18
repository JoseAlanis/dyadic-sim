"""Item prompts and versioned fingerprints for the rubric judge."""

from __future__ import annotations

import hashlib

from dyadic_sim.scoring.rubric_judge.rubrics import RubricInstrument, RubricItem
from dyadic_sim.scoring.rubric_judge.schema import NOT_ASSESSABLE

PROMPT_VERSION = "rubric-judge-v1"

SYSTEM_PROMPT = f"""You are a careful research rater. You rate ONE questionnaire item at a time from a transcript of a therapy session, using only the scoring rubric you are given.

Evidence rules:
1. Only the PATIENT's own words are evidence. THERAPIST lines are context only (for example, to understand what a short answer like "yes, most nights" refers to). Never treat a therapist's question, suggestion, or summary as something the patient reported.
2. Do not invent, assume, or infer symptoms, history, or clinical details that the patient does not state. Do not rate from general impressions, tone, or what a patient "like this" would usually have.
3. Classify the evidence for the item as exactly one of:
   - "reported": the patient describes experiencing this symptom (at any level, including a mild or normal level).
   - "denied": the patient explicitly says this symptom is absent or normal for them.
   - "not_mentioned": nothing the patient says bears on this item.
4. Missing evidence is NOT evidence of absence. If the evidence is "not_mentioned", the score MUST be "{NOT_ASSESSABLE}".
5. If the evidence is "denied", the score MUST be the lowest score of the scale.
6. If the evidence is "reported" but too vague to place on the anchors, the score MUST be "{NOT_ASSESSABLE}".
7. For "reported" and "denied", give 1 to 3 short quotations (at most 25 words each) copied VERBATIM from PATIENT lines. Do not paraphrase, merge, or correct them. Use "..." only to join parts of the same patient line.
8. The rationale is one or two sentences linking the quotations to the chosen anchor.

Answer with a single JSON object and nothing else:
{{"evidence_status": "reported" | "denied" | "not_mentioned", "score": <integer> | "{NOT_ASSESSABLE}", "quotes": ["..."], "rationale": "..."}}"""


def render_anchors(item: RubricItem, instrument: RubricInstrument) -> str:
    return "\n".join(f"  {score}: {text}" for score, text in sorted(item.anchors.items()))


def build_item_prompt(
    instrument: RubricInstrument, item: RubricItem, transcript_text: str
) -> str:
    low, high = instrument.score_range
    allowed = ", ".join(str(s) for s in item.allowed_scores(instrument.score_range))
    lines = [
        f"INSTRUMENT: {instrument.name} ({instrument.construct})",
        f"RATING WINDOW: {instrument.time_frame}",
        f"ITEM {item.number}: {item.name}",
        f"DEFINITION: {item.definition}",
        "SCORING ANCHORS:",
        render_anchors(item, instrument),
    ]
    if instrument.intermediate_scores:
        lines.append(f"INTERMEDIATE SCORES: {instrument.intermediate_scores}")
    lines += [
        f'ALLOWED SCORES: {allowed}, or "{NOT_ASSESSABLE}". The lowest score is {low}; the highest is {high}.',
        "",
        "TRANSCRIPT:",
        transcript_text,
        "",
        f"Rate ONLY item {item.number} ({item.name}). Reply with the JSON object.",
    ]
    return "\n".join(lines)


def retry_feedback(error: str) -> str:
    return (
        f"\n\nYour previous answer was rejected: {error}. "
        "Follow the evidence rules and reply with one valid JSON object only."
    )


def prompt_fingerprint(instruments: list[RubricInstrument]) -> str:
    """Hash prompt wording, rubric anchors and the prompt version."""
    digest = hashlib.sha256()
    digest.update(PROMPT_VERSION.encode())
    digest.update(SYSTEM_PROMPT.encode())
    for instrument in instruments:
        for item in instrument.items:
            digest.update(build_item_prompt(instrument, item, "<TRANSCRIPT>").encode())
    return "sha256:" + digest.hexdigest()[:16]
