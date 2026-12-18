"""Score the Llama pilot with the same model and item prompts as the other two pilots."""

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from pathlib import Path

import httpx

from dyadic_sim.cli.evaluate_rubric_judge import known_cases
from dyadic_sim.experiments.rubric_judge_eval import design
from dyadic_sim.scoring.rubric_judge.assessor import RubricJudge
from dyadic_sim.scoring.rubric_judge.backends import (
    BackendConfig,
    CompletionResult,
    OpenAICompatibleBackend,
)
from dyadic_sim.scoring.rubric_judge.batch import assess_many

here = Path(os.environ.get("V6_PILOT_OUT", "data/results/v6-assessor-comparison"))
cache = here / "cache"
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument(
    "--check", action="store_true", help="Validate the inputs only (default)"
)
mode.add_argument(
    "--offline", action="store_true", help="Rebuild from cached completions only"
)
mode.add_argument(
    "--score", action="store_true", help="Send missing requests to GWDG SAIA"
)
args = parser.parse_args()
if not __debug__:
    raise SystemExit("Run without -O so validation is enabled")
mroot = Path("data/mistral_v6_1T7Te0OL")
lroot = Path("data/assessor_v6_wdO3kRWV")
old = json.loads(
    next(
        (mroot / "data/results/rubric_judge_eval/saia/sessions").glob(
            "*/rubric_scores.json"
        )
    ).read_text()
)["fingerprint"]


def get(root):
    ss = design.discover([root / "data/sessions"], known_cases())
    assert len(ss) == 10
    return {s.injected_symptom: s for s in ss}


m, l = get(mroot), get(lroot)
assert set(m) == set(l) == set(design.PHQ_TARGETS) | {"none"}


def meta(s):
    return json.loads((s.session_dir / "metadata.json").read_text())


for k, s in l.items():
    a, b = meta(m[k]), meta(s)
    for field in (
        "case_name",
        "orientation",
        "generation_version",
        "patient_symptom_levels",
        "initial_patient_prompt",
        "patient_symptoms",
        "turn_count",
    ):
        assert a[field] == b[field], (k, field)
    assert (
        b["patient_model"] == b["therapist_model"] == "llama3.1"
        and b["turn_count"] == 10
    )
    assert len((s.session_dir / "transcript.jsonl").read_text().splitlines()) == 10
url = "https://chat-ai.academiccloud.de/v1"
last = 0
lock = threading.Lock()


class Model(OpenAICompatibleBackend):
    def __init__(self):
        self.config = BackendConfig(
            model="deepseek-v4.1-flash-1017",
            provider="openai",
            base_url=url,
            max_tokens=4096,
            timeout=210,
            extra={"reasoning_effort": "low"},
        )
        self.model = self.config.model
        self._ollama_root = None

    def complete(self, system, user):
        global last
        path = cache / (
            hashlib.sha256((system + "\0" + user).encode()).hexdigest() + ".json"
        )
        if path.exists():
            cached = CompletionResult(**json.loads(path.read_text()))
            if cached.model != self.model:
                raise ValueError("Unexpected model in completion cache")
            return cached
        if not args.score:
            raise SystemExit("Missing cached rating in offline mode")
        for i in range(7):
            with lock:
                time.sleep(max(0, last + 1.18 - time.monotonic()))
                last = time.monotonic()
            start = time.monotonic()
            try:
                r = client.post(
                    url + "/chat/completions",
                    json={
                        "model": self.model,
                        "temperature": 0.0,
                        "seed": 1234,
                        "max_tokens": 4096,
                        "reasoning_effort": "low",
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "response_format": {"type": "json_object"},
                    },
                )
                if r.status_code != 200:
                    print("status", r.status_code)
                    if r.status_code not in (408, 429, 500, 502, 503, 504):
                        raise SystemExit(4)
                    if r.status_code == 429 and "0" in [
                        r.headers.get("x-ratelimit-remaining-requests-" + x)
                        for x in ("hour", "day")
                    ]:
                        raise SystemExit(75)
                    time.sleep(
                        max(
                            6,
                            min(60, 2**i),
                            int(r.headers.get("retry-after", "0") or 0),
                        )
                    )
                    continue
                info = r.json()
                assert info["model"] == self.model
                text = info["choices"][0]["message"]["content"]
                if not text:
                    continue
                res = CompletionResult(
                    text,
                    self.model,
                    info["id"],
                    info.get("usage"),
                    time.monotonic() - start,
                )
                path.write_text(json.dumps(vars(res)))
                print(
                    time.strftime("%H:%M:%S"),
                    "rated",
                    len(list(cache.glob("*.json"))),
                    "hour",
                    r.headers.get("x-ratelimit-remaining-requests-hour"),
                    "day",
                    r.headers.get("x-ratelimit-remaining-requests-day"),
                )
                return res
            except (httpx.HTTPError, ValueError) as e:
                print("retry", type(e).__name__)
                time.sleep(8 + 2**i)
        raise SystemExit(6)


assert RubricJudge(Model()).fingerprint() == old
print("Verified fingerprint, model roles and all 10 pilot cases")


def score(s):
    results, errors = assess_many(RubricJudge(Model()), [s.session_dir], here / "llama")
    assert len(results) == 1 and not errors
    print("done", s.injected_symptom)


if args.score or args.offline:
    cache.mkdir(parents=True, exist_ok=True)
    headers = {}
    if args.score:
        key = os.environ.pop("SAIA_API_KEY", "") or getpass("SAIA API key: ")
        if not key.strip():
            raise SystemExit("A SAIA API key is required to score online")
        headers["Authorization"] = "Bearer " + key.strip()
    with (
        httpx.Client(
            headers=headers, trust_env=False, follow_redirects=False, timeout=210
        ) as client,
        ThreadPoolExecutor(6) as pool,
    ):
        list(pool.map(score, l.values()))
