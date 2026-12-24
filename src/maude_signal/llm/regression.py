"""LLM regression check: 30 fixed gold reports, scored from cached responses.

    python -m maude_signal.llm.regression check     # offline, no key; what CI runs
    python -m maude_signal.llm.regression refresh   # calls Gemini for what is not cached
    python -m maude_signal.llm.regression freeze    # rewrite the cases and the baseline

A response is cached under a hash of the whole request. If anything that shapes a request
changes (a prompt, the few-shot examples, how reports are clipped or batched, the model
settings), its cached response no longer matches and `check` fails until `refresh` has asked
the model again: 3 requests per method, free tier. The new answers are then scored against
the stored baseline. A change to the output parser or validation shows up without new calls,
because the raw responses are parsed again every time.

A method fails if it gets more than `MAX_DROP` fewer reports right than its baseline, returns
an invalid output, or quotes evidence that is not in the report too often. 30 reports only
catch a large drop; run the whole gold set (`make llm`) before trusting a new prompt.

The cases are three of the ten-report requests of the full gold run, so their answers were
already in the cache. They were picked by gold label alone, to cover all 12 classes.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

from ..eval import load_gold
from ..labeling.scheme import CLASS_IDS
from ..labeling.weak import REPO_ROOT
from . import prompts, rag
from .__main__ import load_plan
from .client import CACHE_DIR, CacheMiss, ChatClient, load_dotenv
from .methods import LLMClassifier

CASES_PATH = REPO_ROOT / "llm_runs" / "regression" / "cases.json"
MODEL = "gemini/gemini-3.1-flash-lite"
METHODS = prompts.METHODS
N_BATCHES = 3
MAX_DROP = 2  # reports out of 30; a smaller change is within the noise of a new prompt
MIN_EVIDENCE_FOUND = 0.9


def classifier(method: str, offline: bool = True, cache_dir: Path = CACHE_DIR) -> LLMClassifier:
    plan = load_plan()
    batching = plan["model_batching"][MODEL]
    return LLMClassifier(
        method,
        ChatClient(plan["model_configs"][MODEL], cache_dir=cache_dir, offline=offline),
        neighbours=rag.read_neighbours(),
        budget_chars=batching["budget_chars"],
        max_reports=batching["max_reports"],
    )


def load_cases() -> tuple[pd.DataFrame, dict]:
    """(the 30 gold reports in their frozen order, the stored baseline per method)."""
    frozen = json.loads(CASES_PATH.read_text())
    gold = load_gold().set_index("mdr_report_key", drop=False)
    return gold.loc[frozen["reports"]].reset_index(drop=True), frozen["baseline"]


def measure(clf: LLMClassifier, cases: pd.DataFrame) -> dict:
    pred = clf.predict(cases)
    return {
        "correct": int((pred["label"] == cases["label"]).sum()),
        "invalid": int((pred["label"] == "").sum()),
        "evidence_found": round(clf.stats["evidence_found_share"], 3),
    }


def problems(now: dict, baseline: dict, n: int) -> list[str]:
    out = []
    if now["correct"] < baseline["correct"] - MAX_DROP:
        out.append(f"{now['correct']}/{n} correct, baseline {baseline['correct']}/{n}")
    if now["invalid"]:
        out.append(f"{now['invalid']} invalid outputs")
    if now["evidence_found"] < MIN_EVIDENCE_FOUND:
        out.append(f"only {now['evidence_found']:.0%} of evidence quotes are in the report")
    return out


def run(offline: bool) -> int:
    cases, baseline = load_cases()
    failed = False
    for method in METHODS:
        try:
            now = measure(classifier(method, offline), cases)
        except CacheMiss:
            print(
                f"{method}: FAIL, the request changed and has no cached response. Run "
                "`make llm-regression-refresh` (needs GEMINI_API_KEY) or the "
                "llm-regression workflow on this branch, then commit llm_runs/cache/."
            )
            failed = True
            continue
        bad = problems(now, baseline[method], len(cases))
        failed |= bool(bad)
        print(
            f"{method}: {'FAIL, ' + '; '.join(bad) if bad else 'ok'} "
            f"({now['correct']}/{len(cases)} correct, baseline {baseline[method]['correct']})"
        )
    return int(failed)


def pick_cases(gold: pd.DataFrame) -> list[str]:
    """The three requests whose gold labels cover the classes best (first such trio)."""
    batches = [b.keys for b in classifier("few_shot").batches(gold)]
    label = dict(zip(gold["mdr_report_key"], gold["label"], strict=True))

    def coverage(trio) -> int:
        labels = [label[k] for keys in trio for k in keys]
        return sum(min(labels.count(c), 2) for c in CLASS_IDS)

    return [k for keys in max(combinations(batches, N_BATCHES), key=coverage) for k in keys]


def freeze() -> int:
    gold = load_gold()
    keys = pick_cases(gold)
    cases = gold.set_index("mdr_report_key", drop=False).loc[keys].reset_index(drop=True)
    baseline = {m: measure(classifier(m), cases) for m in METHODS}
    CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CASES_PATH.write_text(
        json.dumps({"model": MODEL, "baseline": baseline, "reports": keys}, indent=1) + "\n"
    )
    print(json.dumps(baseline, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["check", "refresh", "freeze"])
    a = p.parse_args(argv)
    load_dotenv()
    return freeze() if a.cmd == "freeze" else run(offline=a.cmd == "check")


if __name__ == "__main__":
    sys.exit(main())
