"""The LLM regression test: 30 gold reports scored from cached responses (no API calls)."""

import json

import pytest

from maude_signal.labeling.scheme import CLASS_IDS
from maude_signal.llm import prompts, regression
from maude_signal.llm.client import CacheMiss


def test_cases_cover_every_class():
    cases, baseline = regression.load_cases()
    assert len(cases) == 30 and cases["mdr_report_key"].is_unique
    assert set(cases["label"]) == set(CLASS_IDS)
    assert set(baseline) == set(prompts.METHODS)


@pytest.mark.parametrize("method", prompts.METHODS)
def test_accuracy_has_not_dropped(method):
    cases, baseline = regression.load_cases()
    try:
        now = regression.measure(regression.classifier(method), cases)
    except CacheMiss:
        pytest.fail(
            f"The {method} request changed (prompt, examples, batching or model settings), so "
            "its cached answers no longer apply. Run `make llm-regression-refresh` or the "
            "llm-regression workflow on this branch, then commit llm_runs/cache/."
        )
    assert regression.problems(now, baseline[method], len(cases)) == []


def test_a_prompt_edit_cannot_pass_unnoticed(monkeypatch):
    cases, _ = regression.load_cases()
    original = prompts.system_prompt()
    monkeypatch.setattr(prompts, "system_prompt", lambda version="v1": original + " Be brief.")
    with pytest.raises(CacheMiss):
        regression.measure(regression.classifier("zero_shot"), cases)


def test_worse_answers_fail(tmp_path):
    """New answers that call everything a battery problem must not pass."""
    cases, baseline = regression.load_cases()
    clf = regression.classifier("few_shot", cache_dir=tmp_path)
    for b in clf.batches(cases):
        items = [{"id": i, "label": "battery_power", "confidence": 1} for i in b.ids]
        clf.client.cache.put(
            {
                "key": clf.client.request_key_for(b.messages),
                "model": regression.MODEL,
                "content": json.dumps({"results": items}),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_s": 0,
            }
        )
    found = regression.problems(regression.measure(clf, cases), baseline["few_shot"], len(cases))
    assert any("correct" in p for p in found) and any("evidence" in p for p in found)
