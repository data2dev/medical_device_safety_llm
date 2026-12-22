import json

import pandas as pd
import pytest

from maude_signal.eval import load_gold, score
from maude_signal.labeling.scheme import CLASS_IDS
from maude_signal.llm import prompts
from maude_signal.llm.__main__ import load_plan
from maude_signal.llm.client import (
    CacheMiss,
    ChatClient,
    ModelConfig,
    QuotaExhausted,
    retry_after_seconds,
)
from maude_signal.llm.methods import LLMClassifier
from maude_signal.llm.schema import evidence_in_text, parse_batch


def test_parse_batch_valid_and_invalid_items():
    content = json.dumps(
        {
            "results": [
                {"id": "R1", "label": "alarm", "evidence": "no beep", "confidence": 0.9},
                {"id": "R2", "label": "not_a_class", "evidence": "x", "confidence": 0.5},
                {"id": "R3", "label": "use_error", "evidence": "x", "confidence": 3},
            ]
        }
    )
    out = parse_batch(content, ["R1", "R2", "R3", "R4"])
    assert out["R1"]["pred"].label == "alarm"
    assert out["R2"]["pred"] is None and "label" in out["R2"]["error"]
    assert out["R3"]["pred"] is None and "confidence" in out["R3"]["error"]
    assert out["R4"]["error"] == "missing from response"


def test_parse_batch_can_accept_a_missing_confidence():
    content = '{"results": [{"id": "R1", "label": "alarm", "evidence": "x"}]}'
    assert parse_batch(content, ["R1"])["R1"]["pred"] is None
    kept = parse_batch(content, ["R1"], require_confidence=False)["R1"]["pred"]
    assert kept.label == "alarm" and kept.confidence == 0


def test_parse_batch_fenced_and_garbage():
    fenced = '```json\n{"results": [{"id": "R1", "label": "alarm", "confidence": 1}]}\n```'
    assert parse_batch(fenced, ["R1"])["R1"]["pred"].label == "alarm"
    bad = parse_batch("Sorry, I cannot help.", ["R1", "R2"])
    assert all(v["pred"] is None and "JSON" in v["error"] for v in bad.values())


def test_evidence_in_text_ignores_case_and_punctuation():
    text = "The pump displayed a CRITICAL PUMP ERROR; it was returned."
    assert evidence_in_text("critical pump error it was", text)
    assert not evidence_in_text("battery depleted", text)
    assert not evidence_in_text("", text)


def test_retry_after_parsing():
    class R:
        def __init__(self, headers, text):
            self.headers, self.text = headers, text

    assert retry_after_seconds(R({"retry-after": "12"}, "")) == 12
    assert retry_after_seconds(R({}, '"retryDelay": "37s"')) == 37
    groq = "Rate limit reached ... tokens per day (TPD) ... Please try again in 7m30.5s."
    assert retry_after_seconds(R({}, groq)) == pytest.approx(450.5)
    assert retry_after_seconds(R({}, "slow down")) is None


def test_prompt_files_are_consistent():
    assert prompts.check_prompt() == []
    for m in prompts.METHODS:
        if m != "rag":
            assert all(c in prompts.build_system(m) for c in CLASS_IDS)


def test_plan_is_valid():
    plan = load_plan()
    for r in plan["runs"]:
        assert r["model"] in plan["model_configs"]
        assert r["method"] in prompts.METHODS


def toy_reports(n=7):
    return pd.DataFrame(
        {
            "mdr_report_key": [str(100 + i) for i in range(n)],
            "group": ["minimed600"] * n,
            "product_code": ["OZO"] * n,
            "text": [f"Report {i}: the pump alarm did not sound. " * (i + 1) for i in range(n)],
        }
    )


def test_pack_batches_covers_every_report_once_and_is_stable():
    df = toy_reports()
    b1 = prompts.pack_batches(df, "zero_shot", max_reports=3, budget_chars=20_000)
    b2 = prompts.pack_batches(df, "zero_shot", max_reports=3, budget_chars=20_000)
    assert [b.keys for b in b1] == [b.keys for b in b2]
    assert [k for b in b1 for k in b.keys] == list(df["mdr_report_key"])
    assert max(len(b.keys) for b in b1) == 3
    small = prompts.pack_batches(df, "zero_shot", max_reports=10, budget_chars=6000)
    assert len(small) == len(df)  # each report alone once over budget
    neigh = {k: [{"weak_label": "alarm", "text": "old report"}] for k in df["mdr_report_key"]}
    rag = prompts.pack_batches(df, "rag", neighbours=neigh)
    assert "[alarm] old report" in rag[0].messages[1]["content"]
    with pytest.raises(ValueError):
        prompts.pack_batches(df, "rag")


class FakeResponse:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}
        self.text = text or json.dumps(self._body)

    def json(self):
        return self._body

    def raise_for_status(self):
        raise RuntimeError(self.status_code)


class FakeSession:
    """Answers every request by labeling each report `alarm`, after scripted failures."""

    def __init__(self, failures=()):
        self.failures = list(failures)
        self.calls = 0

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls += 1
        if self.failures:
            return self.failures.pop(0)
        user = json["messages"][-1]["content"]
        ids = user.split("(", 1)[1].split(")", 1)[0].split(", ")
        results = [
            {"id": i, "label": "alarm", "evidence": "alarm did not sound", "confidence": 0.8}
            for i in ids
        ]
        import json as _json

        return FakeResponse(
            200,
            {
                "model": "fake-1",
                "choices": [
                    {
                        "message": {"content": _json.dumps({"results": results})},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
        )


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    return ModelConfig("groq/fake-model", rpm=0, price_per_m=(1.0, 2.0))


def test_client_waits_on_429_then_caches(cfg, tmp_path):
    sleeps = []
    sess = FakeSession([FakeResponse(429, headers={"retry-after": "5"}, text="slow down")])
    client = ChatClient(
        cfg, cache_dir=tmp_path, session=sess, sleep=sleeps.append, log=lambda *_: None
    )
    clf = LLMClassifier("zero_shot", client, max_reports=4, log=lambda *_: None)
    df = toy_reports()
    out = clf.predict(df)
    assert list(out["label"]) == ["alarm"] * len(df)
    assert out["evidence_found"].all()
    assert 6 in sleeps  # waited what the server asked (+1s)
    calls = sess.calls
    # Second run: everything from the cache, even offline.
    offline = ChatClient(cfg, cache_dir=tmp_path, offline=True)
    clf2 = LLMClassifier("zero_shot", offline, max_reports=4, log=lambda *_: None)
    assert list(clf2.predict(df)["label"]) == ["alarm"] * len(df)
    assert clf2.stats["cache_hits"] == clf2.stats["requests"] == 2
    assert sess.calls == calls


def test_daily_quota_stops_and_offline_miss_raises(cfg, tmp_path):
    msg = "Limit 200000, Used 199000, tokens per day (TPD). Please try again in 2h3m."
    sess = FakeSession([FakeResponse(429, text=msg)])
    client = ChatClient(cfg, cache_dir=tmp_path, session=sess, sleep=lambda s: None)
    clf = LLMClassifier("zero_shot", client, log=lambda *_: None)
    with pytest.raises(QuotaExhausted):
        clf.predict(toy_reports())
    with pytest.raises(CacheMiss):
        LLMClassifier("zero_shot", ChatClient(cfg, cache_dir=tmp_path, offline=True)).predict(
            toy_reports()
        )


def test_llm_predictions_score_in_eval_harness(cfg, tmp_path):
    gold = pd.DataFrame(
        {
            "mdr_report_key": ["1", "2"],
            "group": ["minimed600"] * 2,
            "label": ["alarm", "battery_power"],
            "secondary_label": ["", ""],
            "unsure": [False, False],
            "weight": [1.0, 1.0],
            "text": ["the alarm did not sound", "the alarm did not sound; battery dead"],
        }
    )
    client = ChatClient(cfg, cache_dir=tmp_path, session=FakeSession(), sleep=lambda s: None)
    pred = LLMClassifier("zero_shot", client, log=lambda *_: None).predict(gold)
    m = score("llm_toy", pred, gold, results_dir=tmp_path / "results", n_boot=10)
    assert m["accuracy"] == 0.5 and m["invalid_share"] == 0


def test_gold_reports_fit_the_groq_request_limit():
    """Requests stay under the size budget (Groq free tier: 8k tokens per minute)."""
    gold = load_gold()
    plan = load_plan()
    for method in ("zero_shot", "few_shot"):
        for b in prompts.pack_batches(gold, method, **plan["batching"]):
            size = sum(len(m["content"]) for m in b.messages)
            assert size <= plan["batching"]["budget_chars"] or len(b.keys) == 1, (method, size)


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    from maude_signal.llm.client import load_dotenv

    env = tmp_path / ".env"
    env.write_text("# keys\nGROQ_API_KEY='abc'\nexport GEMINI_API_KEY=xyz\n")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    load_dotenv(env)
    import os

    assert os.environ["GROQ_API_KEY"] == "abc"
    assert os.environ["GEMINI_API_KEY"] == "from-shell"
