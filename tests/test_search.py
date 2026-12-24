import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from maude_signal.llm.client import ChatClient, ModelConfig
from maude_signal.search import index as search_index
from maude_signal.search.engine import SearchEngine
from maude_signal.search.evaluate import QUESTIONS, summarize
from maude_signal.search.qa import NOT_FOUND, build_messages, check_answer

WORDS = ["ring", "battery", "mri", "lead"]


class WordEncoder:
    """Counts a few words, so nearest neighbours are predictable without a model."""

    def encode(self, texts, **_):
        v = np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts], "float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class WordReranker:
    """Word overlap between query and text."""

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


def make_reports() -> pd.DataFrame:
    rows = [
        ("1", "minimed600", "2019-01-05", "THE RETAINER RING WAS BROKEN", True),
        ("2", "minimed600", "2020-03-01", "THE RETAINER RING WAS BROKEN", True),
        ("3", "minimed600", "2019-06-01", "BATTERY DIED, ERROR 25", False),
        ("4", "abbott_scs", "2023-02-01", "COULD NOT EXIT MRI MODE", True),
        ("5", "bsc_pacemaker", "2021-02-01", "LEAD DISLODGED", False),
        ("6", "bsc_pacemaker", "2021-03-01", "", False),
    ]
    df = pd.DataFrame(
        rows, columns=["mdr_report_key", "group", "date_received", "event_text", "in_recall_family"]
    )
    df["date_received"] = pd.to_datetime(df["date_received"])
    df["mfr_text"] = ""
    df["event_type"] = "Malfunction"
    df["product_code"] = "X"
    df["brand_name"] = "PUMP"
    df["model_number"] = None
    df["product_problems"] = [["Break"]] * len(df)
    return df


@pytest.fixture
def engine(tmp_path):
    df = make_reports()
    search_index.build(df, tmp_path / "search", encoder=WordEncoder(), log=lambda *a, **k: None)
    with duckdb.connect(str(tmp_path / "maude.duckdb")) as con:
        con.execute("CREATE TABLE reports AS SELECT *, event_text AS narrative FROM df")
    return SearchEngine(tmp_path, encoder=WordEncoder(), reranker=WordReranker())


def test_identical_narratives_come_back_once_as_the_newest(engine):
    hits = engine.search("broken ring", k=3)
    assert hits[0].mdr_report_key == "2"
    assert hits[0].same_text_reports == 2
    assert "1" not in [h.mdr_report_key for h in hits]
    assert hits[0].model_number == ""


def test_filters_apply_to_reports_not_documents(engine):
    # Report 2 has the same text but is outside the dates, so report 1 stands for it.
    hits = engine.search("broken ring", date_to="2019-12-31", group="minimed600")
    assert [h.mdr_report_key for h in hits] == ["1", "3"]
    assert hits[0].same_text_reports == 1
    assert [h.mdr_report_key for h in engine.search("ring", contains="error 25")] == ["3"]
    assert [h.mdr_report_key for h in engine.search("ring", group="abbott_scs")] == ["4"]
    assert engine.search("ring", contains="no such phrase") == []
    assert engine.search("  ") == []


def test_family_key_ignores_numbers_and_redactions():
    a = search_index.family_key("REF 3006705815-2024-01057. LEAD [REDACTED_B6]  MOVED")
    assert a == search_index.family_key("ref 3006705815-2024-01058. Lead [REDACTED_B4] moved")
    assert a != search_index.family_key("REF 1. LEAD BROKE")


def test_report_lookup(engine):
    assert engine.report("4").text == "COULD NOT EXIT MRI MODE"
    assert engine.report("999") is None


REPORTS = [
    {
        "mdr_report_key": "111",
        "group": "abbott_scs",
        "date_received": "2023-02-01",
        "brand_name": "",
        "text": "PATIENT COULD NOT EXIT MRI MODE. SURGERY WAS PERFORMED.",
    },
    {
        "mdr_report_key": "222",
        "group": "abbott_scs",
        "date_received": "2023-03-01",
        "brand_name": "",
        "text": "THE LEAD MIGRATED TWO LEVELS DOWN.",
    },
]


def _answer(*statements, found=True):
    return json.dumps(
        {
            "found": found,
            "statements": [
                {"text": t, "evidence": [{"report": r, "quote": q} for r, q in ev]}
                for t, ev in statements
            ],
        }
    )


def test_answer_keeps_only_citations_with_a_real_quote():
    content = _answer(
        (
            "Report 1 describes surgery.",
            [(1, "surgery was performed"), (2, "surgery was performed")],
        ),
        ("Invented.", [(1, "the battery exploded in the clinic")]),
        ("No such report.", [(9, "the lead migrated two levels")]),
        ("Quote too short to mean anything.", [(1, "MRI")]),
        ("No evidence.", []),
    )
    a = check_answer("q", content, REPORTS)
    assert a.found and [s.text for s in a.statements] == ["Report 111 describes surgery."]
    assert [c.mdr_report_key for c in a.statements[0].citations] == ["111"]
    assert a.dropped_statements == 4
    assert a.dropped_citations == 4


@pytest.mark.parametrize(
    "content",
    [
        _answer(found=False),
        _answer(("Unsupported.", [(1, "words that are not there")])),
        _answer(),
        "Sorry, I cannot help.",
    ],
)
def test_no_supported_statement_means_not_found(content):
    a = check_answer("q", content, REPORTS)
    assert not a.found and a.message == NOT_FOUND and a.statements == []


def test_report_numbers_are_replaced_but_other_numbers_are_not():
    ev = [(1, "could not exit MRI mode")]
    a = check_answer("q", _answer(("Reports 1 and 2 describe 2 failures.", ev)), REPORTS)
    assert a.statements[0].text == "Reports 111 and 222 describe 2 failures."


def test_question_set_is_well_formed():
    qs = json.loads(QUESTIONS.read_text())
    assert len({q["id"] for q in qs}) == len(qs)
    assert {q["answerable"] for q in qs} == {True, False}
    a = check_answer("q", _answer(found=False), REPORTS)
    s = summarize([({"answerable": False}, a), ({"answerable": True}, a)])
    assert (s["refused"], s["answered"]) == (1, 0)


def test_api(engine, tmp_path):
    from maude_signal.api import app

    cfg = ModelConfig(name="gemini/test")
    client = ChatClient(cfg, cache_dir=tmp_path / "cache", offline=True)
    app.state.engine, app.state.client = engine, client
    with TestClient(app) as http:
        hits = http.post("/search", json={"query": "stuck in mri mode", "k": 1}).json()["hits"]
        assert hits[0]["mdr_report_key"] == "4"
        assert hits[0]["url"].endswith("mdrfoi__id=4")
        assert http.post("/search", json={"query": "ring", "group": "nope"}).status_code == 422
        assert http.get("/reports/999").status_code == 404
        t = http.get("/trends/abbott_scs", params={"source": "codes"}).json()
        assert t["recall"]["recall_mode"] == "software_interface"
        assert len(t["series"]) == 12 * 47  # classes x full months in the window
        assert http.get("/trends/nope").status_code == 422
        assert http.get("/health").json()["llm_live"] is False

        body = {"query": "Could the patient exit MRI mode?", "k": 1}
        assert http.post("/ask", json=body).status_code == 503  # no key, not cached
        key = client.request_key_for(build_messages(body["query"], hits))
        content = _answer(("One report says no.", [(1, "could not exit MRI mode")]))
        client.cache.put({"key": key, "model": "gemini/test", "content": content})
        a = http.post("/ask", json=body).json()["answer"]
        assert a["statements"][0]["citations"][0]["mdr_report_key"] == "4"
        # Filters that match nothing give "not found" without calling the model.
        empty = http.post("/ask", json={**body, "contains": "zzz"}).json()["answer"]
        assert empty["message"] == NOT_FOUND


def test_sample_index_serves_the_same_engine(tmp_path):
    from maude_signal.search import sample_index

    sample = make_reports().rename(columns={"event_text": "text"})
    sample = sample[sample["text"] != ""].drop(columns=["mfr_text", "product_problems"])
    path = tmp_path / "sample.parquet"
    sample.to_parquet(path)
    info = sample_index.build(tmp_path / "s", path, WordEncoder(), log=lambda *a, **k: None)
    assert (info["reports"], info["documents"]) == (5, 4)
    engine = SearchEngine(tmp_path / "s", encoder=WordEncoder(), reranker=WordReranker())
    hits = engine.search("broken retainer ring", k=2)
    assert hits[0].mdr_report_key == "2" and hits[0].same_text_reports == 2
    assert hits[0].problem_code_label == ""
