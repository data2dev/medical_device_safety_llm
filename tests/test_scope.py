from datetime import date

from maude_signal.openfda import date_range, parse_fda_date, window
from maude_signal.scope import (
    Candidate,
    attach_product_codes,
    candidates,
    class1_events,
    rank,
    to_markdown,
)

ENF = [
    {
        "event_id": "100",
        "classification": "Class I",
        "recall_initiation_date": "20200310",
        "recalling_firm": "Acme",
    },
    {"event_id": "100", "classification": "Class I", "recall_initiation_date": "20200301"},
    {"event_id": "200", "classification": "Class II", "recall_initiation_date": "20200101"},
    {"event_id": "300", "classification": "Class I", "recall_initiation_date": "20210615"},
]
RECALLS = [
    {"res_event_number": "100", "product_code": "ABC", "openfda": {"device_name": "Pump"}},
    {"res_event_number": "100", "product_code": "XYZ--"},
    {"res_event_number": "200", "product_code": "ABC"},
    {"res_event_number": "300", "product_code": "ABC"},
]


def test_dates():
    assert parse_fda_date("20200301") == date(2020, 3, 1)
    assert parse_fda_date("2020-03-01") == date(2020, 3, 1)
    assert date_range(date(2020, 1, 1), date(2020, 12, 31)) == "[20200101 TO 20201231]"
    before, after = window(date(2020, 2, 29), 2)
    assert before == (date(2018, 2, 28), date(2020, 2, 28))
    assert after == (date(2020, 2, 29), date(2022, 2, 27))


def test_class1_events_keeps_only_class1_and_earliest_date():
    ev = class1_events(ENF)
    assert set(ev) == {"100", "300"}
    assert ev["100"].initiated == date(2020, 3, 1)
    assert ev["100"].firm == "Acme"


def test_join_and_candidates():
    ev = class1_events(ENF)
    attach_product_codes(ev, RECALLS)
    assert ev["100"].product_codes == {"ABC", "XYZ"}
    cands = candidates(ev, {"ABC": 50000, "XYZ": 10}, min_total=1000)
    assert [c.event.event_id for c in cands] == ["100", "300"]
    assert all(c.product_code == "ABC" and c.class1_events_for_code == 2 for c in cands)
    assert cands[0].device_name == "Pump"


def test_rank_filters_and_orders():
    e = class1_events(ENF)["100"]
    a = Candidate("A", "", e, 1, reports_before=5000, reports_after=3000)
    b = Candidate("B", "", e, 1, reports_before=9000, reports_after=9000)
    c = Candidate("C", "", e, 1, reports_before=100, reports_after=90000)
    assert [x.product_code for x in rank([a, b, c], 2000)] == ["B", "A"]
    assert "| B |" in to_markdown([b], 2)


def test_client_cache(tmp_path):
    from maude_signal.openfda import OpenFDA

    class Resp:
        status_code = 200
        url = "u"
        text = ""

        def json(self):
            return {"meta": {"results": {"total": 7}}}

    class Sess:
        calls = 0

        def get(self, url, params, timeout):
            Sess.calls += 1
            assert "api_key" not in params or params["api_key"] == "k"
            return Resp()

    api = OpenFDA(api_key="k", session=Sess(), pause=0, cache_dir=tmp_path)
    assert api.total("device/event", "x") == 7
    assert api.total("device/event", "x") == 7
    assert Sess.calls == 1
    assert "k" not in "".join(p.read_text() for p in tmp_path.iterdir())
