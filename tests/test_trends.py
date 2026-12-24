import json

import numpy as np
import pandas as pd

from maude_signal.llm.client import ChatClient, ModelConfig
from maude_signal.trends import signals
from maude_signal.trends.label import make_batches, run
from maude_signal.trends.sample import draw, to_label


def make_reports(n=60) -> pd.DataFrame:
    df = pd.DataFrame({"mdr_report_key": [str(1000 + i) for i in range(n)]})
    df["group"] = ["minimed600" if i % 3 else "abbott_scs" for i in range(n)]
    df["date_received"] = pd.to_datetime(
        ["2020-01-10" if i % 2 else "2020-02-10" for i in range(n)]
    )
    df["in_recall_family"] = True
    df["event_text"] = [f"EVENT NUMBER {i if i > 5 else 0}" for i in range(n)]
    df["mfr_text"] = ""
    for c in ("product_code", "brand_name", "model_number", "event_type"):
        df[c] = "X"
    return df


def test_draw_is_balanced_nested_and_order_independent():
    df = make_reports()
    s = draw(df, per_round=3, rounds=2)
    assert (s.groupby(["group", "month", "round"]).size() == 3).all()
    assert s["round"].is_monotonic_increasing
    assert set(s["month_reports"]) == {10, 20}
    again = draw(df.sample(frac=1, random_state=1), per_round=3, rounds=2)
    pd.testing.assert_frame_equal(s, again)
    more = draw(df, per_round=3, rounds=3)
    assert set(s["mdr_report_key"]) <= set(more["mdr_report_key"])
    assert to_label(s)["text_id"].is_unique


class Response:
    status_code = 200

    def __init__(self, n):
        items = [{"id": f"R{i + 1}", "label": "alarm", "confidence": 0.9} for i in range(n)]
        self.body = {"choices": [{"message": {"content": json.dumps({"results": items})}}]}

    def json(self):
        return self.body


class Session:
    calls = 0

    def post(self, url, json, **_):
        self.calls += 1
        return Response(json["messages"][1]["content"].count("### Report"))


def test_labeling_stops_at_the_cap_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    sample = draw(make_reports(), per_round=5, rounds=2)
    batching = {"budget_chars": 60000, "max_reports": 5}
    total = len(list(make_batches(sample, batching)))
    http = Session()

    def client():
        cfg = ModelConfig(name="gemini/test", rpm=0)
        return ChatClient(cfg, cache_dir=tmp_path, session=http)

    labels, p = run(sample, client(), batching, max_requests=2)
    assert (http.calls, p["requests_done"], p["stopped"]) == (2, 2, "request cap")
    assert len(labels) == 10
    labels, p = run(sample, client(), batching, max_requests=100)
    assert (http.calls, p["requests_done"], p["stopped"]) == (total, total, "complete")
    assert p["reports_covered"] == len(sample)


def test_cusum_flags_a_sustained_rise_and_not_a_flat_series():
    total = np.full(36, 100.0)
    rng = np.random.default_rng(0)
    flat = rng.binomial(100, 0.1, 36).astype(float)
    rise = flat.copy()
    rise[20:] += 15
    _, stat, alarm = signals.cusum(flat, total)
    assert not alarm.any() and (stat[: signals.BASELINE_MONTHS] == 0).all()
    _, _, alarm = signals.cusum(rise, total)
    assert 20 <= alarm.argmax() <= 24


def test_recall_check_measures_lead_from_the_end_of_the_alarm_month():
    months = signals.full_months("abbott_scs")
    assert "2021-07" not in months and "2021-08" in months  # window starts mid-July
    rows = []
    for m in months:
        hot = m >= "2023-01"
        rows += [("abbott_scs", m, "software_interface")] * (50 if hot else 10)
        rows += [("abbott_scs", m, "battery_power")] * 90
    series = signals.analyze(
        signals.count_labels(pd.DataFrame(rows, columns=["group", "month", "label"]))
    )
    empty = series.assign(alarm=False)
    both = [series, *(empty.assign(group=g) for g in ("minimed600", "bsc_pacemaker"))]
    scs = next(r for r in signals.recall_check(pd.concat(both)) if r["group"] == "abbott_scs")
    assert scs["first_alarm_before_recall"] == "2023-01"
    assert scs["lead_days"] == 168  # 31 January to 18 July 2023
    assert scs["other_modes_alarmed_before_recall"] == []
