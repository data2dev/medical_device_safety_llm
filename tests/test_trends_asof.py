import pandas as pd

from maude_signal.extract import EVENT_TEXT, MFR_TEXT
from maude_signal.trends.asof import submissions, text_asof
from maude_signal.trends.sensitivity import first_alarm


def block(key, kind, text):
    return {"mdr_text_key": str(key), "text_type_code": kind, "text": text}


RECORD = {
    "date_received": "20190710",
    "suppl_dates_fda_received": "05/20/2022;07/25/2019",
    "mdr_text": [
        block(330330310, MFR_TEXT, "RETROSPECTIVE REVIEW AFTER THE RECALL."),
        block(151000000, MFR_TEXT, "NO PRODUCT HAS BEEN RETURNED."),
        block(151000021, EVENT_TEXT, "THE PUMP STOPPED."),  # filed with the block above
        block(178435515, MFR_TEXT, "MISSING RETAINER RING."),
    ],
}


def test_submissions_pair_with_follow_up_dates():
    subs, matched = submissions(RECORD)
    assert matched
    assert [str(d.date()) for d, _ in subs] == ["2019-07-10", "2019-07-25", "2022-05-20"]
    assert [len(g) for _, g in subs] == [2, 1, 1]


def test_text_asof_leaves_out_later_follow_ups():
    first = text_asof(RECORD, pd.Timestamp("2019-07-20"))
    assert first == "THE PUMP STOPPED.\n\nNO PRODUCT HAS BEEN RETURNED."
    july = text_asof(RECORD, pd.Timestamp("2019-07-31"))
    assert "RETAINER" in july and "RETROSPECTIVE" not in july
    assert "RETROSPECTIVE" in text_asof(RECORD, pd.Timestamp("2022-12-31"))


def test_extra_submissions_take_the_last_known_date():
    subs, matched = submissions(RECORD | {"suppl_dates_fda_received": "07/25/2019"})
    assert not matched
    assert str(subs[-1][0].date()) == "2019-07-25"


def test_a_level_shift_in_the_baseline_can_hide_an_alarm():
    months = [str(m) for m in pd.period_range("2017-12", "2019-10", freq="M")]
    # High until June 2018, low after the coding change, then a rise from May 2019.
    n = [200] * 7 + [100, 95, 105, 100, 98] + [100] * 5 + [170] * 6
    counts = pd.DataFrame({"month": months, "n": n, "labeled": 1000})
    assert first_alarm(counts)["first_alarm"] is None
    after = first_alarm(counts, "2018-07", 8)
    assert after["first_alarm"] is not None and after["lead_days"] > 0
