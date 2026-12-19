from datetime import date

import duckdb
import pandas as pd
import pytest

from maude_signal.clean import clean, drop_superseded, has_content, redact
from maude_signal.devices import GROUPS, DeviceGroup
from maude_signal.extract import Manifest, extract_group, flatten, months
from maude_signal.pipeline import build
from maude_signal.quality import DataQualityError, Thresholds

GROUP = DeviceGroup(
    key="toy",
    name="Toy pump",
    product_codes=("ABC",),
    manufacturer_query="acme",
    recall_family=r"PUMP\s*9",
    recall_event="1",
    recall_date=date(2020, 3, 1),
    min_rows=1,
)


def record(key, received, event="PUMP STOPPED DELIVERING.", mfr="", **kw):
    texts = [
        {"mdr_text_key": "1", "text_type_code": "Description of Event or Problem", "text": event}
    ]
    if mfr:
        texts.append(
            {
                "mdr_text_key": "2",
                "text_type_code": "Additional Manufacturer Narrative",
                "text": mfr,
            }
        )
    rec = {
        "mdr_report_key": key,
        "report_number": kw.pop("report_number", f"RN-{key}"),
        "date_received": received,
        "date_of_event": kw.pop("date_of_event", "20200101"),
        "date_changed": kw.pop("date_changed", received),
        "event_type": "Malfunction",
        "product_problems": ["Battery Problem", "Battery Problem"],
        "patient": [{"patient_problems": ["No Known Impact"]}],
        "device": [
            {"device_report_product_code": "XYZ", "brand_name": "OTHER"},
            {
                "device_report_product_code": "ABC",
                "brand_name": kw.pop("brand", "PUMP 9"),
                "manufacturer_d_name": "ACME",
                "model_number": "M1",
                "lot_number": kw.pop("lot", "L1"),
            },
        ],
        "mdr_text": texts,
    }
    rec.update(kw)
    return rec


# ---- extract ---------------------------------------------------------------------------


def test_months_clips_both_ends():
    ms = months(date(2019, 11, 21), date(2020, 2, 10))
    assert [m.label for m in ms] == ["2019-11", "2019-12", "2020-01", "2020-02"]
    assert ms[0].start == date(2019, 11, 21) and ms[0].end == date(2019, 11, 30)
    assert ms[-1].end == date(2020, 2, 10)


def test_flatten_picks_matching_device_and_dedups_lists():
    rec = record("1", "20200105")
    rec["mdr_text"].append(dict(rec["mdr_text"][0], mdr_text_key="0"))  # repeated text
    row = flatten(rec, GROUP)
    assert row["product_code"] == "ABC" and row["brand_name"] == "PUMP 9"
    assert row["product_problems"] == ["Battery Problem"]
    assert row["patient_problems"] == ["No Known Impact"]
    assert row["event_text_raw"] == "PUMP STOPPED DELIVERING."


def test_group_search_query():
    q = GROUPS["bsc_pacemaker"].search(date(2021, 1, 1), date(2021, 1, 31))
    assert q == (
        "device.device_report_product_code:(LWP OR NKE) AND device.manufacturer_d_name:boston"
        " AND date_received:[20210101 TO 20210131]"
    )
    assert GROUPS["minimed600"].in_recall_family("PUMP MMT-1780KPK 670G", None)
    assert not GROUPS["minimed600"].in_recall_family("530G INSULIN PUMP MMT-751NAS", None)


class FakeClient:
    """Serves records by date_received; counts calls so incremental logic can be tested."""

    def __init__(self, records):
        self.records = records
        self.pages = 0
        self.totals = 0

    def _match(self, search):
        lo, hi = search.split("date_received:[")[1].rstrip("]").split(" TO ")
        return [r for r in self.records if lo <= r["date_received"] <= hi]

    def iter_pages(self, endpoint, search):
        rows = self._match(search)
        self.pages += 1
        for i in range(0, len(rows), 2):  # tiny pages to exercise paging
            yield rows[i : i + 2], len(rows)

    def total(self, endpoint, search):
        self.totals += 1
        return len(self._match(search))


def toy_group(start, end):
    """GROUP with an explicit date window instead of years around the recall."""
    g = GROUP

    class G(DeviceGroup):
        @property
        def start(self):
            return start

        @property
        def end(self):
            return end

    return G(**{f: getattr(g, f) for f in g.__dataclass_fields__})


def test_extract_is_incremental(tmp_path):
    g = toy_group(date(2020, 1, 1), date(2020, 2, 29))
    recs = [record(str(i), "20200110") for i in range(3)] + [record("9", "20200215")]
    client = FakeClient(recs)
    man = Manifest(tmp_path / "raw" / "manifest.json")

    s1 = extract_group(client, g, tmp_path / "raw", man, today=date(2020, 3, 5), log=lambda *_: 0)
    assert s1["fetched"] == 2 and s1["rows"] == 4
    assert man.get("toy", "2020-01")["openfda_total"] == 3

    # Recent months are re-checked: unchanged totals mean no download.
    s2 = extract_group(
        client, g, tmp_path / "raw", Manifest(man.path), today=date(2020, 3, 5), log=lambda *_: 0
    )
    assert s2["unchanged"] == 2 and s2["fetched"] == 0

    # A new report in February triggers a re-download of February only.
    client.records.append(record("10", "20200220"))
    s3 = extract_group(
        client, g, tmp_path / "raw", Manifest(man.path), today=date(2020, 3, 5), log=lambda *_: 0
    )
    assert s3["fetched"] == 1 and s3["unchanged"] == 1

    # Months that settled long ago are skipped without asking openFDA.
    before = client.totals
    s4 = extract_group(
        client, g, tmp_path / "raw", Manifest(man.path), today=date(2021, 1, 1), log=lambda *_: 0
    )
    assert s4["skipped"] == 2 and client.totals == before


# ---- clean -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected,n",
    [
        ("SERIAL (B)(4) LOT (b) (6).", "SERIAL [REDACTED_B4] LOT [REDACTED_B6].", 2),
        ("DATE: ( B )( 6 ) 2019", "DATE: [REDACTED_B6] 2019", 1),
        ("REPORTED. (B)(4.", "REPORTED. [REDACTED_B4].", 1),
        ("TESTING. (B)((4). NEXT", "TESTING. [REDACTED_B4]. NEXT", 1),
        ("MORNING (B)()6) 2021", "MORNING [REDACTED_B6] 2021", 1),
        ("ON (B)() 2019 W", "ON [REDACTED] 2019 W", 1),
        ("ON (B)(60 2023 DUE", "ON [REDACTED_B6] 2023 DUE", 1),
        ("ON (B)(64), 2021.", "ON [REDACTED_B6], 2021.", 1),
        ("UNIT (B)($). X", "UNIT [REDACTED]. X", 1),
        ("no markers  here\n\n next", "no markers here\nnext", 0),
    ],
)
def test_redact(raw, expected, n):
    assert redact(raw) == (expected, n)


def test_has_content():
    assert not has_content("")
    assert not has_content("N/A")
    assert not has_content("[REDACTED_B4]")
    assert not has_content("UNKNOWN.")
    assert has_content("PUMP ALARMED")


def test_drop_superseded():
    assert drop_superseded("A B.\n\nA B. C D.") == "A B. C D."
    assert drop_superseded("X.\n\nY.") == "X.\n\nY."


def raw_frame(recs):
    return pd.DataFrame([flatten(r, GROUP) for r in recs])


def test_clean_drops_empty_and_fixes_dates():
    recs = [
        record("1", "20200110"),
        record("2", "20200111", event="(B)(6)", mfr="NA"),  # nothing left -> dropped
        record("3", "20200112", date_of_event="20200301"),  # event after receipt -> null
        record("4", "notadate"),  # unusable receipt date -> dropped
    ]
    df, steps = clean(raw_frame(recs), today=date(2021, 1, 1))
    assert sorted(df["mdr_report_key"]) == ["1", "3"]
    assert steps["dropped_empty_narrative"] == 1 and steps["dropped_bad_date_received"] == 1
    assert pd.isna(df.set_index("mdr_report_key").loc["3", "date_of_event"])
    assert str(df["month"].iloc[0].date()) == "2020-01-01"


def test_dedup_rules():
    recs = [
        record("1", "20200110", date_changed="20200110"),
        record("1", "20200110", date_changed="20200301", event="NEWER VERSION TEXT"),
        record("2", "20200111", report_number="RN-X", date_changed="20200111"),
        record("3", "20200111", report_number="RN-X", date_changed="20200201"),
        # same event filed twice: same lot, event date and text
        record("4", "20200115", event="PUMP CRACKED"),
        record("5", "20200120", event="PUMP CRACKED"),
        # same text but different lot: a different event, kept
        record("6", "20200120", event="PUMP CRACKED", lot="L2"),
    ]
    df, steps = clean(raw_frame(recs), today=date(2021, 1, 1))
    got = df.set_index("mdr_report_key")
    assert sorted(got.index) == ["1", "3", "4", "6"]
    assert got.loc["1", "event_text"] == "NEWER VERSION TEXT"
    assert got.loc["4", "n_duplicates"] == 2
    assert steps["dropped_duplicates"] == {
        "same_mdr_report_key": 1,
        "same_report_number": 1,
        "same_event": 1,
    }


# ---- pipeline end to end ---------------------------------------------------------------


def test_build_end_to_end(tmp_path):
    g = toy_group(date(2020, 1, 1), date(2020, 2, 29))
    recs = [record(str(i), f"202001{10 + i}", event=f"EVENT {i} ALARM") for i in range(3)]
    recs += [record("9", "20200215", brand="PUMP 2")]
    report = build(tmp_path, [g], client=FakeClient(recs), today=date(2020, 6, 1), log=lambda *_: 0)
    assert report["passed"] and report["rows"] == 4
    con = duckdb.connect(str(tmp_path / "maude.duckdb"), read_only=True)
    counts = con.execute(
        "select strftime(month, '%Y-%m'), reports, recall_family_reports "
        "from monthly_counts order by 1"
    ).fetchall()
    assert counts == [("2020-01", 3, 3), ("2020-02", 1, 0)]
    assert con.execute("select count(*) from report_problems").fetchall()[0][0] == 4


def test_build_fails_loudly_and_keeps_last_good_build(tmp_path):
    g = toy_group(date(2020, 1, 1), date(2020, 2, 29))
    recs = [record("1", "20200110")]  # February has no reports
    with pytest.raises(DataQualityError, match="no_empty_months"):
        build(tmp_path, [g], client=FakeClient(recs), today=date(2020, 6, 1), log=lambda *_: 0)
    assert (tmp_path / "processed" / "quality_report.json").exists()
    assert not (tmp_path / "processed" / "reports.parquet").exists()


def test_empty_narrative_threshold(tmp_path):
    g = toy_group(date(2020, 1, 1), date(2020, 1, 31))
    recs = [record("1", "20200110"), record("2", "20200111", event="UNK")]
    with pytest.raises(DataQualityError, match="empty_narrative_share"):
        build(
            tmp_path,
            [g],
            client=FakeClient(recs),
            today=date(2020, 6, 1),
            thresholds=Thresholds(max_empty_share=0.1),
            log=lambda *_: 0,
        )
