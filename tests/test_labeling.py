from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from maude_signal.devices import DeviceGroup
from maude_signal.labeling import agreement, annotations, gold, prelabels, sample, split, weak
from maude_signal.labeling.scheme import CLASS_IDS, CLASSES, validate

G = DeviceGroup(
    key="toy",
    name="Toy pump",
    product_codes=("ABC",),
    manufacturer_query="acme",
    recall_family="X",
    recall_event="1",
    recall_date=date(2020, 7, 1),
    years=1,
)


# ---- scheme and code map ---------------------------------------------------------------


def test_scheme_has_12_unique_classes_with_other():
    assert len(CLASS_IDS) == 12 == len(set(CLASS_IDS))
    assert "other_unclear" in CLASS_IDS
    assert all(c.definition and c.name for c in CLASSES)


def test_validate():
    assert validate(" alarm ") == "alarm"
    assert validate("", allow_empty=True) == ""
    with pytest.raises(ValueError):
        validate("leak")


def test_code_map_file_uses_only_known_classes():
    m = weak.load_code_map()
    assert len(m) > 150
    assert set(m.values()) <= set(CLASS_IDS) | {""}
    # every class has at least one code pointing to it
    assert set(CLASS_IDS) <= set(m.values())


CODE_MAP = {
    "break": "physical_damage",
    "battery problem": "battery_power",
    "adverse event without identified device or use problem": "patient_event",
    "insufficient device problem information": "other_unclear",
    "no apparent adverse event": "",
}


@pytest.mark.parametrize(
    "codes, classes, label",
    [
        (["Break"], ["physical_damage"], "physical_damage"),
        (["BREAK", "No Apparent Adverse Event"], ["physical_damage"], "physical_damage"),
        # a device fault beats the non-fault classes
        (
            ["Adverse Event Without Identified Device or Use Problem", "Break"],
            ["physical_damage"],
            "physical_damage",
        ),
        (["Break", "Battery Problem"], ["battery_power", "physical_damage"], ""),
        (
            ["Adverse Event Without Identified Device or Use Problem"],
            ["patient_event"],
            "patient_event",
        ),
        (["No Apparent Adverse Event"], [], ""),
        (["Never Seen Code"], [], ""),
        ([], [], ""),
        (None, [], ""),
        (np.array(["Break", "Battery Problem"]), ["battery_power", "physical_damage"], ""),
    ],
)
def test_weak_label_rule(codes, classes, label):
    got = weak.weak_classes(codes, CODE_MAP)
    assert got == classes
    assert weak.weak_label(got) == label


def test_stratum_and_unmapped():
    assert weak.stratum(["alarm"]) == "alarm"
    assert weak.stratum(["alarm", "battery_power"]) == "ambiguous"
    assert weak.stratum([]) == "none"
    u = weak.unmapped_codes([["Break", "Odd"], ["Odd"], None], CODE_MAP)
    assert u.to_dict() == {"Odd": 2}


# ---- split -----------------------------------------------------------------------------


def reports(n_days=365, start=date(2019, 7, 1)):
    days = [start + timedelta(days=i) for i in range(0, 2 * n_days, 3)]
    return pd.DataFrame(
        {
            "mdr_report_key": [str(i) for i in range(len(days))],
            "group": "toy",
            "date_received": pd.to_datetime(days),
        }
    )


def test_split_cuts_and_assign():
    df = reports()
    s, summary = split.make_split(df, [G], split.SplitRule(test_months=6, buffer_months=1))
    c = summary["groups"]["toy"]
    assert c["test_start"] == "2021-01-01"  # window ends 2021-06-30
    assert c["buffer_start"] == "2020-12-01"
    assert set(s.unique()) == {"train", "buffer", "test"}
    test_dates = df.loc[s == "test", "date_received"]
    assert test_dates.min() >= pd.Timestamp("2021-01-01")
    assert df.loc[s == "train", "date_received"].max() < pd.Timestamp("2020-12-01")
    assert sum(c["counts"].values()) == len(df)


def test_split_compare_detects_changes():
    df = reports()
    _, frozen = split.make_split(df, [G])
    assert split.compare(df, frozen) == []
    late = pd.DataFrame(
        {"mdr_report_key": ["new"], "group": ["toy"], "date_received": [pd.Timestamp("2021-03-01")]}
    )
    diffs = split.compare(pd.concat([df, late], ignore_index=True), frozen)
    assert len(diffs) == 1 and diffs[0].startswith("toy.test")


# ---- sample ----------------------------------------------------------------------------


def test_allocate_floor_and_total():
    sizes = pd.Series({"a": 1000, "b": 50, "c": 3, "d": 0})
    q = sample.allocate(sizes, 40, floor=5)
    assert q.sum() == 40
    assert q["c"] == 3 and q["b"] >= 5 and "d" not in q
    assert q["a"] > q["b"]
    small = sample.allocate(pd.Series({"a": 4, "b": 2}), 40, floor=5)
    assert small.to_dict() == {"a": 4, "b": 2}


def toy_reports(n=900):
    codes = (["Break"] * 6 + ["Battery Problem"] * 3 + ["No Apparent Adverse Event"]) * (n // 10)
    rng = pd.date_range("2019-07-01", "2021-06-30", periods=n)
    return pd.DataFrame(
        {
            "mdr_report_key": [f"k{i}" for i in range(n)],
            "report_number": [f"r{i}" for i in range(n)],
            "group": "toy",
            "product_code": "ABC",
            "brand_name": "PUMP",
            "model_number": "X",
            "event_type": "Malfunction",
            "date_received": rng,
            "event_text": [f"text {i % 400}" for i in range(n)],  # some duplicate texts
            "mfr_text": "",
            "product_problems": [[c] for c in codes],
        }
    )


def test_build_sample_is_stratified_hidden_and_reproducible():
    df = toy_reports()
    _, frozen = split.make_split(df, [G])
    args = dict(per_group=30, floor=5, n_relabel=10, n_second=12, code_map=CODE_MAP)
    shown, meta = sample.build_sample(df, frozen, **args)
    assert len(shown) == 30 and shown["mdr_report_key"].is_unique
    assert list(shown["item"]) == list(range(1, 31))
    # only test-split reports
    test_keys = set(df.loc[split.split_from_frozen(df, frozen) == "test", "mdr_report_key"])
    assert set(shown["mdr_report_key"]) <= test_keys
    # no codes or weak labels leak into what the labeler sees
    assert not {"product_problems", "weak_labels", "stratum"} & set(shown.columns)
    assert set(meta["stratum"]) == {"physical_damage", "battery_power", "none"}
    assert (meta.groupby("stratum").size() >= 5).all()
    assert meta["relabel"].sum() == 10 and meta["second_annotator"].sum() == 12
    # no repeated narrative within the group
    assert not shown.merge(df[["mdr_report_key"]])["event_text"].duplicated().any()
    shown2, _ = sample.build_sample(df, frozen, **args)
    pd.testing.assert_frame_equal(shown, shown2)


# ---- annotations, gold, agreement ------------------------------------------------------


def test_save_and_load_round_trip(tmp_path):
    p = annotations.path_for("Amit A.", "gold", tmp_path)
    assert p.name == "amit-a_gold.csv"
    annotations.save_one(p, "k1", "alarm", "alarm", note=" hi ")
    annotations.save_one(p, "k2", "battery_power", "physical_damage", unsure=True)
    annotations.save_one(p, "k1", "software_interface")  # relabel replaces
    df = annotations.load(p)
    assert df.set_index("mdr_report_key")["label"].to_dict() == {
        "k1": "software_interface",
        "k2": "battery_power",
    }
    assert df.set_index("mdr_report_key").loc["k2", "unsure"]
    with pytest.raises(ValueError):
        annotations.save_one(p, "k3", "not_a_class")


def test_load_accepts_filled_spreadsheet_and_reports_bad_labels(tmp_path):
    p = tmp_path / "sheet.csv"
    pd.DataFrame(
        {"item": [1, 2, 3], "mdr_report_key": ["a", "b", "c"], "label": ["alarm", "", "oops"]}
    ).to_csv(p, index=False)
    with pytest.raises(ValueError, match="oops"):
        annotations.load(p)
    assert annotations.load(p, strict=False)["mdr_report_key"].tolist() == ["a", "c"]


def test_queue_and_days_since():
    meta = pd.DataFrame(
        {"item": [2, 1, 3], "mdr_report_key": ["b", "a", "c"], "relabel": [True, False, True]}
    )
    meta["second_annotator"] = False
    assert annotations.queue(meta, "gold") == ["a", "b", "c"]
    assert annotations.queue(meta, "relabel") == ["b", "c"]
    now = datetime(2027, 1, 10, tzinfo=timezone.utc)
    first = pd.DataFrame({"mdr_report_key": ["b"], "labeled_at": ["2027-01-01T00:00:00+00:00"]})
    assert annotations.days_since(first, "b", now) == pytest.approx(9)
    assert annotations.days_since(first, "x", now) is None


def test_cohen_kappa_known_values():
    assert agreement.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    # classic example: po = 0.7, pe = 0.5 -> kappa 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 3 + ["n"] * 2 + ["n"] * 4 + ["y"] * 1
    assert agreement.cohen_kappa(a, b) == pytest.approx(0.4)


def test_compare_and_markdown(tmp_path):
    t0 = datetime(2027, 1, 1, tzinfo=timezone.utc)
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    labs_a = ["alarm", "alarm", "battery_power", "physical_damage"] * 5
    labs_b = ["alarm", "software_interface", "battery_power", "physical_damage"] * 5
    for i, (x, y) in enumerate(zip(labs_a, labs_b, strict=True)):
        annotations.save_one(pa, f"k{i}", x, now=t0)
        annotations.save_one(pb, f"k{i}", y, now=t0 + timedelta(days=8))
    r = agreement.compare(annotations.load(pa), annotations.load(pb))
    assert r["n"] == 20 and r["raw_agreement"] == pytest.approx(0.75)
    assert r["median_days_between"] == pytest.approx(8)
    pc = r["per_class"].set_index("class")
    assert pc.loc["battery_power", "agreement"] == 1.0
    assert pc.loc["alarm", "agreement"] == pytest.approx(2 * 5 / 15, abs=1e-3)
    md = agreement.to_markdown(r, "a.csv", "b.csv")
    assert "Cohen's kappa" in md and "Disagreements" in md and "Warning" not in md


def test_build_gold(tmp_path):
    meta = pd.DataFrame(
        {
            "item": [2, 1],
            "mdr_report_key": ["b", "a"],
            "group": "toy",
            "stratum": ["alarm", "none"],
            "weight": [10.0, 3.0],
            "relabel": [True, False],
            "second_annotator": [False, True],
        }
    )
    p = tmp_path / "amit_gold.csv"
    annotations.save_one(p, "a", "alarm")
    annotations.save_one(p, "b", "use_error")
    g = gold.build_gold(annotations.load(p), meta, "amit")
    assert g["mdr_report_key"].tolist() == ["a", "b"]
    assert list(g.columns) == gold.GOLD_COLUMNS
    annotations.save_one(p, "zzz", "alarm")
    with pytest.raises(ValueError, match="not in the gold sample"):
        gold.build_gold(annotations.load(p), meta, "amit")


# ---- LLM pre-labels --------------------------------------------------------------------


def test_prelabel_file_covers_gold_sample_and_is_valid():
    pl = prelabels.load_prelabels()
    meta = pd.read_csv(sample.LABELS_DIR / "gold_sample_meta.csv", dtype={"mdr_report_key": str})
    assert set(pl.index) == set(meta["mdr_report_key"])
    assert pl["label"].isin(CLASS_IDS).all()
    assert pl["secondary_label"].isin(("",) + CLASS_IDS).all()
    assert pl["confidence"].isin(prelabels.CONFIDENCE).all()
    assert (pl["reason"].str.len() > 0).all()


def test_prelabels_live_outside_annotations_and_only_show_in_gold():
    assert prelabels.PRELABELS_PATH.parent != annotations.ANNOTATIONS_DIR
    assert prelabels.shows_suggestions("gold")
    assert not prelabels.shows_suggestions("relabel")
    assert not prelabels.shows_suggestions("second")


def test_load_prelabels_falls_back_to_unsure_flag(tmp_path):
    p = tmp_path / "pl.csv"
    pd.DataFrame(
        {"mdr_report_key": ["a", "b"], "label": ["alarm", "use_error"], "unsure": [True, False]}
    ).to_csv(p, index=False)
    pl = prelabels.load_prelabels(p)
    assert pl["confidence"].to_dict() == {"a": "unsure", "b": "sure"}
    assert prelabels.load_prelabels(tmp_path / "missing.csv").empty


def test_save_records_suggestion_and_reads_old_files(tmp_path):
    p = tmp_path / "amit_gold.csv"
    pd.DataFrame({"mdr_report_key": ["old"], "label": ["alarm"]}).to_csv(p, index=False)
    annotations.save_one(p, "new", "use_error", suggested="alarm")
    df = annotations.load(p).set_index("mdr_report_key")
    assert df.loc["old", "suggested"] == "" and df.loc["new", "suggested"] == "alarm"
    assert df.loc["old", "label"] == "alarm"  # an earlier label is kept untouched
