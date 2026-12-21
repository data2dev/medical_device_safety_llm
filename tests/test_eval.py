import json

import pandas as pd
import pytest

from maude_signal.baselines import rules
from maude_signal.baselines.codes import ProblemCodes
from maude_signal.eval import RunInfo, metrics, report_text, results_table, score, score_file
from maude_signal.labeling.scheme import CLASS_IDS


def test_f1_by_hand():
    y = ["alarm", "alarm", "use_error", "use_error"]
    p = ["alarm", "use_error", "use_error", "use_error"]
    pc = metrics.per_class(y, p)
    assert pc.loc["alarm", "precision"] == 1.0
    assert pc.loc["alarm", "recall"] == 0.5
    assert pc.loc["use_error", "f1"] == pytest.approx(0.8)
    # macro-F1 over the two classes present only
    assert metrics.macro_f1(y, p) == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics.accuracy(y, p) == 0.75


def test_invalid_predictions_count_as_wrong():
    y = ["alarm", "alarm"]
    p = ["alarm", "not a class"]
    assert metrics.accuracy(y, p) == 0.5
    conf = metrics.confusion(y, p)
    assert conf.loc["alarm", metrics.INVALID] == 1


def test_weights_change_accuracy():
    y, p = ["alarm", "use_error"], ["alarm", "alarm"]
    assert metrics.accuracy(y, p, weights=[9, 1]) == 0.9


def test_bootstrap_interval_brackets_point():
    y = ["alarm", "use_error"] * 20
    p = ["alarm", "use_error"] * 15 + ["use_error", "alarm"] * 5
    lo, hi = metrics.bootstrap_ci(y, p, n=200)
    assert lo <= metrics.macro_f1(y, p) <= hi


def toy_gold():
    return pd.DataFrame(
        {
            "mdr_report_key": ["1", "2", "3"],
            "group": ["a", "a", "b"],
            "label": ["alarm", "battery_power", "patient_event"],
            "secondary_label": ["", "alarm", ""],
            "unsure": [False] * 3,
            "weight": [1.0, 2.0, 3.0],
            "text": ["x", "y", "z"],
        }
    )


def test_score_writes_results_and_table(tmp_path):
    gold = toy_gold()
    m = score("toy", ["alarm", "alarm", "patient_event"], gold, RunInfo(seconds=3), tmp_path)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["accuracy_primary_or_secondary"] == 1.0
    assert m["seconds_per_1000"] == pytest.approx(1000)
    saved = json.loads((tmp_path / "toy" / "metrics.json").read_text())
    assert saved["method"] == "toy"
    assert len(pd.read_csv(tmp_path / "toy" / "predictions.csv")) == 3
    assert "toy" in results_table(tmp_path)


def test_score_file_marks_missing_as_invalid(tmp_path, monkeypatch):
    import maude_signal.eval.harness as h

    monkeypatch.setattr(h, "load_gold", toy_gold)
    f = tmp_path / "p.csv"
    pd.DataFrame({"mdr_report_key": ["1", "3"], "label": ["alarm", "patient_event"]}).to_csv(
        f, index=False
    )
    m = score_file("p", f, results_dir=tmp_path)
    assert m["invalid_share"] == pytest.approx(1 / 3)


def test_report_text():
    assert report_text("A", None) == "A"
    assert report_text(" A ", "B") == "A\n\nB"
    assert report_text(float("nan"), "B") == "B"


def test_problem_codes_baseline():
    meta = pd.DataFrame(
        {"mdr_report_key": ["1", "2", "3"], "weak_labels": ["alarm", "battery_power|alarm", None]}
    )
    pred = ProblemCodes(meta).predict(pd.DataFrame({"mdr_report_key": ["1", "2", "3", "4"]}))
    assert pred == ["alarm", "battery_power", "other_unclear", "other_unclear"]


# ---- keyword rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,label",
    [
        ("THE PACEMAKER WAS EXPLANTED DUE TO PREMATURE BATTERY DEPLETION.", "battery_power"),
        ("THE RETAINER RING WAS MISSING AND THE RESERVOIR WOULD NOT LOCK.", "physical_damage"),
        ("THE PUMP DISPLAYED AN INSULIN FLOW BLOCKED ALARM.", "therapy_delivery"),
        ("HIGH OUT-OF-RANGE PACING IMPEDANCE ON THE RIGHT VENTRICULAR LEAD.", "electrical_lead"),
        ("THE PACEMAKER COULD NOT BE INTERROGATED.", "wireless_comm"),
        ("THE PATIENT'S LEADS HAD MIGRATED AND WERE REPLACED.", "migration_position"),
        ("THE PATIENT EXPERIENCED PAIN AT THE IPG SITE.", "patient_event"),
        ("THE IPG WAS EXPLANTED FOR AN UNKNOWN REASON.", "other_unclear"),
        ("THE PUMP DID NOT PASS THE AUDIO BEEP TEST.", "alarm"),
    ],
)
def test_rules_examples(text, label):
    assert rules.classify(text) == label


def test_rules_negation():
    t = "there was no leak"
    assert rules.is_negated(t, t.index("leak"))
    t = "there was a leak"
    assert not rules.is_negated(t, t.index("leak"))
    t = "the pump did not pass the audio test"
    assert not rules.is_negated(t, t.index("audio"))
    # a negated damage cue must not decide the class
    assert rules.classify("NO DAMAGE OR CRACKS WERE OBSERVED. PATIENT HAD HIGH BLOOD GLUCOSE.") == (
        "patient_event"
    )
    assert rules.classify("A LEAK WAS NOT FOUND. THE PATIENT REPORTED PAIN.") == "patient_event"


def test_rules_only_emit_known_classes():
    assert all(r.label in CLASS_IDS for r in rules.RULES)
