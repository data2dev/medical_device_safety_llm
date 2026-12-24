import pandas as pd
import pytest

from maude_signal.baselines.kfold import fold_parts, n_train_months, report_md, run_fold, summarize
from maude_signal.labeling.split import load_frozen


def monthly_reports(frozen):
    """One report on the last day of every train month, per group."""
    rows = []
    for key, g in frozen["groups"].items():
        months = pd.period_range(g["window_start"], g["buffer_start"], freq="M")[:-1]
        rows += [{"group": key, "date_received": m.end_time.normalize()} for m in months]
    return pd.DataFrame(rows)


def test_folds_are_ordered_in_time_and_cover_the_train_period():
    frozen = load_frozen()
    df = monthly_reports(frozen)
    tested = []
    for k in range(1, 6):
        parts = fold_parts(df, frozen, k)
        for _, g in df.assign(part=parts).groupby("group"):
            d = g.groupby("part")["date_received"]
            assert d.max()["train"] < d.min()["dev"]
            assert d.max()["dev"] < d.min()["buffer"]
            assert d.max()["buffer"] < d.min()["test"]
            assert (g["part"] == "dev").sum() == 3 and (g["part"] == "buffer").sum() == 1
        tested.append(set(df.index[parts == "test"]))
    # Test blocks never overlap, and only the first block is never tested.
    assert sum(map(len, tested)) == len(set().union(*tested))
    first = df.index[fold_parts(df, frozen, 1).isin(["train", "dev", "buffer"])]
    assert set().union(*tested) == set(df.index) - set(first)


def test_train_months_and_bad_fold():
    frozen = load_frozen()
    assert n_train_months(frozen["groups"]["minimed600"]) == 42  # Nov 2017 to Apr 2021
    with pytest.raises(ValueError):
        fold_parts(monthly_reports(frozen), frozen, 6)


def test_run_fold_on_toy_text():
    pytest.importorskip("sklearn")
    texts = {"alarm": "pump alarm sounded loudly", "battery_power": "battery drained early"}
    rows = [
        {"group": "a", "date_received": d, "text": t, "weak_label": c, "part": part}
        for part, d in zip(
            ["train", "dev", "buffer", "test"],
            pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-08-01"]),
            strict=True,
        )
        for c, t in texts.items()
        for _ in range(8)
    ]
    df = pd.DataFrame(rows)
    f = run_fold(df, df["part"], per_class_cap=100)
    assert f["train_rows"] == 32  # train + dev, not the buffer
    assert f["balanced"] == {"n": 16, "macro_f1": 1.0, "accuracy": 1.0}
    res = {"folds": [f, f], "summary": summarize([f, f])}
    assert res["summary"]["macro_f1_balanced"]["sd"] == 0
    assert "1.000" in report_md(res)
