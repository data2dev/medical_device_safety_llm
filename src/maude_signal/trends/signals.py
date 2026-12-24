"""Monthly failure-mode shares and a CUSUM test for a rising one, checked against recalls.

    python -m maude_signal.trends.signals codes     # needs `make data`; monthly_codes.csv
    python -m maude_signal.trends.signals run       # needs only the repo

Two sources of labels go through the same test:

* `llm`: the labeled monthly sample (`trends.label`), about 100 reports a month;
* `codes`: the reporters' own problem codes, mapped to our classes, on every report.

THE RULE, fixed before any monthly share was computed (see the git history):

1. Per device group and failure mode, x_t = share of month t's labeled reports in the
   class. Shares, not counts, because filing comes in batches. Partial months are dropped.
2. Baseline = the first 12 full months. p0 is its pooled share, with half a report added.
3. z_t = (x_t - p0) / s_t, where s_t is the larger of the binomial standard error of
   x_t - p0 and the month-to-month standard deviation in the baseline. The second term
   matters for `codes`, where thousands of reports a month make sampling error tiny.
4. One-sided CUSUM after the baseline: S_t = max(0, S_{t-1} + z_t - 0.5). An alarm starts in
   the first month with S_t > 5. The sum restarts at 0 after an alarm.
5. The failure mode that matches each recall's stated reason is fixed in `RECALL_MODE`.
   Lead time = recall date minus the end of the first alarm month for that class, if the
   alarm came before the recall. Alarms on the other classes before the recall are counted
   too: they are the price of the test (false alarms, or problems outside this recall).

The baseline takes 12 of the 24 months before each recall, so lead time is at most a year.
Three recalls are examples, not evidence that the method works in general.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..devices import GROUPS
from ..labeling.scheme import CLASS_IDS
from ..labeling.weak import REPO_ROOT, add_weak_labels
from .label import LABELS_PATH
from .sample import SAMPLE_PATH

BASELINE_MONTHS = 12
K = 0.5
H = 5.0
MIN_LABELS = 20  # months with fewer labeled reports are dropped

RECALL_MODE = {
    "minimed600": "physical_damage",  # broken or missing retainer ring
    "bsc_pacemaker": "battery_power",  # high battery impedance
    "abbott_scs": "software_interface",  # cannot exit MRI mode
}
OUT_DIR = REPO_ROOT / "results" / "trends"
SOURCES = {
    "llm": "LLM labels (monthly sample)",
    "codes": "Reporters' problem codes (all reports)",
}


def full_months(group: str) -> list[str]:
    """Calendar months that lie wholly inside the group's window."""
    g = GROUPS[group]
    days = pd.date_range(g.start, g.end, freq="D")
    months = days.to_period("M")
    counts = months.value_counts()
    return sorted(str(m) for m, n in counts.items() if n == m.days_in_month)


def count_labels(df: pd.DataFrame) -> pd.DataFrame:
    """`df` (group, month, label) -> group, month, label, n (class), labeled (month)."""
    parts = []
    for group, d in df[df["label"] != ""].groupby("group"):
        table = pd.crosstab(d["month"], d["label"]).reindex(
            index=full_months(group), columns=list(CLASS_IDS), fill_value=0
        )
        long = table.rename_axis("month").reset_index().melt("month", var_name="label")
        long = long.rename(columns={"value": "n"})
        long["labeled"] = long["month"].map(table.sum(axis=1))
        long.insert(0, "group", group)
        parts.append(long)
    return pd.concat(parts, ignore_index=True)


def llm_counts() -> pd.DataFrame:
    sample = pd.read_parquet(SAMPLE_PATH, columns=["group", "month", "text_id"])
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)[["text_id", "label"]]
    return count_labels(sample.merge(labels, on="text_id"))


def code_counts(reports: pd.DataFrame) -> pd.DataFrame:
    df = add_weak_labels(reports)
    df["month"] = df["date_received"].dt.strftime("%Y-%m")
    return count_labels(df.rename(columns={"weak_label": "label"})[["group", "month", "label"]])


def wilson(n: np.ndarray, total: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    p = n / total
    mid = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return np.clip(mid - half, 0, 1), np.clip(mid + half, 0, 1)


def cusum(
    n: np.ndarray, total: np.ndarray, baseline: int = BASELINE_MONTHS
) -> tuple[float, np.ndarray, np.ndarray]:
    """(p0, S_t, alarm_t) for one series of monthly counts; baseline months have S = 0."""
    b = slice(0, baseline)
    n0, t0 = n[b].sum(), total[b].sum()
    p0 = (n0 + 0.5) / (t0 + 1)
    x = n / total
    between = np.std(x[b], ddof=1)
    s, stat, alarm = 0.0, np.zeros(len(n)), np.zeros(len(n), dtype=bool)
    for t in range(baseline, len(n)):
        se = max(np.sqrt(p0 * (1 - p0) * (1 / total[t] + 1 / t0)), between)
        s = max(0.0, s + (x[t] - p0) / se - K)
        stat[t] = s
        if s > H:
            alarm[t] = True
            s = 0.0
    return p0, stat, alarm


def analyze(counts: pd.DataFrame) -> pd.DataFrame:
    out = []
    counts = counts[counts["labeled"] >= MIN_LABELS]
    for _, d in counts.groupby(["group", "label"], sort=False):
        d = d.sort_values("month").reset_index(drop=True)
        n, total = d["n"].to_numpy(float), d["labeled"].to_numpy(float)
        d["share"] = n / total
        d["low"], d["high"] = wilson(n, total)
        d["baseline"], d["cusum"], d["alarm"] = cusum(n, total)
        d["in_baseline"] = np.arange(len(d)) < BASELINE_MONTHS
        out.append(d)
    return pd.concat(out, ignore_index=True)


def recall_check(series: pd.DataFrame) -> list[dict]:
    rows = []
    for group, mode in RECALL_MODE.items():
        d = series[series["group"] == group]
        recall = pd.Timestamp(GROUPS[group].recall_date)
        ends = pd.to_datetime(d["month"]) + pd.offsets.MonthEnd(0)
        before = d[d["alarm"] & (ends < recall)]
        own = before[before["label"] == mode]["month"]
        after = d[d["alarm"] & (ends >= recall) & (d["label"] == mode)]["month"]
        first = own.min() if len(own) else None
        lead = None
        if first:
            lead = (recall - (pd.Timestamp(first) + pd.offsets.MonthEnd(0))).days
        rows.append(
            {
                "group": group,
                "recall_date": f"{recall:%Y-%m-%d}",
                "recall_mode": mode,
                "first_alarm_before_recall": first,
                "lead_days": lead,
                "first_alarm_after_recall": after.min() if len(after) else None,
                "other_modes_alarmed_before_recall": sorted(
                    before.loc[before["label"] != mode, "label"].unique()
                ),
                "median_labels_per_month": float(d.drop_duplicates("month")["labeled"].median()),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["codes", "run"])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    a = p.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.command == "codes":
        from ..labeling.split import read_reports

        cols = ["mdr_report_key", "group", "date_received", "product_problems"]
        code_counts(read_reports(a.data_dir, cols)).to_csv(
            OUT_DIR / "monthly_codes.csv", index=False
        )
        return 0
    summary = {"rule": {"baseline_months": BASELINE_MONTHS, "k": K, "h": H}}
    for source, counts in (
        ("llm", llm_counts()),
        ("codes", pd.read_csv(OUT_DIR / "monthly_codes.csv")),
    ):
        series = analyze(counts)
        series.round(5).to_csv(OUT_DIR / f"series_{source}.csv", index=False)
        summary[source] = recall_check(series)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
