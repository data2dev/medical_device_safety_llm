"""Does the MiniMed early warning survive two problems in the data?

    python -m maude_signal.trends.sensitivity    # needs only the repo

1. Reporters changed their problem codes in July 2018, inside the baseline year. That raises
   the month-to-month spread the rule divides by, so it can hide a later rise.
2. The LLM read today's narratives, which include follow-ups filed after the month they are
   counted in. `trends.asof` cuts each text at the end of its month.

The rule (`signals.cusum`) and its k and h are unchanged. The headline stays the rule as
fixed in advance; everything here was chosen after seeing the results. Baselines that start
in July 2018 are run at every length from 6 to 12 months, so no single one is picked.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from ..devices import GROUPS
from .asof import ASOF_DIR, ASOF_SAMPLE_PATH, GROUP, MONTHS
from .label import LABELS_PATH
from .sample import SAMPLE_PATH
from .signals import BASELINE_MONTHS, OUT_DIR, RECALL_MODE, cusum

CODE_CHANGE = "2018-07"
MODE = RECALL_MODE[GROUP]


def first_alarm(counts: pd.DataFrame, start: str = MONTHS[0], baseline: int = BASELINE_MONTHS):
    """Rule applied to `counts` (month, n, labeled) from `start`, before the recall."""
    d = counts[counts["month"].between(start, MONTHS[1])].sort_values("month")
    _, stat, alarm = cusum(d["n"].to_numpy(float), d["labeled"].to_numpy(float), baseline)
    hits = d["month"][alarm].tolist()
    first = hits[0] if hits else None
    lead = None
    if first:
        end = pd.Timestamp(first) + pd.offsets.MonthEnd(0)
        lead = (pd.Timestamp(GROUPS[GROUP].recall_date) - end).days
    return {"first_alarm": first, "lead_days": lead, "max_cusum": round(float(stat.max()), 2)}


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["label"] != ""]
    g = df["label"].eq(MODE).groupby(df["month"]).agg(["sum", "size"]).reset_index()
    return g.set_axis(["month", "n", "labeled"], axis=1)


def sources() -> dict[str, pd.DataFrame]:
    """Report-level LLM labels: on today's text, and on the text at the month's end."""
    first = pd.read_csv(LABELS_PATH, keep_default_na=False)[["text_id", "label"]]
    later = pd.read_csv(ASOF_DIR / "labels.csv", keep_default_na=False)[["text_id", "label"]]
    sample = pd.read_parquet(SAMPLE_PATH, columns=["mdr_report_key", "group", "month", "text_id"])
    sample = sample[(sample["group"] == GROUP) & sample["month"].between(*MONTHS)]
    asof = pd.read_parquet(ASOF_SAMPLE_PATH).drop(columns="text")
    kept, changed = asof[~asof["changed"]], asof[asof["changed"]]
    events = asof[["mdr_report_key", "event_type"]]
    return {
        "llm": sample.merge(first, on="text_id").merge(events, on="mdr_report_key"),
        "llm_asof": pd.concat(
            [kept.merge(first, on="text_id"), changed.merge(later, on="text_id")]
        ),
    }


def main() -> int:
    codes = pd.read_csv(OUT_DIR / "monthly_codes.csv")
    codes = codes[(codes["group"] == GROUP) & (codes["label"] == MODE)]
    reports = sources()
    counts = {"codes": codes[["month", "n", "labeled"]]}
    counts |= {k: monthly(v) for k, v in reports.items()}
    out = {"recall_date": str(GROUPS[GROUP].recall_date), "failure_mode": MODE}
    out["fixed_rule"] = {k: first_alarm(c) for k, c in counts.items()}
    out["baseline_from_2018_07"] = {
        k: {f"{b}_months": first_alarm(c, CODE_CHANGE, b) for b in range(6, 13)}
        for k, c in counts.items()
    }
    out["malfunction_reports_only"] = {
        k: first_alarm(monthly(v[v["event_type"] == "Malfunction"])) for k, v in reports.items()
    }
    table = pd.concat(
        {
            k: (c.set_index("month")["n"] / c.set_index("month")["labeled"])
            for k, c in counts.items()
        },
        axis=1,
    ).loc[MONTHS[0] : MONTHS[1]]
    table.round(4).to_csv(OUT_DIR / "minimed_sensitivity.csv")
    (OUT_DIR / "minimed_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    print(table.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
