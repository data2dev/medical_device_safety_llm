"""Trend page (Phase 5): monthly share of each failure mode, alarms and the recall date."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

from maude_signal.devices import GROUPS
from maude_signal.labeling.scheme import BY_ID, CLASS_IDS
from maude_signal.trends.signals import BASELINE_MONTHS, SOURCES, H

API = os.environ.get("MAUDE_API_URL", "http://localhost:8000")
dark = st.context.theme.type == "dark"
LINE, MUTED, ALARM = (
    ("#338ced", "#9c9c9c", "#e76624") if dark else ("#257de0", "#666666", "#c2410c")
)


@st.cache_data(ttl=300, show_spinner=False)
def load(group: str, source: str) -> dict:
    r = requests.get(f"{API}/trends/{group}", params={"source": source}, timeout=30)
    r.raise_for_status()
    return r.json()


def chart(d: pd.DataFrame, recall: str, height: int, detail: bool) -> alt.Chart:
    x = alt.X("month:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False))
    top = max(0.05, float(d["high" if detail else "share"].max()) * 1.1)
    y = alt.Y(
        "share:Q",
        title="Share of the month's reports" if detail else None,
        scale=alt.Scale(domain=[0, top]),
        axis=alt.Axis(format="%", tickCount=4 if detail else 2),
    )
    tip = [
        alt.Tooltip("month:T", title="Month", format="%B %Y"),
        alt.Tooltip("share:Q", title="Share", format=".1%"),
        alt.Tooltip("low:Q", title="95% interval, low", format=".1%"),
        alt.Tooltip("high:Q", title="95% interval, high", format=".1%"),
        alt.Tooltip("n:Q", title="Reports in this failure mode", format=","),
        alt.Tooltip("labeled:Q", title="Labeled reports that month", format=","),
    ]
    base = alt.Chart(d)
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["month"], empty=False)
    rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp(recall)], "text": ["Recall"]}))
    layers = [
        rule.mark_rule(strokeDash=[4, 4], color=MUTED).encode(x="date:T"),
        base.mark_line(color=LINE, strokeWidth=2).encode(x=x, y=y),
        base.transform_filter("datum.alarm")
        .mark_point(shape="triangle-up", filled=True, size=90, color=ALARM, opacity=1)
        .encode(x=x, y=y, tooltip=tip),
        base.mark_point(size=80, filled=True, color=LINE)
        .encode(x=x, y=y, tooltip=tip, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        .add_params(hover),
    ]
    if detail:
        band = base.mark_area(color=LINE, opacity=0.18).encode(x=x, y="low:Q", y2="high:Q")
        name = rule.mark_text(align="left", dx=5, dy=8, color=MUTED).encode(
            x="date:T", y=alt.value(0), text="text:N"
        )
        layers = [band, *layers, name]
    return alt.layer(*layers).properties(height=height)


st.title("Failure-mode trends")
st.caption(
    "Monthly share of reports in each failure mode, with the Class I recall date. Research "
    "prototype, not for clinical, regulatory or safety decisions. Shares describe what was "
    "reported, not how often devices fail."
)

left, right = st.columns(2)
group = left.selectbox("Device", list(GROUPS), format_func=lambda g: GROUPS[g].name)
source = right.selectbox("Labels from", list(SOURCES), format_func=SOURCES.get)

try:
    data = load(group, source)
except requests.RequestException:
    st.error(f"No trend data from the backend at {API}. Start it with `make api`.")
    st.stop()

df = pd.DataFrame(data["series"])
df["month"] = pd.to_datetime(df["month"])
check = data["recall"]
mode_name = BY_ID[check["recall_mode"]].name
if check["first_alarm_before_recall"]:
    found = pd.Timestamp(check["first_alarm_before_recall"])
    st.info(
        f"**{mode_name}**, the failure mode behind the {check['recall_date']} recall, first "
        f"raised an alarm in {found:%B %Y}, {check['lead_days']} days before the recall."
    )
else:
    st.info(
        f"**{mode_name}**, the failure mode behind the {check['recall_date']} recall, did not "
        "raise an alarm before the recall."
    )
if group == "minimed600":  # results/trends/minimed_sensitivity.json
    st.caption(
        "These labels use today's report texts, which include findings added later. On the "
        "text the FDA had at the end of each month, the alarm comes in August 2019, 82 days "
        "before the recall."
        if source == "llm"
        else "Reporters changed their codes in July 2018, inside the baseline year, which hides "
        "a later rise. With a baseline that starts after the change, the codes do raise an "
        "alarm in July or August 2019."
    )
others = [BY_ID[m].name for m in check["other_modes_alarmed_before_recall"]]
if others:
    st.caption("Other failure modes that raised an alarm before the recall: " + ", ".join(others))
if source == "llm" and data["sample"]["done"] < data["sample"]["total"]:
    s = data["sample"]
    st.warning(
        f"Preliminary: {s['done']:,} of {s['total']:,} sampled reports are labeled, so shares "
        "and alarms can still change."
    )

mode = st.selectbox(
    "Failure mode",
    list(CLASS_IDS),
    index=CLASS_IDS.index(check["recall_mode"]),
    format_func=lambda c: BY_ID[c].name,
    key=f"mode_{group}",
)
one = df[df["label"] == mode]
st.altair_chart(chart(one, check["recall_date"], 320, detail=True), width="stretch")
st.caption(
    "Band: 95% interval. Triangle: alarm. Dashed line: recall. "
    f"The alarm is a CUSUM (limit {H:g}) against the first {BASELINE_MONTHS} months."
)
with st.expander("Table"):
    st.dataframe(
        one[["month", "n", "labeled", "share", "low", "high", "cusum", "alarm"]],
        hide_index=True,
        column_config={
            "month": st.column_config.DateColumn("Month", format="MMM YYYY"),
            "n": "Reports in mode",
            "labeled": "Labeled reports",
            **{
                k: st.column_config.NumberColumn(name, format="percent")
                for k, name in (("share", "Share"), ("low", "Low"), ("high", "High"))
            },
            "cusum": st.column_config.NumberColumn("CUSUM", format="%.1f"),
            "alarm": "Alarm",
        },
    )

st.subheader("All failure modes")
st.caption("Each chart has its own scale.")
for i in range(0, len(CLASS_IDS), 3):
    for col, c in zip(st.columns(3), CLASS_IDS[i : i + 3], strict=False):
        col.markdown(f"**{BY_ID[c].name}**")
        small = chart(df[df["label"] == c], check["recall_date"], 130, detail=False)
        col.altair_chart(small, width="stretch")
