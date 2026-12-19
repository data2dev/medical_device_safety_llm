"""Hand-labeling app for the gold set (runs locally, free).

    pip install -e ".[label]"
    streamlit run apps/label_app.py

Pick your name and a task in the sidebar, read the narrative, choose a class, save.
Every save writes `labels/annotations/<name>_<task>.csv` straight away, so you can stop
and come back at any time. Reporter problem codes and weak labels are never shown.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from maude_signal.labeling.annotations import (
    MIN_RELABEL_DAYS,
    TASKS,
    days_since,
    load,
    path_for,
    queue,
    save_one,
)
from maude_signal.labeling.sample import LABELS_DIR
from maude_signal.labeling.scheme import BY_ID, CLASS_IDS, CLASSES

st.set_page_config(page_title="Gold-set labeling", layout="wide")


@st.cache_data
def read_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    shown = pd.read_csv(LABELS_DIR / "gold_sample.csv", dtype=str, keep_default_na=False)
    meta = pd.read_csv(LABELS_DIR / "gold_sample_meta.csv", dtype={"mdr_report_key": str})
    return shown.set_index("mdr_report_key"), meta


def fmt(cid: str) -> str:
    return "(none)" if not cid else f"{BY_ID[cid].name}  [{cid}]"


shown, meta = read_sample()

with st.sidebar:
    st.header("Labeling")
    annotator = st.text_input("Your name", value="amit")
    task = st.radio(
        "Task",
        list(TASKS),
        format_func={
            "gold": "gold: all reports",
            "relabel": "relabel: 50 reports, a week later",
            "second": "second: 100 reports, second annotator",
        }.get,
    )
    path = path_for(annotator, task)
    done = load(path)
    keys = queue(meta, task)
    labeled = set(done["mdr_report_key"])
    st.progress(
        len(labeled & set(keys)) / len(keys), text=f"{len(labeled & set(keys))} / {len(keys)}"
    )
    st.caption(f"Saving to `{path.relative_to(LABELS_DIR.parent)}`")
    only_open = st.checkbox("Skip reports I already labeled", value=True)
    with st.expander("Class definitions", expanded=False):
        for c in CLASSES:
            st.markdown(f"**{c.name}** `{c.id}`: {c.definition}")
    st.caption("Full rules and examples: labels/LABELING_GUIDE.md")

todo = [k for k in keys if k not in labeled] if only_open else keys
if not todo:
    st.success("Every report in this task is labeled. Untick 'Skip' to review or change labels.")
    st.stop()

pos = st.session_state.get(f"pos_{task}", 0) % len(todo)
key = todo[pos]
r = shown.loc[key]

nav = st.columns([1, 1, 6])
if nav[0].button("◀ Previous"):
    st.session_state[f"pos_{task}"] = (pos - 1) % len(todo)
    st.rerun()
if nav[1].button("Next ▶"):
    st.session_state[f"pos_{task}"] = (pos + 1) % len(todo)
    st.rerun()

st.subheader(f"Item {r['item']}  ·  report {key}")
st.caption(
    f"{r['group']} · {r['product_code']} · {r['brand_name']} {r['model_number']} · "
    f"event type: {r['event_type'] or 'n/a'} · received {r['date_received']}"
)

if task == "relabel":
    days = days_since(load(path_for(annotator, "gold")), key)
    if days is not None and days < MIN_RELABEL_DAYS:
        st.warning(
            f"You labeled this report {days:.1f} days ago. Relabeling works best after "
            f"{MIN_RELABEL_DAYS} days or more, so you label it fresh."
        )

left, right = st.columns([3, 2])
with left:
    st.markdown("**Event description**")
    st.text(r["event_text"] or "(empty)")
    st.markdown("**Manufacturer narrative**")
    st.text(r["mfr_text"] or "(empty)")

prev = done[done["mdr_report_key"] == key]
p_label = prev["label"].iloc[0] if len(prev) else None
p_sec = prev["secondary_label"].iloc[0] if len(prev) else ""

with right, st.form(f"form_{task}_{key}", clear_on_submit=True):
    label = st.radio(
        "Primary failure mode (the first device failure in the chain)",
        CLASS_IDS,
        index=CLASS_IDS.index(p_label) if p_label else None,
        format_func=fmt,
    )
    secondary = st.selectbox(
        "Secondary (optional, a second independent problem)",
        [""] + list(CLASS_IDS),
        index=([""] + list(CLASS_IDS)).index(p_sec),
        format_func=fmt,
    )
    unsure = st.checkbox("Unsure", value=bool(len(prev) and prev["unsure"].iloc[0]))
    note = st.text_input("Note (optional)", value=prev["note"].iloc[0] if len(prev) else "")
    if st.form_submit_button("Save and next", type="primary"):
        if not label:
            st.error("Pick a primary class first.")
        else:
            save_one(path, key, label, secondary, unsure, note, now=datetime.now(timezone.utc))
            if not only_open:
                st.session_state[f"pos_{task}"] = pos + 1
            st.rerun()
