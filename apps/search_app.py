"""Similar-event search app (Phase 5). Talks to the FastAPI backend.

make api          # terminal 1
make search-app   # terminal 2
"""

from __future__ import annotations

import os

import requests
import streamlit as st

from maude_signal.devices import GROUPS
from maude_signal.labeling.scheme import BY_ID

API = os.environ.get("MAUDE_API_URL", "http://localhost:8000")
EXAMPLES = {
    "minimed600": "Reservoir would not lock in place because the retainer ring was broken",
    "bsc_pacemaker": "Pacemaker went into Safety Mode and had to be replaced",
    "abbott_scs": "Patient could not turn off MRI mode and lost pain relief",
}

st.set_page_config(page_title="Similar device events", layout="wide")


def call(path: str, body: dict) -> dict | None:
    try:
        r = requests.post(f"{API}{path}", json=body, timeout=180)
    except requests.RequestException:
        st.error(f"The backend at {API} is not running. Start it with `make api`.")
        return None
    if r.status_code != 200:
        detail = r.json().get("detail", r.text) if "json" in r.headers["content-type"] else r.text
        st.warning(detail if isinstance(detail, str) else "Check the search fields.")
        return None
    return r.json()


def show_answer(a: dict) -> None:
    if not a["found"]:
        st.info(a["message"])
    for s in a["statements"]:
        st.markdown(f"**{s['text']}**")
        for c in s["citations"]:
            st.markdown(f"> “{c['quote']}”  \n> [Report {c['mdr_report_key']}]({c['url']})")
    if a["missing"]:
        st.caption(f"Not covered by these reports: {a['missing']}")
    if a["found"]:
        st.caption(
            "Written by an LLM from the reports below. Each quote was checked against its "
            "report; read the quote to judge whether it supports the sentence."
        )


def show_hit(n: int, h: dict) -> None:
    with st.container(border=True):
        st.markdown(
            f"**{n}. [Report {h['mdr_report_key']}]({h['url']})** · {h['brand_name'] or 'Device'} "
            f"{h['model_number']} · {h['event_type'] or 'Type not given'} · "
            f"received {h['date_received']} · similarity {h['score']:.2f}"
        )
        text = h["text"]
        st.text(text[:500] + ("…" if len(text) > 500 else ""))
        notes = []
        if h["problem_code_label"]:
            notes.append(f"Reporter's problem code: {BY_ID[h['problem_code_label']].name}")
        if h["same_text_reports"] > 1:
            notes.append(f"{h['same_text_reports']:,} reports have this exact text")
        if notes:
            st.caption(" · ".join(notes))
        if len(text) > 500:
            with st.expander("Full narrative"):
                st.text(text)


st.title("Find similar device events")
st.caption(
    "Searches FDA adverse-event reports (openFDA, public domain) for three device types. "
    "Research prototype, not for clinical, regulatory or safety decisions. A report does not "
    "show that a device caused an event, and result counts are not failure rates."
)

with st.sidebar:
    st.header("Filters")
    group = st.selectbox(
        "Device", [None, *GROUPS], format_func=lambda g: GROUPS[g].name if g else "All devices"
    )
    family = st.checkbox("Only the recalled device family")
    event_type = st.selectbox(
        "Event type", [None, "Malfunction", "Injury", "Death"], format_func=lambda x: x or "Any"
    )
    lo = min(g.start for g in GROUPS.values())
    hi = max(g.end for g in GROUPS.values())
    date_from = st.date_input("Received from", value=lo, min_value=lo, max_value=hi)
    date_to = st.date_input("Received to", value=hi, min_value=lo, max_value=hi)
    contains = st.text_input("Must contain", help="An exact phrase, such as an error code")
    k = st.slider("Results", 5, 50, 10)

mode = st.radio("Mode", ["Find similar events", "Ask a question"], horizontal=True)
asking = mode == "Ask a question"
with st.form("search"):
    query = st.text_area(
        "Question" if asking else "Describe the event",
        placeholder="Why did pacemakers enter Safety Mode?"
        if asking
        else EXAMPLES.get(group, EXAMPLES["minimed600"]),
        height=90,
    )
    go = st.form_submit_button("Ask" if asking else "Search", type="primary")

if go and len(query.strip()) < 3:
    st.warning("Type a description or a question first.")
elif go:
    body = {
        "query": query.strip(),
        "group": group,
        "recall_family": family,
        "event_type": event_type,
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "contains": contains or None,
        "k": min(k, 8) if asking else k,
    }
    with st.spinner("Reading reports…" if asking else "Searching…"):
        out = call("/ask" if asking else "/search", body)
    if out:
        if asking:
            show_answer(out["answer"])
            st.subheader("Retrieved reports")
        if not out["hits"]:
            st.info("No reports match these filters.")
        for n, h in enumerate(out["hits"], 1):
            show_hit(n, h)
