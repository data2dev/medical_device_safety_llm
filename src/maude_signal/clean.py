"""Clean raw report rows into the analysis table.

Steps, in order (each step's row counts go to the quality report):

1. Follow-up versions. A narrative that a later follow-up repeats in full is dropped.
2. Redaction markers. FDA removes confidential text under FOIA exemptions and leaves
   markers such as "(b)(4)" (trade secrets) and "(b)(6)" (personal privacy), written in
   many spacings, cases and typos. They become one token per exemption, e.g.
   "[REDACTED_B4]" ("[REDACTED]" when the exemption number is lost),
   so tokenizers and LLMs see a consistent symbol, and each report keeps a count.
3. Dates. openFDA dates (YYYYMMDD) become real dates. Impossible values become null:
   unparseable, before 1980, after the report was received, or in the future.
4. Empty narratives. A report is dropped when neither the event description nor the
   manufacturer narrative has real content once markers and placeholders such as
   "NA" or "UNKNOWN" are removed.
5. Duplicates, from strictest to loosest:
   a. the same `mdr_report_key` (the same report served twice): keep the newest version;
   b. the same `report_number` under different keys: keep the newest version;
   c. the same event filed more than once (e.g. by the manufacturer and an importer, or
      a refiled report): same device group, product code, lot number, event date and
      identical cleaned event text. Keep the earliest received report and record how
      many reports it stands for in `n_duplicates`. The rule is deliberately strict (it
      needs a lot number and an event date), so it misses paraphrased duplicates rather
      than merging distinct events that share boilerplate text.
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

# Typed by hand, so markers come garbled: "(B)(4.", "(B)((4)", "(B)()6)", "(B)(60 2019",
# "(B)(64)", "(B)() 2019". A stray second digit is a typo (exemptions are one digit).
REDACTION = re.compile(
    r"\(\s*b\s*\)\s*\(+\s*[^\w\s]{0,2}\s*(?:(\d)\d?)?(?!\d)(?:\s*\))*", re.IGNORECASE
)
REDACTION_TOKEN = re.compile(r"\[REDACTED(?:_B\d)?\]")
PLACEHOLDERS = {
    "",
    "NA",
    "N/A",
    "NONE",
    "UNK",
    "UNKNOWN",
    "NI",
    "NOT APPLICABLE",
    "NO INFORMATION",
    "NOT PROVIDED",
    "REDACTED",
}
MIN_DATE = date(1980, 1, 1)


def drop_superseded(text: str | None) -> str:
    """Follow-up reports often repeat an earlier narrative and add to it. Raw text joins
    each version with a blank line; keep only versions not contained in another one."""
    parts = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    keep = [
        p
        for i, p in enumerate(parts)
        if not any(p in q for j, q in enumerate(parts) if j != i and len(q) > len(p))
    ]
    return "\n\n".join(keep)


def redact(text: str | None) -> tuple[str, int]:
    """Normalize FOIA redaction markers and whitespace. Returns (text, n_markers)."""
    if not text:
        return "", 0
    out, n = REDACTION.subn(
        lambda m: f"[REDACTED_B{m.group(1)}]" if m.group(1) else "[REDACTED]", text
    )
    out = re.sub(r"[ \t\r\f\v]+", " ", out)
    out = re.sub(r"\s*\n\s*", "\n", out).strip()
    return out, n


def has_content(text: str) -> bool:
    """False for text that is only markers, punctuation or a placeholder like 'NA'."""
    core = REDACTION_TOKEN.sub(" ", text)
    core = re.sub(r"[^A-Za-z0-9 ]+", " ", core)
    core = re.sub(r"\s+", " ", core).strip().upper()
    return core not in PLACEHOLDERS and sum(c.isalpha() for c in core) >= 3


def parse_dates(s: pd.Series) -> pd.Series:
    """'YYYYMMDD' strings -> datetime64; anything unparseable -> NaT."""
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")


def normalize_dates(df: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    today_ts = pd.Timestamp(today or date.today())
    lo = pd.Timestamp(MIN_DATE)
    df = df.copy()
    for col in ["date_received", "date_of_event", "date_report", "date_changed"]:
        d = parse_dates(df[col])
        df[col] = d.where((d >= lo) & (d <= today_ts))
    # An event cannot happen after FDA received the report about it.
    late = df["date_of_event"] > df["date_received"]
    df.loc[late, "date_of_event"] = pd.NaT
    return df


def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the three duplicate rules. Returns (deduped frame, rows removed per rule)."""
    removed = {}
    newest_first = df.sort_values(["date_changed", "date_received"], ascending=False)

    before = len(newest_first)
    out = newest_first.drop_duplicates("mdr_report_key", keep="first")
    removed["same_mdr_report_key"] = before - len(out)

    has_num = out["report_number"].notna()
    before = len(out)
    out = pd.concat([out[has_num].drop_duplicates("report_number", keep="first"), out[~has_num]])
    removed["same_report_number"] = before - len(out)

    keys = ["group", "product_code", "lot_number", "date_of_event", "event_text"]
    eligible = out["lot_number"].notna() & out["date_of_event"].notna() & (out["event_text"] != "")
    pool = out[eligible].sort_values(["date_received", "mdr_report_key"])
    size = pool.groupby(keys, dropna=False)["mdr_report_key"].transform("size")
    pool = pool.assign(n_duplicates=size)
    kept = pool.drop_duplicates(keys, keep="first")
    removed["same_event"] = len(pool) - len(kept)
    rest = out[~eligible].assign(n_duplicates=1)
    out = pd.concat([kept, rest]).sort_values(["group", "date_received", "mdr_report_key"])
    return out.reset_index(drop=True), removed


def clean(raw: pd.DataFrame, today: date | None = None) -> tuple[pd.DataFrame, dict]:
    """Raw rows (all groups) -> cleaned table plus per-step counts."""
    steps: dict = {"raw_rows": len(raw)}
    df = raw.copy()

    ev = df["event_text_raw"].map(drop_superseded).map(redact)
    mf = df["mfr_text_raw"].map(drop_superseded).map(redact)
    df["event_text"] = ev.str[0]
    df["mfr_text"] = mf.str[0]
    df["n_redactions"] = ev.str[1] + mf.str[1]

    df = normalize_dates(df, today)
    no_received = df["date_received"].isna()
    steps["dropped_bad_date_received"] = int(no_received.sum())
    df = df[~no_received]

    event_ok = df["event_text"].map(has_content)
    mfr_ok = df["mfr_text"].map(has_content)
    df.loc[~event_ok, "event_text"] = ""
    df.loc[~mfr_ok, "mfr_text"] = ""
    empty = ~(event_ok | mfr_ok)
    steps["empty_narrative_share"] = float(empty.mean()) if len(df) else 0.0
    steps["dropped_empty_narrative"] = int(empty.sum())
    df = df[~empty]

    df, removed = dedup(df)
    steps["dropped_duplicates"] = removed
    steps["clean_rows"] = len(df)

    df["narrative"] = (df["event_text"] + "\n\n" + df["mfr_text"]).str.strip()
    df["month"] = df["date_received"].dt.to_period("M").dt.to_timestamp()
    df = df.drop(columns=["event_text_raw", "mfr_text_raw"])
    return df, steps
