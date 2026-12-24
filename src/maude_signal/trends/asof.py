"""Rebuild each sampled MiniMed report as it stood at the end of its own month.

    python -m maude_signal.trends.asof        # openFDA, no key needed; about 30 requests

openFDA serves a report with every later follow-up merged in. Many MiniMed follow-ups hold
the manufacturer's inspection findings ("missing retainer ring") and reached the FDA months
or years later, some after the recall. A monitor running in July 2019 could not have read
them, so the trend test on today's text cannot say when an alarm would have been raised.

openFDA does not date the text blocks, but it gives the dates the FDA received each
follow-up (`suppl_dates_fda_received`), and blocks sent together have neighbouring
`mdr_text_key`s that grow over time. So the blocks, in key order, are split into
submissions; the first is the initial report and the rest pair up with the follow-up dates.
A block counts from its submission's date. This favours an early alarm: public release came
later than FDA receipt. The problem codes carry no dates at all, so they cannot be rebuilt.

`sample.parquet` has the same columns as the trend sample, with `text` cut at the month's
end, plus `changed` (the text differs from the one labeled first) and `matched` (as many
submissions as dates). Only changed texts need a new label (`trends.label --asof`).
"""

from __future__ import annotations

import hashlib
import sys
from itertools import pairwise

import pandas as pd

from ..clean import drop_superseded, has_content, redact
from ..eval.data import report_text
from ..extract import EVENT_TEXT, MFR_TEXT
from ..openfda import OpenFDA
from .sample import SAMPLE_PATH, TREND_DIR

ASOF_DIR = TREND_DIR / "asof"
ASOF_SAMPLE_PATH = ASOF_DIR / "sample.parquet"
GROUP = "minimed600"
MONTHS = ("2017-12", "2019-10")  # the full months before the recall
MAX_KEY_GAP = 100  # text keys closer than this were filed together
CHUNK = 80


def submissions(rec: dict) -> tuple[list[tuple[pd.Timestamp, list[dict]]], bool]:
    """([(date received, text blocks)], matched) for one openFDA record, oldest first."""
    blocks = sorted(rec.get("mdr_text") or [], key=lambda t: int(t["mdr_text_key"]))
    if not blocks:
        return [], True
    groups = [[blocks[0]]]
    for a, b in pairwise(blocks):
        if int(b["mdr_text_key"]) - int(a["mdr_text_key"]) > MAX_KEY_GAP:
            groups.append([])
        groups[-1].append(b)
    later = [d for d in (rec.get("suppl_dates_fda_received") or "").split(";") if d.strip()]
    dates = [pd.Timestamp(rec["date_received"])]
    dates += sorted(pd.to_datetime(later, format="%m/%d/%Y"))
    matched = len(dates) == len(groups)
    # More submissions than dates: the extra ones take the last date we have.
    return [(dates[min(i, len(dates) - 1)], g) for i, g in enumerate(groups)], matched


def text_asof(rec: dict, cutoff: pd.Timestamp) -> str:
    """The cleaned narrative, using only what the FDA had received by `cutoff`."""
    known = [t for date, g in submissions(rec)[0] if date <= cutoff for t in g]
    parts = []
    for kind in (EVENT_TEXT, MFR_TEXT):
        texts = [(t.get("text") or "").strip() for t in known if t.get("text_type_code") == kind]
        text, _ = redact(drop_superseded("\n\n".join(dict.fromkeys(filter(None, texts)))))
        parts.append(text if has_content(text) else "")
    return report_text(*parts)


def fetch(keys: list[str], client: OpenFDA) -> dict[str, dict]:
    out = {}
    for i in range(0, len(keys), CHUNK):
        search = f"mdr_report_key:({' OR '.join(keys[i : i + CHUNK])})"
        for rec in client.get("device/event", search=search, limit=CHUNK).get("results", []):
            out[str(rec["mdr_report_key"])] = rec
    return out


def build(sample: pd.DataFrame, records: dict[str, dict]) -> pd.DataFrame:
    df = sample[sample["mdr_report_key"].isin(records)].copy()
    ends = pd.to_datetime(df["month"]) + pd.offsets.MonthEnd(0)
    recs = [records[k] for k in df["mdr_report_key"]]
    df["text"] = [text_asof(r, end) for r, end in zip(recs, ends, strict=True)]
    new_id = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in df["text"]]
    df["changed"] = df["text_id"] != new_id
    df["text_id"] = new_id
    df["matched"] = [submissions(r)[1] for r in recs]
    return df.reset_index(drop=True)


def main() -> int:
    sample = pd.read_parquet(SAMPLE_PATH)
    sample = sample[(sample["group"] == GROUP) & sample["month"].between(*MONTHS)]
    records = fetch(sample["mdr_report_key"].tolist(), OpenFDA())
    df = build(sample, records)
    ASOF_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ASOF_SAMPLE_PATH, index=False, compression="zstd", compression_level=19)
    print(
        f"{len(df):,} of {len(sample):,} reports; {df['changed'].mean():.0%} had text added "
        f"after their month; {(~df['matched']).sum()} with unmatched dates; "
        f"{(df['text'] == '').sum()} empty -> {ASOF_SAMPLE_PATH}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
