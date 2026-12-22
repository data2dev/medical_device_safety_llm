"""Q&A over retrieved reports: every statement must cite a report and quote it.

The model sees numbered reports and returns statements with (report number, quote) pairs.
Nothing is shown on trust. `check_answer` keeps a citation only if the report was really
retrieved and the quote really appears in it, and drops a statement left with no valid
citation. If no statement survives, or the model says the reports do not answer the
question, the answer is `NOT_FOUND`.

What this does not prove: that the statement follows from its quote. The quote is shown
beside the statement so a reader can judge that.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel, Field, ValidationError

from ..llm.client import ChatClient
from ..llm.prompts import GROUP_DEVICE, _read, clip
from ..llm.schema import _load_json, _norm, evidence_in_text

QA_PROMPT_VERSION = "v1"
NOT_FOUND = "Not found in retrieved reports."
MAX_CONTEXT_CHARS = 2500  # per report
MIN_QUOTE_WORDS = 3


class Evidence(BaseModel):
    report: int
    quote: str


class Statement(BaseModel):
    text: str = Field(min_length=1)
    evidence: list[Evidence] = Field(default_factory=list)


class RawAnswer(BaseModel):
    found: bool
    statements: list[Statement] = Field(default_factory=list)
    missing: str | None = ""


@dataclass
class Citation:
    mdr_report_key: str
    quote: str
    url: str = ""


@dataclass
class CitedStatement:
    text: str
    citations: list[Citation]


@dataclass
class Answer:
    question: str
    found: bool
    statements: list[CitedStatement] = field(default_factory=list)
    message: str = ""  # NOT_FOUND, or "" when there is an answer
    missing: str = ""  # what the reports do not cover, in the model's words
    dropped_statements: int = 0
    dropped_citations: int = 0
    error: str = ""  # set when the model's output could not be read
    model: str = ""
    cached: bool = False

    def dict(self) -> dict:
        return asdict(self)


def build_messages(
    question: str, reports: list[dict], version: str = QA_PROMPT_VERSION
) -> list[dict]:
    """`reports`: dicts with mdr_report_key, group, date_received, brand_name and text."""
    blocks = []
    for n, r in enumerate(reports, 1):
        device = GROUP_DEVICE.get(r["group"], "medical device")
        brand = f", {r['brand_name']}" if r.get("brand_name") else ""
        blocks.append(
            f"### Report {n}\nDevice: {device}{brand}; received {r['date_received']}\n"
            f"Text: {clip(r['text'], MAX_CONTEXT_CHARS)}"
        )
    user = f"Question: {' '.join(question.split())}\n\n" + "\n\n".join(blocks)
    return [
        {"role": "system", "content": _read(f"qa_{version}.md").strip()},
        {"role": "user", "content": user},
    ]


def check_answer(question: str, content: str, reports: list[dict]) -> Answer:
    """Parse the model's JSON and keep only statements backed by a real quote."""
    try:
        raw = RawAnswer.model_validate(_load_json(content))
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        return Answer(
            question, False, message=NOT_FOUND, error=f"unreadable model output: {e}"[:300]
        )
    if not raw.found:
        return Answer(
            question, False, message=NOT_FOUND, missing=_name_reports(raw.missing or "", reports)
        )
    kept, bad_statements, bad_citations = [], 0, 0
    for s in raw.statements:
        cites = []
        for ev in s.evidence:
            r = reports[ev.report - 1] if 1 <= ev.report <= len(reports) else None
            long_enough = len(_norm(ev.quote).split()) >= MIN_QUOTE_WORDS
            if r is None or not long_enough or not evidence_in_text(ev.quote, r["text"]):
                bad_citations += 1
                continue
            cites.append(Citation(r["mdr_report_key"], ev.quote.strip(), r.get("url", "")))
        if cites:
            kept.append(CitedStatement(_name_reports(s.text.strip(), reports), cites))
        else:
            bad_statements += 1
    return Answer(
        question,
        found=bool(kept),
        statements=kept,
        message="" if kept else NOT_FOUND,
        missing=_name_reports(raw.missing or "", reports),
        dropped_statements=bad_statements,
        dropped_citations=bad_citations,
    )


def _name_reports(text: str, reports: list[dict]) -> str:
    """Replace the prompt's "Report 2" / "reports 2 and 5" with real report numbers."""

    def number(m: re.Match) -> str:
        n = int(m.group())
        return reports[n - 1]["mdr_report_key"] if 1 <= n <= len(reports) else m.group()

    listed = r"\breports?\s+\d{1,2}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)\d{1,2})*\b"
    return re.sub(listed, lambda m: re.sub(r"\d+", number, m.group()), text, flags=re.IGNORECASE)


def ask(question: str, reports: list[dict], client: ChatClient) -> Answer:
    if not reports:
        return Answer(question, False, message=NOT_FOUND)
    rec = client.complete(
        build_messages(question, reports),
        meta={"method": "qa", "prompt_version": QA_PROMPT_VERSION},
    )
    a = check_answer(question, rec["content"], reports)
    a.model, a.cached = rec["model"], rec["cached"]
    return a
