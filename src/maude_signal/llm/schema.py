"""The structured output every LLM method must return, validated with pydantic.

One request classifies a batch of reports, so a response is
`{"results": [{"id", "label", "evidence", "confidence"}, ...]}`. Each item is checked on
its own: a bad item makes only that report invalid. A report with no valid item (missing,
wrong label, unparseable JSON) counts as an invalid output, and the eval module scores it
as wrong. No repair pass is made, so the invalid share is what the model really returned.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..labeling.scheme import CLASS_IDS

Label = Literal[CLASS_IDS]  # type: ignore[valid-type]


class ReportPrediction(BaseModel):
    id: str
    label: Label
    evidence: str = Field(default="", max_length=600)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("id", mode="before")
    @classmethod
    def _id_str(cls, v):
        return str(v).strip()

    @field_validator("label", mode="before")
    @classmethod
    def _label_clean(cls, v):
        return str(v).strip() if v is not None else v


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _load_json(content: str):
    text = _FENCE.sub("", content or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Some models wrap the object in prose; take the outermost {...}.
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def parse_batch(content: str, ids: list[str], require_confidence: bool = True) -> dict[str, dict]:
    """Map each expected id to `{"pred": ReportPrediction | None, "error": str}`.

    Scoring on the gold set requires every field. `require_confidence=False` accepts an
    item that only left out its confidence and sets it to 0."""
    out: dict[str, dict] = {i: {"pred": None, "error": "missing from response"} for i in ids}
    try:
        data = _load_json(content)
    except (json.JSONDecodeError, TypeError) as e:
        for i in ids:
            out[i]["error"] = f"unparseable JSON: {e}"[:200]
        return out
    items = data.get("results") if isinstance(data, dict) else data
    if isinstance(data, dict) and items is None and len(ids) == 1 and "label" in data:
        items = [{"id": ids[0], **data}]
    if not isinstance(items, list):
        for i in ids:
            out[i]["error"] = "no results list"
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id", "")).strip()
        if rid not in out or out[rid]["pred"] is not None:
            continue
        if not require_confidence and item.get("confidence") is None:
            item = {**item, "confidence": 0.0}
        try:
            out[rid] = {"pred": ReportPrediction.model_validate(item), "error": ""}
        except ValidationError as e:
            first = e.errors()[0]
            out[rid]["error"] = f"invalid {'.'.join(map(str, first['loc']))}: {first['msg']}"[:200]
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def evidence_in_text(evidence: str, text: str) -> bool:
    """True if the quote appears in the report (ignoring case, spacing, punctuation)."""
    e = _norm(evidence)
    return bool(e) and e in _norm(text)
