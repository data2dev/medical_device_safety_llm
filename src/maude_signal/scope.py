"""Phase 0 scoping: find device types (FDA product codes) that have a Class I
recall in openFDA plus enough adverse-event reports before and after it.

Recall class lives in device/enforcement (`classification`), product codes in
device/recall (`product_code`); the two join on enforcement `event_id` ==
recall `res_event_number`. Report counts come from device/event.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from .openfda import OpenFDA, date_range, parse_fda_date, window


@dataclass
class RecallEvent:
    event_id: str
    initiated: date
    firm: str = ""
    reason: str = ""
    product_codes: set[str] = field(default_factory=set)
    device_names: set[str] = field(default_factory=set)


@dataclass
class Candidate:
    product_code: str
    device_name: str
    event: RecallEvent
    class1_events_for_code: int
    reports_before: int = 0
    reports_after: int = 0

    @property
    def min_side(self) -> int:
        return min(self.reports_before, self.reports_after)


def class1_events(enforcement_rows: list[dict]) -> dict[str, RecallEvent]:
    """Collapse Class I enforcement rows (one per product) into recall events.
    The event start is the earliest recall_initiation_date seen."""
    events: dict[str, RecallEvent] = {}
    for r in enforcement_rows:
        if r.get("classification") != "Class I" or not r.get("event_id"):
            continue
        raw = r.get("recall_initiation_date")
        if not raw:
            continue
        d = parse_fda_date(raw)
        ev = events.get(r["event_id"])
        if ev is None:
            events[r["event_id"]] = RecallEvent(
                event_id=r["event_id"],
                initiated=d,
                firm=r.get("recalling_firm", ""),
                reason=(r.get("reason_for_recall") or "")[:200],
            )
        elif d < ev.initiated:
            ev.initiated = d
    return events


def attach_product_codes(events: dict[str, RecallEvent], recall_rows: list[dict]) -> None:
    """Fill product codes and device names from device/recall rows."""
    for r in recall_rows:
        ev = events.get(str(r.get("res_event_number", "")))
        if ev is None:
            continue
        code = (r.get("product_code") or "").strip().strip("-").upper()
        if code:  # older records pad codes, e.g. "IZL--"
            ev.product_codes.add(code)
        name = (r.get("openfda") or {}).get("device_name")
        if name:
            ev.device_names.add(name)


def candidates(
    events: dict[str, RecallEvent], report_totals: dict[str, int], min_total: int
) -> list[Candidate]:
    """One candidate per (product code, Class I event), for codes with at least
    `min_total` reports overall. Biggest-volume codes first."""
    by_code: dict[str, list[RecallEvent]] = defaultdict(list)
    for ev in events.values():
        for code in ev.product_codes:
            by_code[code].append(ev)
    out = []
    for code, evs in by_code.items():
        if report_totals.get(code, 0) < min_total:
            continue
        for ev in evs:
            name = sorted(ev.device_names)[0] if ev.device_names else ""
            out.append(Candidate(code, name, ev, len(evs)))
    out.sort(key=lambda c: (-report_totals.get(c.product_code, 0), c.event.initiated))
    return out


def count_reports(api: OpenFDA, cand: Candidate, years: int) -> None:
    before, after = window(cand.event.initiated, years)
    code = f'device.device_report_product_code.exact:"{cand.product_code}"'
    cand.reports_before = api.total(
        "device/event", f"{code} AND date_received:{date_range(*before)}"
    )
    cand.reports_after = api.total("device/event", f"{code} AND date_received:{date_range(*after)}")


def rank(cands: list[Candidate], min_each_side: int) -> list[Candidate]:
    """Keep candidates with enough reports on both sides; best-balanced first."""
    keep = [c for c in cands if c.min_side >= min_each_side]
    return sorted(keep, key=lambda c: -c.min_side)


def to_markdown(cands: list[Candidate], years: int) -> str:
    head = (
        f"| Product code | Device name | Class I event | Initiated | Firm | "
        f"Reports {years}y before | Reports {years}y after | Class I events on code |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    rows = [
        f"| {c.product_code} | {c.device_name} | {c.event.event_id} | {c.event.initiated} | "
        f"{c.event.firm} | {c.reports_before:,} | {c.reports_after:,} | "
        f"{c.class1_events_for_code} |"
        for c in cands
    ]
    return head + "\n".join(rows) + "\n"
