"""Rank device product codes for the Phase 0 scope note.

Usage: python scripts/scope_devices.py --out scope_report.md
"""

from __future__ import annotations

import argparse
import json
from datetime import date

from maude_signal.openfda import OpenFDA, date_range
from maude_signal.scope import (
    attach_product_codes,
    candidates,
    class1_events,
    count_reports,
    rank,
    to_markdown,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recall-start", default="2014-01-01")
    p.add_argument("--recall-end", default="2023-12-31")
    p.add_argument("--years", type=int, default=2, help="window before/after the recall")
    p.add_argument("--min-total", type=int, default=10000, help="min reports per code overall")
    p.add_argument("--min-each-side", type=int, default=2000)
    p.add_argument("--max-candidates", type=int, default=150)
    p.add_argument(
        "--max-class1-per-code",
        type=int,
        default=3,
        help="skip codes with many Class I events (no single clean recall date)",
    )
    p.add_argument("--cache-dir", default=".cache/openfda")
    p.add_argument("--out", default="scope_report.md")
    p.add_argument("--json-out", default=None)
    a = p.parse_args()

    api = OpenFDA(cache_dir=a.cache_dir)
    start, end = date.fromisoformat(a.recall_start), date.fromisoformat(a.recall_end)

    enf = api.search_all(
        "device/enforcement",
        f'classification:"Class I" AND recall_initiation_date:{date_range(start, end)}',
    )
    events = class1_events(enf)
    print(f"Class I enforcement rows: {len(enf)}, events: {len(events)}")

    recalls: list[dict] = []
    for year in range(start.year, end.year + 1):
        ys, ye = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        recalls += api.search_all("device/recall", f"event_date_initiated:{date_range(ys, ye)}")
    attach_product_codes(events, recalls)
    print(f"device/recall rows: {len(recalls)}")

    # Total reports per product code linked to a Class I event (one cheap query each;
    # count queries over 100 terms need an API key, so we avoid them).
    since = date_range(date(start.year - a.years, 1, 1), date.today())
    codes = sorted({c for ev in events.values() for c in ev.product_codes})
    totals = {
        code: api.total(
            "device/event",
            f'device.device_report_product_code.exact:"{code}" AND date_received:{since}',
        )
        for code in codes
    }
    print(f"Product codes on Class I events: {len(codes)}")
    cands = [
        c
        for c in candidates(events, totals, a.min_total)
        if c.class1_events_for_code <= a.max_class1_per_code
    ][: a.max_candidates]
    print(f"Candidates to count: {len(cands)}")
    for c in cands:
        count_reports(api, c, a.years)

    ranked = rank(cands, a.min_each_side)
    md = (
        f"# Device scoping report ({date.today()})\n\n"
        f"Class I recall events initiated {start} to {end}; MAUDE reports counted by "
        f"date_received in the {a.years} years before and after each recall's initiation date. "
        f"Kept: at least {a.min_each_side:,} reports on each side.\n\n"
        + to_markdown(ranked, a.years)
    )
    with open(a.out, "w") as f:
        f.write(md)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(
                [
                    {
                        "product_code": c.product_code,
                        "device_name": c.device_name,
                        "event_id": c.event.event_id,
                        "initiated": str(c.event.initiated),
                        "firm": c.event.firm,
                        "reason": c.event.reason,
                        "before": c.reports_before,
                        "after": c.reports_after,
                        "class1_events_for_code": c.class1_events_for_code,
                        "total_reports_on_code": totals.get(c.product_code, 0),
                    }
                    for c in ranked
                ],
                f,
                indent=1,
            )
    print(md)


if __name__ == "__main__":
    main()
