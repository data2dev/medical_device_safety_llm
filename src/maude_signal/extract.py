"""Extract: openFDA device/event -> one raw Parquet file per device group per month.

Raw files keep the narrative text exactly as openFDA serves it (cleaning happens in
`clean.py`), flattened to the fields the project uses. A manifest records each month's
openFDA total and how many rows were saved, so re-runs are incremental:

* a month already in the manifest is skipped when it closed more than `settle_days` ago
  (old months rarely change; pass `recheck=True` to compare every month's total anyway);
* a recent month, or one whose openFDA total changed, is downloaded again.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .devices import DeviceGroup
from .openfda import OpenFDA

EVENT_TEXT = "Description of Event or Problem"
MFR_TEXT = "Additional Manufacturer Narrative"

RAW_SCHEMA = pa.schema(
    [
        ("mdr_report_key", pa.string()),
        ("report_number", pa.string()),
        ("event_key", pa.string()),
        ("group", pa.string()),
        ("date_received", pa.string()),
        ("date_of_event", pa.string()),
        ("date_report", pa.string()),
        ("date_changed", pa.string()),
        ("event_type", pa.string()),
        ("report_source_code", pa.string()),
        ("type_of_report", pa.list_(pa.string())),
        ("adverse_event_flag", pa.string()),
        ("product_problem_flag", pa.string()),
        ("product_code", pa.string()),
        ("brand_name", pa.string()),
        ("generic_name", pa.string()),
        ("manufacturer_name", pa.string()),
        ("model_number", pa.string()),
        ("catalog_number", pa.string()),
        ("lot_number", pa.string()),
        ("product_problems", pa.list_(pa.string())),
        ("patient_problems", pa.list_(pa.string())),
        ("event_text_raw", pa.string()),
        ("mfr_text_raw", pa.string()),
    ]
)


@dataclass(frozen=True)
class Month:
    start: date
    end: date

    @property
    def label(self) -> str:
        return f"{self.start:%Y-%m}"


def months(start: date, end: date) -> list[Month]:
    """Calendar-month slices covering [start, end], clipped at both ends."""
    out = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        out.append(Month(max(cur, start), min(nxt - timedelta(days=1), end)))
        cur = nxt
    return out


def _uniq(items: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for x in items:
        x = (x or "").strip()
        if x:
            seen.setdefault(x, None)
    return list(seen)


def _texts(rec: dict, kind: str) -> str:
    """Join the distinct texts of one type, in mdr_text_key order (follow-ups add more)."""
    rows = [t for t in rec.get("mdr_text") or [] if t.get("text_type_code") == kind]
    rows.sort(key=lambda t: int(t.get("mdr_text_key") or 0))
    return "\n\n".join(_uniq(t.get("text", "") for t in rows))


def _pick_device(rec: dict, codes: tuple[str, ...]) -> dict:
    devices = rec.get("device") or [{}]
    for d in devices:
        if (d.get("device_report_product_code") or "").upper() in codes:
            return d
    return devices[0]


def flatten(rec: dict, group: DeviceGroup) -> dict:
    """One openFDA device/event record -> one raw row."""
    dev = _pick_device(rec, group.product_codes)
    patients = rec.get("patient") or []
    s = lambda k: (rec.get(k) or "").strip() or None  # noqa: E731
    d = lambda k: (dev.get(k) or "").strip() or None  # noqa: E731
    return {
        "mdr_report_key": s("mdr_report_key"),
        "report_number": s("report_number"),
        "event_key": s("event_key"),
        "group": group.key,
        "date_received": s("date_received"),
        "date_of_event": s("date_of_event"),
        "date_report": s("date_report"),
        "date_changed": s("date_changed"),
        "event_type": s("event_type"),
        "report_source_code": s("report_source_code"),
        "type_of_report": _uniq(rec.get("type_of_report") or []),
        "adverse_event_flag": s("adverse_event_flag"),
        "product_problem_flag": s("product_problem_flag"),
        "product_code": (d("device_report_product_code") or "").upper() or None,
        "brand_name": d("brand_name"),
        "generic_name": d("generic_name"),
        "manufacturer_name": d("manufacturer_d_name"),
        "model_number": d("model_number"),
        "catalog_number": d("catalog_number"),
        "lot_number": d("lot_number"),
        "product_problems": _uniq(rec.get("product_problems") or []),
        "patient_problems": _uniq(p for pt in patients for p in pt.get("patient_problems") or []),
        "event_text_raw": _texts(rec, EVENT_TEXT),
        "mfr_text_raw": _texts(rec, MFR_TEXT),
    }


class Manifest:
    """JSON record of what has been downloaded: {group: {month: entry}}."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, dict]] = (
            json.loads(path.read_text()) if path.exists() else {}
        )

    def get(self, group: str, month: str) -> dict | None:
        return self.data.get(group, {}).get(month)

    def set(self, group: str, month: str, entry: dict) -> None:
        self.data.setdefault(group, {})[month] = entry
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True))
        tmp.replace(self.path)


def raw_path(raw_dir: Path, group: str, month: str) -> Path:
    return raw_dir / group / f"{month}.parquet"


def fetch_month(client: OpenFDA, group: DeviceGroup, m: Month) -> tuple[list[dict], int]:
    rows: list[dict] = []
    total = 0
    for page, page_total in client.iter_pages("device/event", group.search(m.start, m.end)):
        rows.extend(flatten(r, group) for r in page)
        total = page_total
    return rows, total


def extract_group(
    client: OpenFDA,
    group: DeviceGroup,
    raw_dir: Path,
    manifest: Manifest,
    today: date | None = None,
    settle_days: int = 120,
    recheck: bool = False,
    log=print,
) -> dict[str, int]:
    """Download the months that are missing or stale. Returns counts of what happened."""
    today = today or date.today()
    stats = {"fetched": 0, "skipped": 0, "unchanged": 0, "rows": 0}
    for m in months(group.start, group.end):
        entry = manifest.get(group.key, m.label)
        path = raw_path(raw_dir, group.key, m.label)
        have = entry is not None and path.exists()
        if have and not recheck and (today - m.end).days > settle_days:
            stats["skipped"] += 1
            continue
        if have:
            remote = client.total("device/event", group.search(m.start, m.end))
            if remote == entry["openfda_total"]:
                stats["unchanged"] += 1
                continue
        rows, total = fetch_month(client, group, m)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=RAW_SCHEMA), path)
        manifest.set(
            group.key,
            m.label,
            {
                "openfda_total": total,
                "rows": len(rows),
                "start": m.start.isoformat(),
                "end": m.end.isoformat(),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )
        stats["fetched"] += 1
        stats["rows"] += len(rows)
        log(f"  {group.key} {m.label}: {len(rows):,} rows (openFDA total {total:,})")
    return stats
