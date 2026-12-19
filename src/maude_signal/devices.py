"""The device groups chosen in Phase 0 (see README scope note and docs/scope_report.md).

Each group is one recalled device type: its FDA product codes, the recalling manufacturer,
the Class I recall date (openFDA device/recall `event_date_initiated`), and the 2-year
window before and after it.

The openFDA query keeps reports from the recalling manufacturer only. A product code also
covers other firms' devices (Tandem pumps sit under OZO/OZP, for example), which are not
part of the recall. Within the manufacturer, `recall_family` is a regex on brand and model
that flags the device family named in the recall; it is a flag, not a filter, so sibling
models stay available as a comparison.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .openfda import window


@dataclass(frozen=True)
class DeviceGroup:
    key: str
    name: str
    product_codes: tuple[str, ...]
    manufacturer_query: str  # openFDA search clause on device.manufacturer_d_name
    recall_family: str  # regex on "brand_name model_number", case-insensitive
    recall_event: str
    recall_date: date
    years: int = 2
    min_rows: int = 1000  # data-quality floor for the cleaned table

    @property
    def start(self) -> date:
        return window(self.recall_date, self.years)[0][0]

    @property
    def end(self) -> date:
        return window(self.recall_date, self.years)[1][1]

    def search(self, start: date, end: date) -> str:
        codes = " OR ".join(self.product_codes)
        return (
            f"device.device_report_product_code:({codes})"
            f" AND device.manufacturer_d_name:{self.manufacturer_query}"
            f" AND date_received:[{start:%Y%m%d} TO {end:%Y%m%d}]"
        )

    def in_recall_family(self, brand: str | None, model: str | None) -> bool:
        text = f"{brand or ''} {model or ''}"
        return re.search(self.recall_family, text, flags=re.IGNORECASE) is not None


GROUPS: dict[str, DeviceGroup] = {
    g.key: g
    for g in [
        DeviceGroup(
            key="minimed600",
            name="Medtronic MiniMed 600-series insulin pumps",
            product_codes=("OZO", "OZP"),
            manufacturer_query="medtronic",
            # 620G/630G/640G/670G; their model numbers are MMT-17xx
            recall_family=r"\b6[2-7]0G\b|MMT-?17\d\d",
            recall_event="84430",
            recall_date=date(2019, 11, 21),
        ),
        DeviceGroup(
            key="bsc_pacemaker",
            name="Boston Scientific INGENIO-family pacemakers and CRT-Ps",
            product_codes=("LWP", "NKE"),
            manufacturer_query="boston",
            recall_family=(
                r"INGENIO|ACCOLADE|PROPONENT|ESSENTIO|ALTRUA\s*2|ADVANTIO|FORMIO|VITALIO"
                r"|VISIONIST|VALITUDE|INTUA|INVIVE"
            ),
            recall_event="88107",
            recall_date=date(2021, 6, 3),
        ),
        DeviceGroup(
            key="abbott_scs",
            name="Abbott (St. Jude) Proclaim spinal cord stimulators",
            product_codes=("LGW",),
            manufacturer_query="(abbott OR jude)",
            recall_family=r"PROCLAIM",
            recall_event="92688",
            recall_date=date(2023, 7, 18),
        ),
    ]
}
