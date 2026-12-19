"""Minimal openFDA client (public API, no paid services).

Set OPENFDA_API_KEY in the environment for higher rate limits (free key from
https://open.fda.gov/apis/authentication/). Without a key the API allows
about 1,000 requests per day per IP.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://api.fda.gov"


def fda_date(d: date) -> str:
    """Format a date the way openFDA search ranges expect (YYYYMMDD)."""
    return d.strftime("%Y%m%d")


def parse_fda_date(s: str) -> date:
    """Parse 'YYYYMMDD' or 'YYYY-MM-DD' into a date."""
    s = s.replace("-", "")
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def date_range(start: date, end: date) -> str:
    return f"[{fda_date(start)} TO {fda_date(end)}]"


def shift_years(d: date, years: int) -> date:
    """Shift by whole years, clamping Feb 29 to Feb 28."""
    try:
        return d.replace(year=d.year + years)
    except ValueError:
        return d.replace(year=d.year + years, day=28)


def window(d: date, years: int) -> tuple[tuple[date, date], tuple[date, date]]:
    """(before, after) windows of `years` around d; d itself counts as 'after'."""
    before = (shift_years(d, -years), d - timedelta(days=1))
    after = (d, shift_years(d, years) - timedelta(days=1))
    return before, after


class OpenFDA:
    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
        pause: float = 0.25,
        retries: int = 4,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENFDA_API_KEY")
        self.session = session or requests.Session()
        self.pause = pause
        self.retries = retries
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def _cache_path(self, endpoint: str, params: dict) -> Path | None:
        if not self.cache_dir:
            return None
        key = json.dumps([endpoint, sorted(params.items())], default=str)
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"

    def get(self, endpoint: str, **params: Any) -> dict:
        """GET /<endpoint>.json. Returns {} when openFDA says 'no matches'.
        Responses are cached on disk when cache_dir is set (the key is never cached)."""
        cache = self._cache_path(endpoint, params)
        if cache and cache.exists():
            return json.loads(cache.read_text())
        data = self._fetch(endpoint, dict(params))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
        return data

    def _fetch(self, endpoint: str, params: dict) -> dict:
        if self.api_key:
            params["api_key"] = self.api_key
        url = f"{BASE_URL}/{endpoint}.json"
        for attempt in range(self.retries + 1):
            resp = self.session.get(url, params=params, timeout=60)
            if resp.status_code == 404:  # openFDA uses 404 for "no matches found"
                return {}
            if resp.status_code in (429, 500, 502, 503) and attempt < self.retries:
                time.sleep(2**attempt)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"openFDA {resp.status_code} for {resp.url}: {resp.text[:300]}")
            time.sleep(self.pause)
            return resp.json()
        raise RuntimeError("unreachable")

    def total(self, endpoint: str, search: str) -> int:
        """Number of records matching a search."""
        data = self.get(endpoint, search=search, limit=1)
        return int(data.get("meta", {}).get("results", {}).get("total", 0))

    def count(self, endpoint: str, field: str, search: str | None = None, limit: int = 100):
        """openFDA count query: list of {'term', 'count'}."""
        params: dict[str, Any] = {"count": field, "limit": limit}
        if search:
            params["search"] = search
        return self.get(endpoint, **params).get("results", [])

    def search_all(self, endpoint: str, search: str, page: int = 1000, max_records: int = 25000):
        """Page through results with skip (openFDA caps skip at 25,000)."""
        out: list[dict] = []
        skip = 0
        while skip < max_records:
            data = self.get(endpoint, search=search, limit=page, skip=skip)
            rows = data.get("results", [])
            out.extend(rows)
            total = int(data.get("meta", {}).get("results", {}).get("total", 0))
            skip += page
            if not rows or skip >= total:
                break
        return out
