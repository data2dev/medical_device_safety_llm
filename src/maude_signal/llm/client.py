"""One small client for every free LLM endpoint we use, plus an on-disk response cache.

Groq, Gemini (free tier) and Ollama all serve the OpenAI chat-completions format, so a
model is named `<provider>/<model id>` (e.g. `groq/openai/gpt-oss-120b`,
`gemini/gemini-flash-lite-latest`, `ollama/qwen3:4b`) and one `requests` call reaches
any of them. No SDK, no paid service.

Rate limits are handled by waiting:

* requests are paced to the model's requests- and tokens-per-minute limits;
* an HTTP 429 waits for the time the server asks for (`retry-after` header, Gemini's
  `retryDelay`, Groq's "try again in 7m30s"), or backs off exponentially, then retries;
* a wait longer than `max_wait` (a daily quota that resets hours later) raises
  `QuotaExhausted`. Groq's daily token limit is a rolling window, so short waits on it
  are taken: tokens used a day ago free up a few minutes at a time. Every finished
  response is already in the cache, so the next run resumes where this one stopped.

Every response is cached in `llm_runs/cache/<model>.jsonl` (committed to git), keyed by a
hash of the full request, so reruns and CI cost nothing and need no API key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

from ..labeling.weak import REPO_ROOT

CACHE_DIR = REPO_ROOT / "llm_runs" / "cache"

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
    },
    "ollama": {
        "base_url": os.environ.get("OLLAMA_URL", "http://localhost:11434/v1"),
        "key_env": "",
    },
}


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Read KEY=VALUE lines from a local .env (git-ignored) without overriding the shell."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is used up (or it asked us to wait too long)."""


class CacheMiss(RuntimeError):
    """Offline mode and the response is not in the cache."""


@dataclass
class ModelConfig:
    name: str  # "<provider>/<model id>"
    rpm: float = 10  # requests per minute we allow ourselves (at or below the free limit)
    tpm: int = 0  # tokens per minute (0 = no pacing by tokens)
    params: dict = field(default_factory=dict)  # extra request fields, e.g. reasoning_effort
    price_per_m: tuple[float, float] | None = None  # list price $ per 1M input/output tokens
    price_source: str = ""
    timeout: float = 180

    @property
    def provider(self) -> str:
        return self.name.split("/", 1)[0]

    @property
    def model_id(self) -> str:
        return self.name.split("/", 1)[1]

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9.]+", "-", self.name).strip("-").lower()


def request_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class ResponseCache:
    """Append-only JSONL file of responses for one model."""

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.records[r["key"]] = r

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def put(self, record: dict) -> None:
        self.records[record["key"]] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


_DAILY = re.compile(r"per.?day|PerDay|\bRPD\b|\bTPD\b|daily", re.IGNORECASE)


def retry_after_seconds(resp: requests.Response) -> float | None:
    """The wait a 429 response asks for, from its header or its error text."""
    h = resp.headers.get("retry-after")
    if h:
        try:
            return float(h)
        except ValueError:
            pass
    body = resp.text or ""
    m = re.search(r'retryDelay"?\s*:\s*"?([\d.]+)s', body)
    if m:
        return float(m.group(1))
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", body)
    if m and any(m.groups()):
        h_, m_, s_ = (float(x) if x else 0.0 for x in m.groups())
        return h_ * 3600 + m_ * 60 + s_
    return None


class ChatClient:
    """Chat completions for one model, with pacing, retries and the response cache."""

    def __init__(
        self,
        cfg: ModelConfig,
        cache_dir: Path = CACHE_DIR,
        offline: bool = False,
        max_wait: float = 900,
        max_retries: int = 30,
        session: requests.Session | None = None,
        sleep=time.sleep,
        log=print,
    ):
        self.cfg = cfg
        self.cache = ResponseCache(cache_dir / f"{cfg.slug}.jsonl")
        self.offline = offline
        self.max_wait = max_wait
        self.max_retries = max_retries
        self.http = session or requests.Session()
        self.sleep = sleep
        self.log = log
        self._sent: deque[tuple[float, int]] = deque()  # (time, tokens) of recent requests

    def payload(self, messages: list[dict]) -> dict:
        return {
            "model": self.cfg.model_id,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            **self.cfg.params,
        }

    def request_key_for(self, messages: list[dict]) -> str:
        return request_key(self.payload(messages))

    def _pace(self, est_tokens: int) -> None:
        while True:
            now = time.monotonic()
            while self._sent and now - self._sent[0][0] > 60:
                self._sent.popleft()
            waits = []
            if self.cfg.rpm and len(self._sent) >= self.cfg.rpm:
                waits.append(60 - (now - self._sent[0][0]))
            if self.cfg.tpm and self._sent:
                used = sum(t for _, t in self._sent)
                if used + est_tokens > self.cfg.tpm:
                    waits.append(60 - (now - self._sent[0][0]))
            if not waits or max(waits) <= 0:
                return
            self.sleep(max(waits) + 0.5)

    def complete(self, messages: list[dict], meta: dict | None = None) -> dict:
        """Return the cache record for this request, calling the API only on a miss."""
        payload = self.payload(messages)
        key = request_key(payload)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        if self.offline:
            raise CacheMiss(f"{self.cfg.name}: response {key[:12]} not cached (offline)")

        prov = PROVIDERS[self.cfg.provider]
        url = prov["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if prov["key_env"]:
            api_key = os.environ.get(prov["key_env"], "")
            if not api_key:
                raise RuntimeError(f"{prov['key_env']} is not set")
            headers["Authorization"] = f"Bearer {api_key}"
        est = sum(len(m["content"]) for m in messages) // 4 + 1500

        backoff = 10.0
        for attempt in range(self.max_retries + 1):
            self._pace(est)
            t0 = time.perf_counter()
            try:
                r = self.http.post(url, json=payload, headers=headers, timeout=self.cfg.timeout)
            except requests.RequestException as e:
                self._sent.append((time.monotonic(), est))
                if attempt == self.max_retries:
                    raise
                self.log(f"  network error ({e.__class__.__name__}); retry in {backoff:.0f}s")
                self.sleep(backoff)
                backoff = min(backoff * 2, 300)
                continue
            latency = time.perf_counter() - t0
            self._sent.append((time.monotonic(), est))
            if r.status_code == 429:
                wait = retry_after_seconds(r)
                daily = bool(_DAILY.search(r.text or ""))
                if wait is None and daily:
                    wait = float("inf")  # a daily quota with no reset time: stop for today
                if wait is None:
                    wait = backoff
                    backoff = min(backoff * 2, 300)
                if wait > self.max_wait or attempt == self.max_retries:
                    detail = re.sub(r"org_[A-Za-z0-9]+", "org_…", (r.text or "")[:300])
                    raise QuotaExhausted(
                        f"{self.cfg.name}: rate limited, server asks to wait {wait:.0f}s: {detail}"
                    )
                self.log(f"  429 from {self.cfg.provider}; waiting {wait:.0f}s")
                self.sleep(wait + 1)
                continue
            if r.status_code >= 500 or r.status_code == 408:
                if attempt == self.max_retries:
                    r.raise_for_status()
                self.log(f"  HTTP {r.status_code}; retry in {backoff:.0f}s")
                self.sleep(backoff)
                backoff = min(backoff * 2, 300)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{self.cfg.name}: HTTP {r.status_code}: {r.text[:500]}")
            body = r.json()
            choice = (body.get("choices") or [{}])[0]
            usage = body.get("usage") or {}
            record = {
                "key": key,
                "model": self.cfg.name,
                "model_version": body.get("model", ""),
                "content": (choice.get("message") or {}).get("content") or "",
                "finish_reason": choice.get("finish_reason", ""),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "latency_s": round(latency, 3),
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **(meta or {}),
            }
            # Correct the token pacing with the real count.
            self._sent[-1] = (
                self._sent[-1][0],
                record["prompt_tokens"] + record["completion_tokens"],
            )
            self.cache.put(record)
            return {**record, "cached": False}
        raise RuntimeError("unreachable")
