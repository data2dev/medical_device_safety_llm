"""LLM classifiers that plug into the eval harness (`name` + `predict(df)`)."""

from __future__ import annotations

import pandas as pd

from . import prompts
from .client import ChatClient
from .schema import evidence_in_text, parse_batch


class LLMClassifier:
    """Zero-shot, few-shot or RAG classification of a frame of reports with one model.

    `predict` returns one row per report: label (or "" when invalid), confidence,
    evidence, whether the evidence quote is really in the report, and why an output was
    invalid. Run statistics (tokens, latency, cache hits) are kept in `self.stats`.
    """

    def __init__(
        self,
        method: str,
        client: ChatClient,
        neighbours: dict[str, list[dict]] | None = None,
        budget_chars: int = 20000,
        max_reports: int = 10,
        version: str = prompts.PROMPT_VERSION,
        log=print,
    ):
        if method not in prompts.METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.client = client
        self.neighbours = neighbours
        self.budget_chars = budget_chars
        self.max_reports = max_reports
        self.version = version
        self.log = log
        self.name = f"llm_{method}__{client.cfg.slug}"
        self.stats: dict = {}

    def batches(self, df: pd.DataFrame) -> list[prompts.Batch]:
        return prompts.pack_batches(
            df, self.method, self.neighbours, self.budget_chars, self.max_reports, self.version
        )

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.reset_index(drop=True)
        text_by_key = dict(zip(df["mdr_report_key"].astype(str), df["text"], strict=True))
        batches = self.batches(df)
        rows: dict[str, dict] = {}
        recs = []
        for n, b in enumerate(batches, 1):
            rec = self.client.complete(
                b.messages,
                meta={"method": self.method, "prompt_version": self.version, "reports": b.keys},
            )
            recs.append(rec)
            if not rec["cached"]:
                self.log(
                    f"  {self.name}: batch {n}/{len(batches)} ({len(b.keys)} reports) "
                    f"{rec['latency_s']:.1f}s, "
                    f"{rec['prompt_tokens']}+{rec['completion_tokens']} tokens"
                )
            parsed = parse_batch(rec["content"], b.ids)
            for rid, key in zip(b.ids, b.keys, strict=True):
                p, err = parsed[rid]["pred"], parsed[rid]["error"]
                if rec.get("finish_reason") == "length" and p is None:
                    err = "response cut off (length): " + err
                rows[key] = {
                    "label": p.label if p else "",
                    "confidence": p.confidence if p else None,
                    "evidence": p.evidence if p else "",
                    "evidence_found": evidence_in_text(p.evidence, text_by_key[key])
                    if p
                    else False,
                    "invalid_reason": err,
                }
        n_rep = len(df)
        self.stats = {
            "requests": len(recs),
            "cache_hits": sum(r["cached"] for r in recs),
            "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
            "completion_tokens": sum(r["completion_tokens"] for r in recs),
            "api_seconds": sum(r["latency_s"] for r in recs),
            "mean_request_latency_s": sum(r["latency_s"] for r in recs) / max(1, len(recs)),
            "model_versions": sorted({r.get("model_version", "") for r in recs} - {""}),
            "reports_per_request": n_rep / max(1, len(recs)),
        }
        out = pd.DataFrame([rows[str(k)] for k in df["mdr_report_key"]])
        found = out.loc[out["label"] != "", "evidence_found"]
        self.stats["evidence_found_share"] = float(found.mean()) if len(found) else 0.0
        return out
