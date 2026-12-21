"""Versioned prompts for the LLM methods.

The system prompt is a frozen copy of the labeling guide (`prompts/system_<version>.md`),
not generated from it, so editing the guide cannot silently change a prompt: a prompt
change means a new file and a new version, and its responses get new cache keys.

Three methods share that system prompt:

* `zero_shot`: rules and class definitions only;
* `few_shot`: plus fixed, hand-picked train-split examples (`prompts/few_shot_<version>.json`);
* `rag`: plus, for each report, the k most similar train-split reports with their weak
  (problem-code) labels, retrieved by `llm.rag`.

Reports are sent in batches (several per request) because the free tiers cap requests
per day; `pack_batches` keeps each request under a size budget and is deterministic, so a
rerun builds the same requests and hits the cache.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

import pandas as pd

from ..labeling.scheme import CLASS_IDS

PROMPT_VERSION = "v1"
METHODS = ("zero_shot", "few_shot", "rag")
MAX_REPORT_CHARS = 4000  # longer narratives keep the start and the end (investigation result)
MAX_EXAMPLE_CHARS = 600  # per retrieved RAG neighbour
MAX_FEW_SHOT_CHARS = 700  # per fixed few-shot example

GROUP_DEVICE = {
    "minimed600": "insulin pump (Medtronic MiniMed 600 series) or its CGM sensor",
    "bsc_pacemaker": "pacemaker or lead (Boston Scientific)",
    "abbott_scs": "spinal cord stimulator system (Abbott)",
}


def _read(name: str) -> str:
    return resources.files("maude_signal.llm").joinpath("prompts", name).read_text()


def system_prompt(version: str = PROMPT_VERSION) -> str:
    return _read(f"system_{version}.md").strip()


def few_shot_examples(version: str = PROMPT_VERSION) -> list[dict]:
    return json.loads(_read(f"few_shot_{version}.json"))


def clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return text[:head] + " [...] " + text[-(limit - head) :]


def device_line(row) -> str:
    parts = [GROUP_DEVICE.get(row.get("group", ""), "medical device")]
    details = [
        str(row.get(k)).strip()
        for k in ("product_code", "brand_name", "model_number")
        if isinstance(row.get(k), str) and str(row.get(k)).strip()
    ]
    if details:
        parts.append("(" + ", ".join(details) + ")")
    if isinstance(row.get("event_type"), str) and row["event_type"].strip():
        parts.append(f"; event type: {row['event_type'].strip()}")
    return " ".join(parts).replace(" ;", ";")


def few_shot_block(examples: list[dict]) -> str:
    lines = [
        "## Worked examples",
        "",
        "Past reports (not the ones you will label) with the correct answer:",
        "",
    ]
    for ex in examples:
        answer = {"label": ex["label"], "evidence": ex["evidence"]}
        device = GROUP_DEVICE.get(ex["group"], "device")
        lines += [
            f"Report ({device}): {clip(ex['text'], MAX_FEW_SHOT_CHARS)}",
            f"Answer: {json.dumps(answer)}  ({ex['why']})",
            "",
        ]
    return "\n".join(lines).strip()


RAG_INTRO = (
    "Similar past reports, with the label their reporters' FDA problem codes map to. "
    "These labels are often wrong (reporters code consequences and use broad codes); "
    "use them as hints and follow the rules above when they disagree:"
)


def neighbours_block(neigh: list[dict]) -> str:
    lines = [RAG_INTRO]
    for n in neigh:
        lines.append(f"- [{n['weak_label']}] {clip(n['text'], MAX_EXAMPLE_CHARS)}")
    return "\n".join(lines)


def report_block(rid: str, row, neigh: list[dict] | None = None) -> str:
    lines = [f"### Report {rid}"]
    if neigh:
        lines += [neighbours_block(neigh), ""]
        lines.append(f"Report {rid} to label:")
    lines += [f"Device: {device_line(row)}", "Text:", clip(row["text"], MAX_REPORT_CHARS)]
    return "\n".join(lines)


@dataclass
class Batch:
    keys: list[str]  # mdr_report_keys, in order
    ids: list[str]  # the ids the model sees (R1, R2, ...)
    messages: list[dict]


def build_system(method: str, version: str = PROMPT_VERSION) -> str:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    sys_text = system_prompt(version)
    if method == "few_shot":
        sys_text += "\n\n" + few_shot_block(few_shot_examples(version))
    return sys_text


def user_message(blocks: list[str], ids: list[str]) -> str:
    head = (
        f"Label each of the {len(ids)} reports below ({', '.join(ids)}). "
        'Return {"results": [...]} with one entry per report id.'
    )
    return head + "\n\n" + "\n\n".join(blocks)


def pack_batches(
    df: pd.DataFrame,
    method: str,
    neighbours: dict[str, list[dict]] | None = None,
    budget_chars: int = 20000,
    max_reports: int = 10,
    version: str = PROMPT_VERSION,
) -> list[Batch]:
    """Group reports (in `df` order) into requests of at most `max_reports` reports and
    at most about `budget_chars` characters in all, system prompt included (MAUDE text is
    mostly upper case, about 3.5 characters per token, so 20,000 characters is about
    6,000 tokens: under Groq's 8,000 tokens-per-minute free limit with room for the
    answer). A single report over the budget still gets a request of its own."""
    if method == "rag" and neighbours is None:
        raise ValueError("rag needs neighbours (python -m maude_signal.llm neighbours)")
    system = build_system(method, version)
    batches: list[Batch] = []
    cur_keys: list[str] = []
    cur_rows: list = []
    base = len(system) + 200
    cur_len = base

    def flush():
        if not cur_keys:
            return
        ids = [f"R{i + 1}" for i in range(len(cur_keys))]
        blocks = [
            report_block(i, row, neighbours.get(k) if method == "rag" else None)
            for i, k, row in zip(ids, cur_keys, cur_rows, strict=True)
        ]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message(blocks, ids)},
        ]
        batches.append(Batch(list(cur_keys), ids, messages))

    for _, row in df.iterrows():
        key = str(row["mdr_report_key"])
        neigh = neighbours.get(key) if method == "rag" else None
        if method == "rag" and not neigh:
            raise ValueError(f"no neighbours for report {key}")
        size = len(report_block("R10", row, neigh))
        if cur_keys and (len(cur_keys) >= max_reports or cur_len + size + 2 > budget_chars):
            flush()
            cur_keys, cur_rows, cur_len = [], [], base
        cur_keys.append(key)
        cur_rows.append(row)
        cur_len += size
    flush()
    return batches


def check_prompt(version: str = PROMPT_VERSION) -> list[str]:
    """Problems with a prompt version (every class id present, examples valid)."""
    problems = []
    text = system_prompt(version)
    problems += [f"class {c} missing from system prompt" for c in CLASS_IDS if c not in text]
    for ex in few_shot_examples(version):
        if ex["label"] not in CLASS_IDS:
            problems.append(f"few-shot example {ex['mdr_report_key']}: bad label {ex['label']}")
        shown = clip(ex["text"], MAX_FEW_SHOT_CHARS).lower()
        if " ".join(ex["evidence"].split()).lower() not in shown:
            problems.append(f"few-shot example {ex['mdr_report_key']}: evidence not in text")
    return problems
