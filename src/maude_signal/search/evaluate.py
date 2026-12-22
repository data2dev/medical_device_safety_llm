"""Check the Q&A on a fixed question set: does it answer, cite, and refuse when it should?

    python -m maude_signal.search.evaluate retrieve   # needs the search index
    python -m maude_signal.search.evaluate answer [--offline]   # needs only the repo

`llm_runs/qa/questions.json` holds questions the reports should answer and questions they
cannot (`"answerable": false`: other devices, prices, future events, incidence rates).
`retrieve` stores each question's retrieved reports in `llm_runs/qa/retrieved_v1.jsonl`, so
`answer` can run in GitHub Actions, and offline from the cache, without the dataset.

Automatic checks cover the refusals and the citations. They do not say whether an answer
is good; `results/qa/report.md` prints every answer so a person can read them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..labeling.weak import REPO_ROOT
from ..llm.__main__ import load_plan
from ..llm.client import CacheMiss, ChatClient, QuotaExhausted, load_dotenv
from .qa import QA_PROMPT_VERSION, Answer, ask

QA_DIR = REPO_ROOT / "llm_runs" / "qa"
QUESTIONS = QA_DIR / "questions.json"
RETRIEVED = QA_DIR / "retrieved_v1.jsonl"
OUT_DIR = REPO_ROOT / "results" / "qa"
MODEL = "gemini/gemini-3.1-flash-lite"
K = 8


def make_client(offline: bool = False, max_retries: int = 3) -> ChatClient:
    """The Q&A model with its own cache (also used by the API, which must not wait long)."""
    cfg = load_plan()["model_configs"][MODEL]
    return ChatClient(
        cfg, cache_dir=QA_DIR / "cache", offline=offline, max_wait=60, max_retries=max_retries
    )


def cmd_retrieve(data_dir: Path) -> int:
    from .engine import SearchEngine

    engine = SearchEngine(data_dir)
    with RETRIEVED.open("w") as f:
        for q in json.loads(QUESTIONS.read_text()):
            hits = engine.search(q["question"], k=K, **q.get("filters", {}))
            f.write(json.dumps({"id": q["id"], "reports": [h.dict() for h in hits]}) + "\n")
    print(f"wrote {RETRIEVED}")
    return 0


def summarize(items: list[tuple[dict, Answer]]) -> dict:
    yes = [a for q, a in items if q["answerable"]]
    no = [a for q, a in items if not q["answerable"]]
    kept = sum(len(s.citations) for _, a in items for s in a.statements)
    dropped = sum(a.dropped_citations for _, a in items)
    return {
        "prompt_version": QA_PROMPT_VERSION,
        "model": MODEL,
        "answerable_questions": len(yes),
        "answered": sum(a.found for a in yes),
        "unanswerable_questions": len(no),
        "refused": sum(not a.found for a in no),
        "citations": kept + dropped,
        "citations_with_verified_quote": kept,
        "statements_dropped": sum(a.dropped_statements for _, a in items),
        "unreadable_outputs": sum(bool(a.error) for _, a in items),
    }


def write_report(items: list[tuple[dict, Answer]], summary: dict) -> None:
    s = summary
    lines = [
        "# Q&A check",
        "",
        f"Model {s['model']}, prompt {s['prompt_version']}, {K} retrieved reports per question.",
        "",
        f"- Questions the reports should answer: {s['answered']} of "
        f"{s['answerable_questions']} answered.",
        f"- Questions they cannot answer: {s['refused']} of {s['unanswerable_questions']} "
        'returned "not found in retrieved reports".',
        f"- Citations whose quote is really in the cited report: "
        f"{s['citations_with_verified_quote']} of {s['citations']}. The others were removed, "
        f"and {s['statements_dropped']} statements left with no citation were dropped.",
        "",
    ]
    for q, a in items:
        kind = "should be answerable" if q["answerable"] else "should not be answerable"
        lines += [f"## {q['question']}", "", f"_{kind}_", ""]
        for st in a.statements:
            lines.append(f"- {st.text}")
            lines += [f"  - [{c.mdr_report_key}]({c.url}): “{c.quote}”" for c in st.citations]
        if a.message:
            lines.append(f"**{a.message}**")
        if a.missing:
            lines += ["", f"Not covered: {a.missing}"]
        lines.append("")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.md").write_text("\n".join(lines))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def cmd_answer(offline: bool) -> int:
    load_dotenv()
    questions = json.loads(QUESTIONS.read_text())
    retrieved = {}
    for line in RETRIEVED.read_text().splitlines():
        r = json.loads(line)
        retrieved[r["id"]] = r["reports"]
    client = make_client(offline, max_retries=8)
    items = []
    for q in questions:
        try:
            items.append((q, ask(q["question"], retrieved[q["id"]], client)))
        except (QuotaExhausted, CacheMiss) as e:
            print(f"stopped at {q['id']}: {e}")
            return 0 if isinstance(e, QuotaExhausted) else 1
    summary = summarize(items)
    write_report(items, summary)
    print(json.dumps(summary, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieve")
    r.add_argument("--data-dir", type=Path, default=Path("data"))
    s = sub.add_parser("answer")
    s.add_argument("--offline", action="store_true")
    a = p.parse_args(argv)
    return cmd_retrieve(a.data_dir) if a.cmd == "retrieve" else cmd_answer(a.offline)


if __name__ == "__main__":
    sys.exit(main())
