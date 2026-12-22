"""FastAPI backend for similar-event search, cited Q&A and the trend view.

    uvicorn maude_signal.api:app --port 8000      # after `make data search-index`

Search needs no key. `/ask` calls Gemini's free tier when `GEMINI_API_KEY` is set (in the
shell or `.env`); without it, only questions already in the cache are answered.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .devices import GROUPS
from .llm.client import CacheMiss, ChatClient, QuotaExhausted, load_dotenv
from .search.engine import SearchEngine
from .search.evaluate import make_client
from .search.qa import ask
from .trends.label import PROGRESS_PATH
from .trends.signals import OUT_DIR as TRENDS_DIR
from .trends.signals import SOURCES

DISCLAIMER = (
    "Research and portfolio prototype, not for clinical, regulatory or safety decisions. "
    "MAUDE reports are unvalidated and do not show that a device caused an event."
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=10, ge=1, le=50)
    group: Literal[tuple(GROUPS)] | None = None  # type: ignore[valid-type]
    date_from: date | None = None
    date_to: date | None = None
    recall_family: bool = False
    event_type: str | None = None
    contains: str | None = Field(default=None, max_length=100)


class AskRequest(SearchRequest):
    k: int = Field(default=8, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    if not hasattr(app.state, "engine"):  # tests set their own
        app.state.engine = SearchEngine(Path(os.environ.get("MAUDE_DATA_DIR", "data")))
        app.state.client = make_client(offline=not os.environ.get("GEMINI_API_KEY"))
    yield


app = FastAPI(title="maude_signal", description=DISCLAIMER, lifespan=lifespan)
_llm_lock = threading.Lock()  # one request at a time: the client paces itself to the free tier


def get_engine(request: Request) -> SearchEngine:
    return request.app.state.engine


def get_client(request: Request) -> ChatClient:
    return request.app.state.client


Engine = Annotated[SearchEngine, Depends(get_engine)]
Client = Annotated[ChatClient, Depends(get_client)]


@app.get("/health")
def health(engine: Engine, client: Client) -> dict:
    return {"index": engine.info, "llm": client.cfg.name, "llm_live": not client.offline}


@app.post("/search")
def search(req: SearchRequest, engine: Engine) -> dict:
    return {"hits": [h.dict() for h in engine.search(**req.model_dump())]}


@app.post("/ask")
def ask_question(req: AskRequest, engine: Engine, client: Client) -> dict:
    hits = [h.dict() for h in engine.search(**req.model_dump())]
    try:
        with _llm_lock:
            answer = ask(req.query, hits, client)
    except CacheMiss:
        raise HTTPException(
            503, "Q&A needs GEMINI_API_KEY (free). Search works without it."
        ) from None
    except QuotaExhausted:
        raise HTTPException(
            429, "The free LLM quota is used up for now. Search still works."
        ) from None
    except (RuntimeError, requests.RequestException) as e:
        raise HTTPException(502, f"The LLM call failed ({e.__class__.__name__}).") from e
    return {"answer": answer.dict(), "hits": hits, "disclaimer": DISCLAIMER}


@app.get("/reports/{key}")
def report(key: str, engine: Engine) -> dict:
    hit = engine.report(key)
    if hit is None:
        raise HTTPException(404, f"No report {key} in this dataset.")
    return hit.dict()


@app.get("/trends/{group}")
def trends(
    group: Literal[tuple(GROUPS)],  # type: ignore[valid-type]
    source: Literal[tuple(SOURCES)] = "llm",  # type: ignore[valid-type]
) -> dict:
    """Monthly shares, alarms and the recall check, from the committed results/trends/."""
    series = pd.read_csv(TRENDS_DIR / f"series_{source}.csv")
    summary = json.loads((TRENDS_DIR / "summary.json").read_text())
    progress = json.loads(PROGRESS_PATH.read_text())
    return {
        "source": SOURCES[source],
        "recall": next(r for r in summary[source] if r["group"] == group),
        "series": series[series["group"] == group].to_dict("records"),
        "sample": {"done": progress["reports_covered"], "total": progress["reports_in_sample"]},
    }
