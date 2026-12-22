"""Similar-event search over the index built by `search.index`.

1. Filters (device, dates, exact phrase...) pick the reports that may be returned.
2. The query is embedded and the closest `POOL` narratives among them are found.
3. A small cross-encoder reads the query beside each narrative and re-orders them. It
   moves up reports that address the question (how an infection was treated) over ones
   that only share its topic.
4. Narratives that differ only in numbers are shown once, with a count.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .index import QUERY_PREFIX, fast_cpu, load_encoder

MAUDE_URL = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/detail.cfm?mdrfoi__id={key}"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
POOL = 200


def load_reranker(model_name: str = RERANK_MODEL):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, max_length=256, device="cpu")


@dataclass
class Hit:
    mdr_report_key: str
    score: float  # cosine similarity of the query and the narrative
    group: str
    date_received: str
    event_type: str
    brand_name: str
    model_number: str
    in_recall_family: bool
    problem_code_label: str  # class of the reporter's own problem code, "" if none
    same_text_reports: int  # reports in the filter with this text, ignoring numbers
    text: str
    url: str

    def dict(self) -> dict:
        return asdict(self)


def _str(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else str(v)


class SearchEngine:
    """Holds the index in memory and reads narratives from DuckDB when needed."""

    def __init__(self, data_dir: Path = Path("data"), encoder=None, reranker=None):
        import faiss

        self.dir = Path(data_dir) / "search"
        self.db_path = Path(data_dir) / "maude.duckdb"
        self.index = faiss.read_index(str(self.dir / "docs.faiss"))
        self.reports = pd.read_parquet(self.dir / "reports.parquet").sort_values(
            ["date_received", "mdr_report_key"], ascending=False, ignore_index=True
        )
        self.info = json.loads((self.dir / "index_info.json").read_text())
        self.encoder = encoder or load_encoder()
        self.reranker = reranker or load_reranker()

    def _narratives(self, keys: list[str]) -> dict[str, str]:
        with duckdb.connect(str(self.db_path), read_only=True) as con:
            rows = con.execute(
                "SELECT CAST(mdr_report_key AS VARCHAR), narrative FROM reports "
                "WHERE list_contains(?, CAST(mdr_report_key AS VARCHAR))",
                [keys],
            ).fetchall()
        return dict(rows)

    def _keys_containing(self, phrase: str) -> set[str]:
        with duckdb.connect(str(self.db_path), read_only=True) as con:
            rows = con.execute(
                "SELECT CAST(mdr_report_key AS VARCHAR) FROM reports "
                "WHERE contains(lower(narrative), lower(?))",
                [phrase],
            ).fetchall()
        return {r[0] for r in rows}

    def _filter(
        self, group, date_from, date_to, recall_family, event_type, contains
    ) -> pd.DataFrame:
        r = self.reports
        mask = np.ones(len(r), dtype=bool)
        if group:
            mask &= (r["group"] == group).to_numpy()
        if date_from:
            mask &= (r["date_received"] >= pd.Timestamp(date_from)).to_numpy()
        if date_to:
            mask &= (r["date_received"] <= pd.Timestamp(date_to)).to_numpy()
        if recall_family:
            mask &= r["in_recall_family"].to_numpy(dtype=bool)
        if event_type:
            mask &= (r["event_type"] == event_type).to_numpy()
        if contains and contains.strip():
            mask &= r["mdr_report_key"].isin(self._keys_containing(contains.strip())).to_numpy()
        return r[mask]

    def search(
        self,
        query: str,
        k: int = 10,
        group: str | None = None,
        date_from=None,
        date_to=None,
        recall_family: bool = False,
        event_type: str | None = None,
        contains: str | None = None,
    ) -> list[Hit]:
        """The k best distinct narratives among reports that pass the filters.

        Narratives that match apart from numbers come back once, with a count. An exact
        repeat is represented by its newest matching report.
        `contains` keeps reports with that exact phrase (error codes, model numbers), which
        embeddings are poor at.
        """
        import faiss

        if not query.strip():
            return []
        rows = self._filter(group, date_from, date_to, recall_family, event_type, contains)
        if rows.empty:
            return []
        params = None
        doc_ids = rows["doc_id"].unique()
        if len(doc_ids) < self.index.ntotal:
            allowed = np.zeros(self.index.ntotal, dtype=bool)
            allowed[doc_ids] = True
            bitmap = np.packbits(allowed, bitorder="little")
            params = faiss.SearchParameters(sel=faiss.IDSelectorBitmap(bitmap))
        qv = self.encoder.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True
        )
        pool = min(POOL, len(doc_ids))
        scores, ids = self.index.search(np.asarray(qv, dtype="float32"), pool, params=params)
        cosine = {int(i): float(s) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0}
        sub = rows[rows["doc_id"].isin(cosine)]
        newest = sub.drop_duplicates("doc_id").set_index("doc_id")  # sorted newest first
        texts = self._narratives(list(newest["mdr_report_key"]))
        docs = [(i, newest.loc[i], texts[newest.loc[i, "mdr_report_key"]]) for i in cosine]
        with fast_cpu():
            relevance = self.reranker.predict([(query, text) for _, _, text in docs])
        order = np.argsort(-np.asarray(relevance), kind="stable")
        family_size = rows[rows["family_id"].isin(newest["family_id"])]["family_id"].value_counts()
        hits, seen = [], set()
        for n in order:
            i, row, text = docs[n]
            if row["family_id"] in seen:
                continue
            seen.add(row["family_id"])
            hits.append(self._hit(row, cosine[i], int(family_size[row["family_id"]]), text))
            if len(hits) == k:
                break
        return hits

    @staticmethod
    def _hit(r, score: float, n_same: int, text: str) -> Hit:
        return Hit(
            mdr_report_key=r["mdr_report_key"],
            score=round(score, 4),
            group=r["group"],
            date_received=f"{r['date_received']:%Y-%m-%d}",
            event_type=_str(r["event_type"]),
            brand_name=_str(r["brand_name"]),
            model_number=_str(r["model_number"]),
            in_recall_family=bool(r["in_recall_family"]),
            problem_code_label=_str(r["weak_label"]),
            same_text_reports=n_same,
            text=text,
            url=MAUDE_URL.format(key=r["mdr_report_key"]),
        )

    def report(self, key: str) -> Hit | None:
        r = self.reports[self.reports["mdr_report_key"] == str(key)]
        if r.empty:
            return None
        row = r.iloc[0]
        n = int((self.reports["family_id"] == row["family_id"]).sum())
        return self._hit(row, 1.0, n, self._narratives([str(key)])[str(key)])
