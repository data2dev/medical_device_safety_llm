"""Similar-event search: embed the query, apply filters, return the closest reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..llm.rag import load_encoder

MAUDE_URL = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/detail.cfm?mdrfoi__id={key}"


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
    same_text_reports: int  # reports in the filter with this exact narrative, this one included
    text: str
    url: str

    def dict(self) -> dict:
        return asdict(self)


def _str(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else str(v)


class SearchEngine:
    """Holds the index in memory and reads narratives from DuckDB when needed."""

    def __init__(self, data_dir: Path = Path("data"), encoder=None):
        import faiss

        self.dir = Path(data_dir) / "search"
        self.db_path = Path(data_dir) / "maude.duckdb"
        self.index = faiss.read_index(str(self.dir / "docs.faiss"))
        self.reports = pd.read_parquet(self.dir / "reports.parquet").sort_values(
            ["date_received", "mdr_report_key"], ascending=False, ignore_index=True
        )
        self.info = json.loads((self.dir / "index_info.json").read_text())
        self.encoder = encoder or load_encoder()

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
        """The k closest distinct narratives among reports that pass the filters.

        Identical narratives come back once, as the newest matching report, with a count.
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
        qv = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        scores, ids = self.index.search(
            np.asarray(qv, dtype="float32"), min(k, len(doc_ids)), params=params
        )
        found = [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]
        sub = rows[rows["doc_id"].isin([i for i, _ in found])]
        counts = sub["doc_id"].value_counts()
        newest = sub.drop_duplicates("doc_id").set_index("doc_id")  # sorted newest first
        texts = self._narratives(list(newest["mdr_report_key"]))
        return [
            self._hit(newest.loc[i], s, int(counts[i]), texts[newest.loc[i, "mdr_report_key"]])
            for i, s in found
        ]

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
        n = int((self.reports["doc_id"] == row["doc_id"]).sum())
        return self._hit(row, 1.0, n, self._narratives([str(key)])[str(key)])
