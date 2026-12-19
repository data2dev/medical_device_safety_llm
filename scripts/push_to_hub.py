"""Upload the processed dataset to a Hugging Face dataset repo (free).

    HF_TOKEN=... python scripts/push_to_hub.py --repo <user>/maude-signal-data [--public]

Uploads data/processed/ (reports.parquet, quality_report.json) and data/maude.duckdb.
The repo is created private unless --public is given. Needs `pip install -e ".[hub]"`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
license: cc0-1.0
pretty_name: maude_signal openFDA device adverse-event reports
---
# maude_signal data

Cleaned FDA medical-device adverse-event reports (MAUDE, via the public
[openFDA](https://open.fda.gov) API, CC0) for three device groups with a Class I recall,
two years either side of the recall. Built by `make data` in the maude_signal repo.

Research and portfolio data. Not for clinical, regulatory or safety decisions:
openFDA data is unvalidated and a report alone does not show a device caused an event.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_file(
        path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset"
    )
    api.upload_folder(
        folder_path=a.data_dir / "processed",
        path_in_repo="processed",
        repo_id=a.repo,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(a.data_dir / "maude.duckdb"),
        path_in_repo="maude.duckdb",
        repo_id=a.repo,
        repo_type="dataset",
    )
    print(f"uploaded to https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
