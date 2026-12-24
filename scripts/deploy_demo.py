"""Upload the built demo page (demo/dist) to a free static Hugging Face Space.

    HF_TOKEN=... python scripts/deploy_demo.py [--space medical-device-safety-llm]

The Space is created, public, under the token's account on the first run. Prints the
page's address and, in GitHub Actions, sets it as the step output `url`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--space", default="medical-device-safety-llm")
    p.add_argument("--dist", type=Path, default=Path("demo/dist"))
    a = p.parse_args()
    if not (a.dist / "data" / "site.json").exists():
        p.error(f"{a.dist} is not built; run `make demo` first")
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{api.whoami()['name']}/{a.space}"
    api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(
        folder_path=a.dist,
        repo_id=repo,
        repo_type="space",
        commit_message="Update demo",
        delete_patterns="*",  # drop files that are no longer part of the page
    )
    url = f"https://{api.space_info(repo).subdomain}.static.hf.space"
    print(f"Space: https://huggingface.co/spaces/{repo}\nPage:  {url}")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            f.write(f"url={url}\n")


if __name__ == "__main__":
    main()
