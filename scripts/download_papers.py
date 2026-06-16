"""
Download the deep-learning paper corpus from arXiv into a target directory.

- Reads paper IDs from papers.csv (arxiv_id, short_name, title, year).
- Saves each PDF as "<short_name>__<arxiv_id>.pdf" so the filename carries
  metadata you can parse later for citations.
- Polite to arXiv: uses export.arxiv.org, sets a User-Agent, sleeps between
  requests, and SKIPS (does not crash on) any ID that 404s.

NOTE on licensing: arXiv papers are under a mix of licenses (many are NOT
Creative Commons). Do NOT commit the downloaded PDFs to a public repo. Commit
only papers.csv + this script and download at ingest time.

Usage (local):
    python scripts/download_papers.py --out ./data/papers

Usage (Databricks notebook, into a UC Volume):
    %run is not needed; just call the function with a Volume path:
    download_all("/Volumes/main/rag_demo/docs")
"""
from __future__ import annotations

import argparse
import csv
import time
import urllib.error
import urllib.request
from pathlib import Path

ARXIV_PDF = "https://export.arxiv.org/pdf/{arxiv_id}.pdf"
USER_AGENT = "rag-doc-qa-portfolio/1.0 (mailto:ammarasdaque@gmail.com)"
SLEEP_SECONDS = 3.0  # arXiv asks for a few seconds between bulk requests


def _papers_csv_path() -> Path:
    # papers.csv sits one level up from this script (project root)
    return Path(__file__).resolve().parent.parent / "papers.csv"


def read_papers(csv_path: Path | None = None) -> list[dict]:
    csv_path = csv_path or _papers_csv_path()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def download_one(paper: dict, out_dir: Path) -> bool:
    arxiv_id = paper["arxiv_id"].strip()
    short = paper["short_name"].strip()
    dest = out_dir / f"{short}__{arxiv_id}.pdf"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists): {dest.name}")
        return True

    url = ARXIV_PDF.format(arxiv_id=arxiv_id)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            print(f"  WARN not a PDF for {arxiv_id} (got {len(data)} bytes) — skipping")
            return False
        dest.write_bytes(data)
        print(f"  saved: {dest.name} ({len(data)//1024} KB)")
        return True
    except urllib.error.HTTPError as e:
        print(f"  WARN HTTP {e.code} for {arxiv_id} — skipping")
    except Exception as e:  # noqa: BLE001 - best-effort downloader
        print(f"  WARN failed {arxiv_id}: {e} — skipping")
    return False


def download_all(out: str, csv_path: str | None = None) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers = read_papers(Path(csv_path) if csv_path else None)

    ok, failed = 0, []
    for i, paper in enumerate(papers, start=1):
        print(f"[{i}/{len(papers)}] {paper['arxiv_id']} {paper['short_name']}")
        if download_one(paper, out_dir):
            ok += 1
        else:
            failed.append(paper["arxiv_id"])
        time.sleep(SLEEP_SECONDS)

    print(f"\nDone. {ok}/{len(papers)} downloaded into {out_dir}")
    if failed:
        print(f"Failed/skipped IDs: {failed}")
    return {"downloaded": ok, "total": len(papers), "failed": failed}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download arXiv DL paper corpus.")
    ap.add_argument("--out", default="./data/papers", help="output directory")
    ap.add_argument("--csv", default=None, help="path to papers.csv (optional)")
    args = ap.parse_args()
    download_all(args.out, args.csv)
