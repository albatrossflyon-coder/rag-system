#!/usr/bin/env python3
"""Fetch a small set of real, already-public job postings for the public demo corpus.

Hits RemoteOK and Remotive's public, no-auth, no-scraping-required JSON APIs directly.
Writes to data/corpus-demo/ -- kept completely separate from data/corpus/ (Chris's real,
private job-search data). Anyone hitting the /demo/* API endpoints only ever sees this
corpus, never the personal one.
"""

import json
from pathlib import Path

import httpx

DEST = Path(__file__).resolve().parent / "data" / "corpus-demo"
MAX_PER_SOURCE = 15


def fetch_remoteok() -> list[dict]:
    r = httpx.get(
        "https://remoteok.com/api",
        headers={"User-Agent": "Mozilla/5.0 (rag-system public demo)"},
        timeout=15,
    )
    leads = []
    for job in r.json():
        if not isinstance(job, dict) or "position" not in job:
            continue
        text = (
            f"Job: {job.get('position', '')}\n"
            f"Company: {job.get('company', 'Unknown')}\n"
            f"Location: {job.get('location', 'Remote') or 'Remote'}\n"
            f"Tags: {', '.join(job.get('tags') or [])}\n"
            f"URL: {job.get('url', '')}\n\n"
            f"{job.get('description', '') or ''}"
        )
        leads.append({"text": text, "metadata": {"source": "remoteok", "company": job.get("company", "Unknown")}})
        if len(leads) >= MAX_PER_SOURCE:
            break
    return leads


def fetch_remotive() -> list[dict]:
    r = httpx.get(
        "https://remotive.com/api/remote-jobs",
        params={"category": "software-dev", "limit": MAX_PER_SOURCE},
        timeout=15,
    )
    leads = []
    for job in r.json().get("jobs", []):
        text = (
            f"Job: {job.get('title', '')}\n"
            f"Company: {job.get('company_name', 'Unknown')}\n"
            f"Location: {job.get('candidate_required_location', 'Remote') or 'Remote'}\n"
            f"Salary: {job.get('salary', 'Not listed') or 'Not listed'}\n"
            f"URL: {job.get('url', '')}\n\n"
            f"{job.get('description', '') or ''}"
        )
        leads.append({"text": text, "metadata": {"source": "remotive", "company": job.get("company_name", "Unknown")}})
    return leads


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    leads = fetch_remoteok() + fetch_remotive()
    if not leads:
        raise RuntimeError("No public postings fetched -- check network access before writing an empty demo corpus.")

    out_path = DEST / "public-jobs-demo.json"
    out_path.write_text(json.dumps(leads, indent=2), encoding="utf-8")
    print(f"Wrote {len(leads)} public postings to {out_path}")


if __name__ == "__main__":
    main()
