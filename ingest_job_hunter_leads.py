"""Ingest scored leads from job-hunter's pipeline_log.jsonl into the RAG corpus.

Usage:
    python ingest_job_hunter_leads.py [--min-score 70] [--source path/to/pipeline_log.jsonl]

Writes data/corpus/job-hunter-leads.json — one JSON object per lead (deduped by
company+title, keeping the most recent scoring run), in the {text, metadata}
shape CorpusLoader.load_json() expects.
"""

import argparse
import json
from pathlib import Path

DEFAULT_SOURCE = Path(r"C:\Repos\job-hunter\pipeline_log.jsonl")
OUTPUT_PATH = Path(__file__).parent / "data" / "corpus" / "job-hunter-leads.json"


def load_records(source: Path) -> list[dict]:
    records = []
    with source.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    records.append(parsed)
            except json.JSONDecodeError:
                continue
    return records


def dedupe_latest(records: list[dict]) -> list[dict]:
    latest: dict[tuple[str, str], dict] = {}
    for record in records or []:
        if not isinstance(record, dict):
            continue
        key = (record.get("company", ""), record.get("job_title", ""))
        existing = latest.get(key)
        raw = record.get("timestamp")
        if isinstance(raw, bool) or raw is None:
            timestamp = (0, 0.0)
        elif isinstance(raw, (int, float)):
            timestamp = (1, float(raw))
        elif isinstance(raw, str):
            try:
                timestamp = (1, float(raw))          # "999" -> 999.0, ordered numerically
            except ValueError:
                timestamp = (2, raw)                 # ISO strings: lexicographic among themselves
        else:
            timestamp = (0, 0.0)
        existing_raw = existing.get("timestamp") if existing else None
        if isinstance(existing_raw, bool) or existing_raw is None:
            existing_ts = (0, 0.0)
        elif isinstance(existing_raw, (int, float)):
            existing_ts = (1, float(existing_raw))
        elif isinstance(existing_raw, str):
            try:
                existing_ts = (1, float(existing_raw))
            except ValueError:
                existing_ts = (2, existing_raw)
        else:
            existing_ts = (0, 0.0)
        if existing is None or timestamp > existing_ts:
            latest[key] = record
    return list(latest.values())


def to_corpus_item(record: dict) -> dict:
    lines = [
        f"Job: {record.get('job_title', 'Unknown')}",
        f"Company: {record.get('company', 'Unknown')}",
        f"Location: {record.get('location', 'Not listed')}",
        f"Salary: {record.get('salary', 'Not listed')}",
        f"Source: {record.get('source', 'unknown')}",
        f"Job type: {record.get('job_type', 'unknown')}",
        f"Score: {record.get('score', 'n/a')}/100",
        f"Scoring rationale: {record.get('reason', '')}",
        f"Resume routed: {record.get('resume_used', 'n/a')}",
        f"Apply URL: {record.get('url', 'n/a')}",
        f"Scored on: {record.get('timestamp', 'unknown')}",
    ]
    text = "\n".join(lines)
    metadata = {
        "company": record.get("company"),
        "job_title": record.get("job_title"),
        "score": record.get("score"),
        "url": record.get("url"),
        "timestamp": record.get("timestamp"),
    }
    return {"text": text, "metadata": metadata}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-score", type=int, default=70)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()

    records = load_records(args.source)
    records = dedupe_latest(records)
    records = [r for r in records if isinstance(r.get("score"), (int, float)) and r["score"] >= args.min_score]
    records.sort(key=lambda r: r["score"], reverse=True)

    items = [to_corpus_item(r) for r in records]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} leads (score >= {args.min_score}) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
