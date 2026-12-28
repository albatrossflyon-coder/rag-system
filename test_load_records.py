#!/usr/bin/env python
"""Test load_records() in ingest_job_hunter_leads.py"""

import sys
sys.path.insert(0, '.')

import json
import tempfile
from pathlib import Path
from ingest_job_hunter_leads import load_records, dedupe_latest


def test_load_records_normal_case():
    """Normal case: valid JSON dict records (the real data callers send)"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        f.write('{"company": "Acme", "job_title": "Engineer", "timestamp": "2024-01-01", "score": 95}\n')
        f.write('{"company": "Beta", "job_title": "Manager", "timestamp": "2024-01-02", "score": 88}\n')
        tmp = f.name
    try:
        records = load_records(Path(tmp))
        assert len(records) == 2, f"Expected 2 records, got {len(records)}"
        assert all(isinstance(r, dict) for r in records), "All records must be dicts"
        print(f"  PASS: normal case - got {len(records)} dict records")
    finally:
        Path(tmp).unlink()


def test_load_records_empty_file():
    """Empty input: empty file"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        f.write('')
        tmp = f.name
    try:
        records = load_records(Path(tmp))
        assert len(records) == 0, f"Expected 0 records, got {len(records)}"
        print(f"  PASS: empty file - got {len(records)} records")
    finally:
        Path(tmp).unlink()


def test_load_records_broken_json():
    """Broken input: lines with invalid JSON (should be skipped)"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        f.write('{"company": "Acme", "job_title": "Engineer", "score": 90}\n')
        f.write('this is not json\n')
        f.write('{"company": "Beta", "job_title": "Manager", "score": 85}\n')
        tmp = f.name
    try:
        records = load_records(Path(tmp))
        assert len(records) == 2, f"Expected 2 records (broken JSON skipped), got {len(records)}"
        assert all(isinstance(r, dict) for r in records), "All records must be dicts"
        print(f"  PASS: broken JSON - got {len(records)} records (broken lines skipped)")
    finally:
        Path(tmp).unlink()


def test_load_records_empty_lines():
    """Empty lines branch: file with only empty/whitespace lines"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        f.write('\n')
        f.write('   \n')
        f.write('\n')
        tmp = f.name
    try:
        records = load_records(Path(tmp))
        assert len(records) == 0, f"Expected 0 records, got {len(records)}"
        print(f"  PASS: empty lines - got {len(records)} records")
    finally:
        Path(tmp).unlink()


def test_load_records_non_dict_json():
    """Non-dict JSON input: valid JSON but not a dict (e.g., null, [], "string", 42).
    load_records() promises list[dict] and downstream dedupe_latest calls .get() on each record,
    so non-dict values must be silently skipped to avoid crashes."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        f.write('null\n')                    # valid JSON, but None (not a dict)
        f.write('[1, 2, 3]\n')               # valid JSON, but a list (not a dict)
        f.write('{"company": "Acme", "job_title": "Engineer", "score": 90}\n')  # valid dict lead
        f.write('{"company": "Beta", "job_title": "Manager", "score": 88}\n')      # valid dict lead
        tmp = f.name
    try:
        records = load_records(Path(tmp))
        # Only the 2 dict leads should be returned; null and [1,2,3] must be skipped
        assert len(records) == 2, f"Expected 2 records (non-dict skipped), got {len(records)}"
        assert all(isinstance(r, dict) for r in records), "All records must be dicts"
        # Also verify downstream dedupe_latest works without crash
        deduped = dedupe_latest(records)
        assert len(deduped) == 2, f"dedupe_latest expected 2 records, got {len(deduped)}"
        print(f"  PASS: non-dict JSON - got {len(records)} dict records, dedupe_latest OK")
    finally:
        Path(tmp).unlink()


if __name__ == '__main__':
    print("Testing load_records() branches...")
    test_load_records_normal_case()
    test_load_records_empty_file()
    test_load_records_broken_json()
    test_load_records_empty_lines()
    test_load_records_non_dict_json()
    print("\nAll tests passed!")
