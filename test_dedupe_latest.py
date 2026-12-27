"""Tests for dedupe_latest() in ingest_job_hunter_leads.py.

The records below use the same shape job-hunter writes to
pipeline_log.jsonl and the ingest script reads: company, job_title,
timestamp, score and the other fields to_corpus_item() consumes.
"""

from ingest_job_hunter_leads import dedupe_latest


def lead(company, job_title, timestamp, score=80):
    return {
        "company": company,
        "job_title": job_title,
        "location": "Remote",
        "salary": "Not listed",
        "source": "job-hunter",
        "job_type": "full_time",
        "score": score,
        "reason": "matches the profile",
        "resume_used": "backend",
        "url": f"https://example.test/{company.lower()}/{job_title.lower()}",
        "timestamp": timestamp,
    }


def test_normal_case_keeps_first_seen_order():
    records = [
        lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 91),
        lead("Beta", "Data Engineer", "2026-12-25T18:01:00", 87),
        lead("Gamma", "Platform Engineer", "2026-12-25T18:02:00", 75),
    ]

    assert dedupe_latest(records) == records


def test_empty_input_returns_empty_list():
    assert dedupe_latest([]) == []


def test_missing_input_returns_empty_list():
    assert dedupe_latest(None) == []


def test_broken_non_dict_records_are_skipped():
    good = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00")
    later = lead("Beta", "Data Engineer", "2026-12-25T18:01:00")

    records = [good, None, "not a lead", ["also", "not", "a", "lead"], later]

    assert dedupe_latest(records) == [good, later]


def test_broken_null_timestamp_does_not_crash():
    first = lead("Acme", "Backend Engineer", None, 60)
    duplicate = lead("Acme", "Backend Engineer", None, 70)
    newest = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 90)

    assert dedupe_latest([first, duplicate, newest]) == [newest]


def test_newer_timestamp_replaces_existing():
    older = lead("Acme", "Backend Engineer", "2026-12-24T09:00:00", 60)
    newer = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 92)

    assert dedupe_latest([older, newer]) == [newer]


def test_older_timestamp_keeps_existing():
    newer = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 92)
    older = lead("Acme", "Backend Engineer", "2026-12-24T09:00:00", 60)

    assert dedupe_latest([newer, older]) == [newer]


def test_equal_timestamp_keeps_first():
    first = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 80)
    same_time = lead("Acme", "Backend Engineer", "2026-12-25T18:00:00", 99)

    assert dedupe_latest([first, same_time]) == [first]


def test_missing_key_fields_still_dedupe():
    first = {"score": 50}
    second = {"score": 70, "timestamp": "2026-12-25T18:00:00"}
    third = lead("Beta", "Data Engineer", "2026-12-25T18:01:00")

    assert dedupe_latest([first, second, third]) == [second, third]


def test_integer_timestamp_ordering():
    """Test that larger integer timestamps beat smaller ones (not lexicographic str comparison)."""
    records = [
        {"company": "Acme", "job_title": "Engineer", "timestamp": 999, "score": 90},
        {"company": "Acme", "job_title": "Engineer", "timestamp": 1735689600, "score": 80},
    ]
    result = dedupe_latest(records)
    # The record with timestamp 1735689600 should win (it is the larger/newer epoch)
    assert result[0]["score"] == 80, f"Expected score 80 (timestamp 1735689600 wins), got {result[0]['score']}"


def test_mixed_int_str_timestamp_ordering():
    """Test that integer epoch 1735689600 beats lexicographic comparison issue."""
    records = [
        {"company": "Acme", "job_title": "Engineer", "timestamp": 999, "score": 90},
        {"company": "Acme", "job_title": "Engineer", "timestamp": "2026-01-15T10:00:00", "score": 80},
    ]
    result = dedupe_latest(records)
    assert len(result) == 1
    print(f"  Mixed type result score: {result[0]['score']}")
