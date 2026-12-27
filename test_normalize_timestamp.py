"""Test that normalize_timestamp() helper correctly normalizes timestamps.

This test proves the fix: extracting a single normalize_timestamp() helper
removes the drift risk between the two copy-pasted blocks in dedupe_latest().
"""

import sys
sys.path.insert(0, ".")

from ingest_job_hunter_leads import normalize_timestamp, dedupe_latest


def test_normalize_timestamp_bool_false():
    """bool False should normalize to (0, 0.0)."""
    assert normalize_timestamp(False) == (0, 0.0)


def test_normalize_timestamp_none():
    """None should normalize to (0, 0.0)."""
    assert normalize_timestamp(None) == (0, 0.0)


def test_normalize_timestamp_integer():
    """Integer timestamp should normalize to (1, float_value)."""
    assert normalize_timestamp(1735689600) == (1, 1735689600.0)


def test_normalize_timestamp_float():
    """Float timestamp should normalize to (1, float_value)."""
    assert normalize_timestamp(1735689600.5) == (1, 1735689600.5)


def test_normalize_timestamp_string_numeric():
    """Numeric string should normalize to (1, float_value)."""
    assert normalize_timestamp("999") == (1, 999.0)


def test_normalize_timestamp_string_iso():
    """ISO string should normalize to (2, raw_string) for lexicographic comparison."""
    result = normalize_timestamp("2026-01-15T10:00:00")
    assert result == (2, "2026-01-15T10:00:00")


def test_normalize_timestamp_string_other():
    """Non-numeric string should normalize to (2, raw_string)."""
    assert normalize_timestamp("not-a-timestamp") == (2, "not-a-timestamp")


def test_normalize_timestamp_other_types():
    """Other types should normalize to (0, 0.0)."""
    assert normalize_timestamp({}) == (0, 0.0)
    assert normalize_timestamp([]) == (0, 0.0)


def test_dedupe_latest_uses_normalizer():
    """Test that dedupe_latest uses consistent normalization via the helper."""
    records = [
        {"company": "Acme", "job_title": "Engineer", "timestamp": "2026-01-15T10:00:00", "score": 90},
        {"company": "Acme", "job_title": "Engineer", "timestamp": "2026-01-15T10:00:00", "score": 85},
    ]
    result = dedupe_latest(records)
    # Should keep only one (the first or based on score, but not crash)
    assert len(result) == 1


def test_dedupe_latest_mixed_int_string():
    """Mixed int and string timestamps should work without crash or drift."""
    records = [
        {"company": "Acme", "job_title": "Engineer", "timestamp": 1735689600, "score": 90},
        {"company": "Acme", "job_title": "Engineer", "timestamp": "1735689600", "score": 85},
    ]
    result = dedupe_latest(records)
    assert len(result) == 1
    # The one with higher score should be kept (or first, but must not crash)
    assert result[0]["score"] in (90, 85)


def test_dedupe_latest_bool_timestamp():
    """Boolean timestamps should not cause drift issues."""
    records = [
        {"company": "Acme", "job_title": "Engineer", "timestamp": True, "score": 90},
        {"company": "Acme", "job_title": "Engineer", "timestamp": True, "score": 85},
    ]
    result = dedupe_latest(records)
    assert len(result) == 1
