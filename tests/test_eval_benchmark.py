import sys
sys.path.insert(0, '.')
from eval_benchmark import _source_matches
from pathlib import Path

def test_source_matches_false_positive():
    """_source_matches should not match when filename appears as substring of another file."""
    expected = Path("data/corpus/mcp-protocol.md").name  # "mcp-protocol.md"
    # retrieved source is a different file that contains the substring
    retrieved = "data/corpus/other-mcp-protocol.md"
    # Current buggy behavior: substring match returns True
    # After fix: exact filename match returns False
    assert _source_matches(expected, retrieved) is False, \
        "Expected False but got True (false positive substring match)"

def test_source_matches_true():
    """_source_matches should match when filenames are exactly the same."""
    expected = Path("data/corpus/mcp-protocol.md").name
    retrieved = "data/corpus/mcp-protocol.md"
    assert _source_matches(expected, retrieved) is True

def test_source_matches_different():
    """_source_matches should return False for completely different files."""
    expected = Path("data/corpus/mcp-protocol.md").name
    retrieved = "data/corpus/superintendent-mcp.md"
    assert _source_matches(expected, retrieved) is False
