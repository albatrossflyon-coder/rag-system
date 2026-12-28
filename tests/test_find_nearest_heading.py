"""Card 2479: tests for SemanticChunker._find_nearest_heading.

Cover: the normal case, empty/missing input, broken input, and each branch
that changes the answer.  Use input shaped like what the caller sends.
"""

import pytest

from src.ingestion.semantic_chunker import SemanticChunker


def _headings(*items):
    """Build heading dicts the way _extract_headings produces them.

    Args:
        items: pairs of (position: int, text: str)
    """
    result = []
    for pos, text in items:
        result.append({"level": 1, "text": text, "position": pos})
    return result


class TestFindNearestHeading:
    # ── 1. normal case ──────────────────────────────────────────────────────────

    def test_normal_nearest_before_position(self):
        """Chunk position falls between two headings: nearest is the earlier."""
        chunker = SemanticChunker()
        headings = _headings((0, "Introduction"), (50, "Methods"), (100, "Results"))
        assert chunker._find_nearest_heading(headings, 75) == "Methods"

    def test_nearest_is_highest_position_qualifying(self):
        """With several qualifying headings, the one with highest position wins."""
        chunker = SemanticChunker()
        headings = _headings((0, "A"), (10, "B"), (20, "C"))
        # All three qualify (positions 0, 10, 20 are all <= 20)
        # Nearest should be C (position 20 is the highest qualifying)
        assert chunker._find_nearest_heading(headings, 20) == "C"

    # ── 2. empty or missing input ──────────────────────────────────────────────

    def test_empty_headings_list_returns_none(self):
        """Empty list is not an error; it means no headings before this point."""
        chunker = SemanticChunker()
        assert chunker._find_nearest_heading([], 50) is None

    def test_none_headings_is_missing_input(self):
        """None is a missing-input signal, not an exception."""
        chunker = SemanticChunker()
        # _find_nearest_heading must not raise when passed None;
        # it should return None the same as an empty list does.
        assert chunker._find_nearest_heading(None, 50) is None

    # ── 3. broken input ────────────────────────────────────────────────────────

    def test_heading_missing_text_key_is_broken_input(self):
        """A heading dict without a 'text' key should not crash."""
        chunker = SemanticChunker()
        headings = [{"level": 1, "position": 5}]  # no 'text'
        # Should return None, not raise KeyError
        assert chunker._find_nearest_heading(headings, 10) is None

    # ── 4. branches that change the answer ─────────────────────────────────────

    def test_heading_after_position_does_not_qualify(self):
        """A heading whose position is after chunk_start_pos is ignored."""
        chunker = SemanticChunker()
        headings = _headings((100, "After"))
        assert chunker._find_nearest_heading(headings, 50) is None

    def test_heading_at_position_qualifies(self):
        """A heading exactly at chunk_start_pos is a valid candidate."""
        chunker = SemanticChunker()
        headings = _headings((50, "Exact"))
        assert chunker._find_nearest_heading(headings, 50) == "Exact"

    def test_heading_before_position_qualifies(self):
        """A heading before chunk_start_pos is a valid candidate."""
        chunker = SemanticChunker()
        headings = _headings((0, "Before"))
        assert chunker._find_nearest_heading(headings, 50) == "Before"

    def test_earlier_heading_replaced_by_nearer(self):
        """When a closer heading is found it replaces the previous nearest."""
        chunker = SemanticChunker()
        headings = _headings((0, "Old"), (60, "New"))
        # Chunk at position 70 is before New (60) so New should win
        # Chunk at position 30 is before Old (0) and after nothing... wait
        # Chunk at 30: Old qualifies (0 <= 30), New doesn't (60 !<= 30) → Old wins
        # Chunk at 55: Old qualifies (0 <= 55), New doesn't (60 !<= 55) → Old wins
        # Chunk at 65: Old qualifies (0 <= 65), New qualifies (60 <= 65, 60 > 0) → New wins
        assert chunker._find_nearest_heading(headings, 30) == "Old"
        assert chunker._find_nearest_heading(headings, 55) == "Old"
        assert chunker._find_nearest_heading(headings, 65) == "New"

    def test_position_before_first_heading_returns_none(self):
        """When chunk_start_pos is before every heading, no heading qualifies."""
        chunker = SemanticChunker()
        headings = _headings((50, "First"))
        assert chunker._find_nearest_heading(headings, 10) is None

    def test_position_after_last_heading_returns_last(self):
        """When chunk_start_pos is after every heading, the last heading wins."""
        chunker = SemanticChunker()
        headings = _headings((0, "First"), (50, "Last"))
        assert chunker._find_nearest_heading(headings, 200) == "Last"

    # ── 5. integration: via chunk_documents ────────────────────────────────────

    def test_chunk_documents_with_no_headings(self):
        """chunk_documents produces None heading when document has no headings."""
        doc = {"content": "Orphan text with no heading.", "source": "test.md"}
        chunks = SemanticChunker(chunk_size=50, overlap=0).chunk_documents([doc])
        assert all(c.get("heading") is None for c in chunks)

    def test_chunk_documents_heading_attribution(self):
        """The heading field in each chunk is correct."""
        doc = {
            "content": "# Title\n\nBody of title.\n\n## Section\n\nBody of section.",
            "source": "test.md",
        }
        chunks = SemanticChunker(chunk_size=30, overlap=0).chunk_documents([doc])
        headings = [c.get("heading") for c in chunks]
        assert headings[0] == "Title"  # first chunk starts at 0
        # The second chunk starts at/after the Section heading position
        section_chunks = [c for c in chunks if c["heading"] == "Section"]
        assert section_chunks, f"Expected Section chunks, got headings: {headings}"
