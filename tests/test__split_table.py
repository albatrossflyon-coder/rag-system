"""Card 2144: test _split_table() in src/ingestion/semantic_chunker.py.

Tests the table-splitting function directly, covering each branch.
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import SemanticChunker


class TestSplitTable(unittest.TestCase):
    """Split an oversized table by rows, repeating its header in each piece."""

    def test_normal_split(self):
        """Normal table that exceeds chunk_size gets split; header repeated."""
        chunker = SemanticChunker(chunk_size=30, overlap=5)
        table = (
            "| A | B |\n"
            "|---|---|\n"
            "| 1 | 2 |\n"
            "| 3 | 4 |\n"
            "| 5 | 6 |\n"
            "| 7 | 8 |\n"
        )
        pieces = chunker._split_table(table, 0)
        self.assertGreater(len(pieces), 1)
        for p, _ in pieces:
            self.assertIn("| A | B |", p)
        joined = "".join(p for p, _ in pieces)
        for row in ["| 1 | 2 |", "| 3 | 4 |", "| 5 | 6 |", "| 7 | 8 |"]:
            self.assertEqual(joined.count(row), 1)

    def test_empty_input(self):
        """Empty string returns empty list."""
        chunker = SemanticChunker(chunk_size=50, overlap=5)
        self.assertEqual(chunker._split_table("", 0), [])

    def test_none_input(self):
        """None input returns empty list without crashing."""
        chunker = SemanticChunker(chunk_size=50, overlap=5)
        self.assertEqual(chunker._split_table(None, 0), [])

    def test_header_only_no_rows(self):
        """Table with header+separator but no data rows stays together."""
        chunker = SemanticChunker(chunk_size=50, overlap=5)
        table = "| A | B |\n|---|---|\n"
        pieces = chunker._split_table(table, 0)
        self.assertEqual(len(pieces), 1)
        self.assertIn("| A | B |", pieces[0][0])

    def test_broken_table_no_separator(self):
        """Table missing separator row keeps its rows together with header repeated."""
        chunker = SemanticChunker(chunk_size=50, overlap=5)
        table = "| Col A | Col B |\n| row one | row two |\n| row three | row four |\n"
        pieces = chunker._split_table(table, 0)
        for p, _ in pieces:
            self.assertIn("| Col A | Col B |", p)
        joined = "".join(p for p, _ in pieces)
        self.assertIn("| row one | row two |", joined)
        self.assertIn("| row three | row four |", joined)

    def test_single_row_wider_than_chunk(self):
        """A single row wider than chunk_size is emitted unsplit (can't be cut)."""
        chunker = SemanticChunker(chunk_size=10, overlap=2)
        table = "| A | B |\n|---|---|\n| verylongdata | x |"
        pieces = chunker._split_table(table, 0)
        self.assertGreaterEqual(len(pieces), 1)
        joined = "".join(p for p, _ in pieces)
        self.assertIn("| A | B |", joined)
        self.assertIn("| verylongdata | x |", joined)

    def test_start_offsets_increase(self):
        """The returned start offsets move forward through the table."""
        chunker = SemanticChunker(chunk_size=30, overlap=5)
        table = (
            "| A | B |\n"
            "|---|---|\n"
            "| 1 | 2 |\n"
            "| 3 | 4 |\n"
            "| 5 | 6 |\n"
            "| 7 | 8 |\n"
        )
        pieces = chunker._split_table(table, 100)
        starts = [s for _, s in pieces]
        self.assertEqual(starts[0], 100)
        for i in range(1, len(starts)):
            self.assertGreater(starts[i], starts[i - 1])

    def test_single_line_table(self):
        """A table with only one line (no rows) is returned unchanged."""
        chunker = SemanticChunker(chunk_size=50, overlap=5)
        table = "| only |"
        pieces = chunker._split_table(table, 7)
        self.assertEqual(pieces, [("| only |", 7)])

    def test_small_table_kept_whole(self):
        """A table that fits within chunk_size is returned as one piece."""
        chunker = SemanticChunker(chunk_size=100, overlap=5)
        table = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
        pieces = chunker._split_table(table, 0)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0][0], table)


if __name__ == "__main__":
    unittest.main()
