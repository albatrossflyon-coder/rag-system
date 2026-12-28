"""Card 2152: unit tests for _table_spans() in src/ingestion/semantic_chunker.py."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.semantic_chunker import SemanticChunker


class TableSpansTests(unittest.TestCase):
    def setUp(self):
        self.chunker = SemanticChunker(chunk_size=1024, overlap=100)

    def test_normal_table_returns_its_span(self):
        text = (
            "| Line item | FY2023 | FY2024 |\n"
            "|---|---|---|\n"
            "| Revenue | 120.0 | 132.0 |\n"
            "| Net income | 20.3 | 22.3 |\n"
        )
        spans = self.chunker._table_spans(text)
        self.assertEqual(len(spans), 1)
        # The span ends at the last row's content, before its trailing newline.
        self.assertEqual(spans[0], (0, len(text) - 1))

    def test_empty_input_returns_empty(self):
        self.assertEqual(self.chunker._table_spans(""), [])

    def test_missing_input_does_not_crash(self):
        self.assertEqual(self.chunker._table_spans(None), [])

    def test_broken_input_no_separator_row(self):
        text = "| Col A | Col B |\n| row one | row two |\n"
        self.assertEqual(self.chunker._table_spans(text), [])

    def test_pipe_inside_heading_does_not_start_table(self):
        # "## Col A | Col B" has a pipe but its next line is not a separator row.
        text = "## Col A | Col B\nplain paragraph\n"
        self.assertEqual(self.chunker._table_spans(text), [])

    def test_table_then_plain_text(self):
        text = "| a | b |\n|---|---|\n| 1 | 2 |\nMore text here\n"
        spans = self.chunker._table_spans(text)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0], (0, 29))

    def test_two_tables_separated_by_blank_line(self):
        text = (
            "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
            "| c | d |\n|---|---|\n| 3 | 4 |\n"
        )
        spans = self.chunker._table_spans(text)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0], (0, 29))
        self.assertEqual(spans[1], (31, 60))

    def test_header_with_pipe_then_non_matching_separator(self):
        text = "| a | b |\nnot a separator\n| 1 | 2 |\n"
        self.assertEqual(self.chunker._table_spans(text), [])

    def test_table_ends_at_blank_line(self):
        text = "| a | b |\n|---|---|\n| 1 | 2 |\n\n| c | d |\n"
        spans = self.chunker._table_spans(text)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0], (0, 29))

    def test_table_ends_at_row_without_pipe(self):
        text = "| a | b |\n|---|---|\n| 1 | 2 |\nnot a row\n| 3 | 4 |\n"
        spans = self.chunker._table_spans(text)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0], (0, 29))


if __name__ == "__main__":
    unittest.main()
