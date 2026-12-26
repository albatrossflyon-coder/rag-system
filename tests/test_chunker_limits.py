"""Card 1695: chunker limits.

- A table whose first data row does not fit next to the header is emitted as
  one piece, never as a useless header-only piece.
- overlap >= chunk_size used to keep _split_text in its while loop for ever;
  it is now refused when the chunker is built, instead of hanging.
"""

import signal
import unittest
from contextlib import contextmanager

from src.ingestion.semantic_chunker import SemanticChunker


@contextmanager
def one_second_alarm():
    """Abort whatever runs inside after one second, so a hang fails the test."""

    def handler(signum, frame):
        raise TimeoutError("still running after 1s")

    previous = signal.signal(signal.SIGALRM, handler)
    signal.alarm(1)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@unittest.skipUnless(hasattr(signal, "SIGALRM"), "needs SIGALRM")
class ChunkerLimitTests(unittest.TestCase):
    def test_table_with_oversized_first_row_is_cut_to_fit(self):
        # Card 2094: a row that does not fit next to the header is cut into
        # pieces that each fit under chunk_size, repeating the header every
        # time, never as a useless header-only piece, and no data is lost.
        table = "| Service | Cost |\n| --- | --- |\n| Compute | $1,250.00 |"
        pieces = SemanticChunker(chunk_size=40, overlap=5)._split_text(table)
        self.assertGreater(len(pieces), 1, [p for p, _ in pieces])
        for piece, _ in pieces:
            self.assertLessEqual(len(piece), 40)
            self.assertIn("| Service | Cost |", piece)
        rows = [piece[0].split("| --- | --- |\n", 1)[1] for piece in pieces]
        self.assertEqual("".join(rows), "| Compute | $1,250.00 |")

    def test_overlap_equal_to_chunk_size_terminates(self):
        with one_second_alarm():
            with self.assertRaises(ValueError):
                SemanticChunker(chunk_size=20, overlap=20)._split_text("a" * 35)

    def test_overlap_larger_than_chunk_size_is_rejected(self):
        with self.assertRaises(ValueError):
            SemanticChunker(chunk_size=10, overlap=11)

    def test_negative_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            SemanticChunker(chunk_size=10, overlap=-1)

    def test_valid_overlap_still_cuts(self):
        with one_second_alarm():
            pieces = SemanticChunker(chunk_size=20, overlap=19)._split_text("a" * 35)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p) <= 20 for p, _ in pieces))


if __name__ == "__main__":
    unittest.main()
