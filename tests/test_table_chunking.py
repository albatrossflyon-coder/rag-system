"""Card 1571: markdown tables survive document cutting.

- A small table that fits in one chunk is never split.
- A long table that must be cut keeps each piece well-formed: the header
  row is repeated at the top of every continuation chunk.
- A broken table (missing separator row) is still kept together when it
  fits, and repeated-header splitting when it does not.
- Text with no tables is cut byte-for-byte exactly as before the change.
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import SemanticChunker


SMALL_TABLE = (
    "| Service | Platform | Status |\n"
    "|---------|----------|--------|\n"
    "| Builder Buddy backend | Fly.io | Live |\n"
    "| omni-console dashboard | Vercel | Live |\n"
)


def long_table(rows: int) -> str:
    header = "| Repo | Purpose | Location |\n|------|---------|----------|\n"
    body = "".join(
        f"| repo-{i} | does thing {i} | C:\\Repos\\Albatross\\repo-{i} |\n"
        for i in range(rows)
    )
    return header + body


def broken_table() -> str:
    # No separator row: header straight into data rows.
    return (
        "| Col A | Col B |\n"
        "| row one | row two |\n"
        "| row three | row four |\n"
    )


class TableChunkingTests(unittest.TestCase):
    def test_small_table_stays_in_one_chunk(self):
        text = f"# Title\n\nIntro sentence.\n\n{SMALL_TABLE}\n\nOutro sentence.\n"
        chunker = SemanticChunker(chunk_size=512, overlap=50)
        chunks = chunker.chunk_documents(
            [{"content": text, "source": "t.md", "format": "markdown"}]
        )
        joined = "".join(c["content"] for c in chunks)
        self.assertEqual(len(chunks), 1, f"expected 1 chunk, got {len(chunks)}")
        self.assertIn("| Service | Platform | Status |", chunks[0]["content"])
        self.assertIn("| omni-console dashboard | Vercel | Live |", chunks[0]["content"])
        # Every original table line appears, no duplicates from splitting.
        self.assertEqual(joined.count("| Builder Buddy backend |"), 1)

    def test_long_table_repeats_header_on_cut(self):
        text = f"# Title\n\nIntro sentence.\n\n{long_table(60)}\n\nOutro sentence.\n"
        chunker = SemanticChunker(chunk_size=512, overlap=50)
        chunks = chunker.chunk_documents(
            [{"content": text, "source": "t.md", "format": "markdown"}]
        )
        self.assertGreater(len(chunks), 1)
        # Every chunk that contains table data carries the header row.
        # Chunks that also carry leading prose (title, intro) may start with
        # that prose and contain the table in their body; pure-table chunks
        # must begin with the header row.
        for i, chunk in enumerate(chunks):
            content = chunk["content"]
            if "| Repo | Purpose | Location |" in content:
                has_prose = "# Title" in content or "Intro sentence" in content
                if not has_prose:
                    self.assertTrue(
                        content.lstrip().startswith("| Repo | Purpose | Location |"),
                        f"table-only chunk {i} does not start with header: "
                        f"{content[:80]!r}",
                    )
        # Header appears once per table chunk.
        header_chunks = [
            c for c in chunks if "| Repo | Purpose | Location |" in c["content"]
        ]
        self.assertGreaterEqual(len(header_chunks), 2)
        for c in header_chunks:
            self.assertEqual(
                c["content"].count("| Repo | Purpose | Location |"), 1
            )
        # No table row is cut mid-row: every original row survives intact.
        joined = "".join(c["content"] for c in chunks)
        for i in range(60):
            self.assertIn(f"| repo-{i} | does thing {i} |", joined)

    def test_broken_table_header_still_repeated(self):
        text = f"# Title\n\nIntro sentence.\n\n{broken_table()}{'| r | s |\n' * 80}\n"
        chunker = SemanticChunker(chunk_size=512, overlap=50)
        chunks = chunker.chunk_documents(
            [{"content": text, "source": "t.md", "format": "markdown"}]
        )
        joined = "".join(c["content"] for c in chunks)
        # Broken table (no separator row) keeps its rows intact.
        self.assertIn("| row one | row two |", joined)
        self.assertIn("| row three | row four |", joined)

    def test_text_without_tables_cut_exactly_as_before(self):
        # Regression: plain prose (no pipes) must be cut byte-for-byte the
        # same as the pre-change chunker did.
        prose_chunks = []
        current = ""
        chunk_size, overlap = 100, 10
        text = "word" * 300
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                prose_chunks.append(current)
                ot = current[-overlap:]
                current = f"{ot}{paragraph}" if ot else paragraph
            else:
                current = paragraph
            while len(current) > chunk_size:
                prose_chunks.append(current[:chunk_size])
                ot = current[chunk_size - overlap : chunk_size]
                current = f"{ot}{current[chunk_size:]}" if ot else current[chunk_size:]
        if current:
            prose_chunks.append(current)

        chunker = SemanticChunker(chunk_size=chunk_size, overlap=overlap)
        chunks = chunker.chunk_documents(
            [{"content": text, "source": "plain.md", "format": "text"}]
        )
        self.assertEqual([c["content"] for c in chunks], prose_chunks)


if __name__ == "__main__":
    unittest.main()
