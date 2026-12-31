"""Card 5874: overlap text must keep a separator before the next block.

When a chunk is flushed and a new one is started, the overlap tail of the
previous chunk used to be joined straight onto the next block, so a heading
ended up glued to the paragraph after it ("# NextBeta sentence two.").
"""

import unittest

from src.ingestion import SemanticChunker


def glued(first, second):
    """The two fragments joined with no whitespace in between."""
    return f"{first}{second}"


class ChunkOverlapSeparatorTests(unittest.TestCase):
    """Regression tests for the missing separator after overlap text."""

    def _chunks(self, doc, chunk_size=100, overlap=10):
        chunker = SemanticChunker(chunk_size=chunk_size, overlap=overlap)
        return chunker.chunk_documents([
            {"content": doc, "source": "test", "metadata": {}}
        ])

    def test_heading_not_glued_to_paragraph(self):
        """'# Next' and 'Beta sentence two.' must never merge into '# NextBeta'."""
        doc = (
            "# Intro\n\n"
            + "Alpha sentence one. " * 4
            + "\n\n# Next\n\n"
            + "Beta sentence two. " * 4
        )
        chunks = self._chunks(doc)
        self.assertTrue(chunks, "chunking returned no chunks")
        for chunk in chunks:
            content = chunk["content"]
            self.assertNotIn(
                glued("# Next", "Beta"),
                content,
                f"heading glued to the paragraph after it: {content!r}",
            )
            # "Beta sentence two." must stay separated from "# Next" by
            # whitespace or a newline.
            index = content.find("# Next")
            if index != -1:
                tail = content[index + len("# Next"):]
                if tail:
                    self.assertTrue(
                        tail[0].isspace(),
                        f"no separator between '# Next' and what follows: {content!r}",
                    )
        everything = "".join(chunk["content"] for chunk in chunks)
        self.assertIn("Beta sentence two.", everything)
        self.assertIn("# Next", everything)

    def test_plain_paragraphs_not_glued(self):
        """Overlap > 0 must not glue the last word of paragraph 1 onto the
        first word of paragraph 2."""
        para1 = "Para one words words words words words words. " * 3
        para2 = "Para two words words words words words words. " * 3
        doc = f"{para1}\n\n{para2}"
        chunks = self._chunks(doc)
        self.assertTrue(chunks, "chunking returned no chunks")
        for chunk in chunks:
            self.assertNotIn(
                glued("words.", "Para"),
                chunk["content"],
                f"paragraph 1 glued onto paragraph 2: {chunk['content']!r}",
            )
            self.assertNotIn(
                glued("words.", "words"),
                chunk["content"],
                f"two words glued together: {chunk['content']!r}",
            )
        everything = "".join(chunk["content"] for chunk in chunks)
        self.assertIn("Para two words", everything)

    def test_overlap_zero_unchanged(self):
        """overlap=0 takes the no-overlap path and must behave as before."""
        doc = (
            "# Intro\n\n"
            + "Alpha sentence one. " * 4
            + "\n\n# Next\n\n"
            + "Beta sentence two. " * 4
        )
        chunks = self._chunks(doc, overlap=0)
        self.assertTrue(chunks, "chunking returned no chunks")
        for chunk in chunks:
            self.assertNotIn(
                glued("# Next", "Beta"),
                chunk["content"],
                f"heading glued to the paragraph after it: {chunk['content']!r}",
            )
        # No overlap at all: no chunk carries the tail of the previous one.
        self.assertEqual(len(chunks), 2, f"unexpected chunk count: {chunks}")
        self.assertTrue(chunks[0]["content"].startswith("# Intro"))
        self.assertTrue(chunks[1]["content"].startswith("Beta sentence two."))

    def test_overlap_ending_in_whitespace_adds_no_double_separator(self):
        """When the overlap tail already ends in whitespace nothing is added."""
        # The chunk boundary falls on a space, so the overlap ends with one.
        doc = "word here " * 30
        chunks = self._chunks(doc, chunk_size=60, overlap=10)
        self.assertTrue(chunks, "chunking returned no chunks")
        for chunk in chunks:
            self.assertNotIn("  ", chunk["content"],
                             f"double separator inserted: {chunk['content']!r}")

    def test_chunk_content_still_fits_chunk_size(self):
        """The separator must not push a chunk far past chunk_size."""
        doc = (
            "# Intro\n\n"
            + "Alpha sentence one. " * 4
            + "\n\n# Next\n\n"
            + "Beta sentence two. " * 4
        )
        chunk_size = 100
        chunks = self._chunks(doc, chunk_size=chunk_size, overlap=10)
        for chunk in chunks:
            self.assertLessEqual(
                len(chunk["content"]),
                chunk_size + len("\n\n"),
                f"chunk too long: {chunk['content']!r}",
            )


if __name__ == "__main__":
    unittest.main()
