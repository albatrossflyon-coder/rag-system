"""Card 2094: one table row longer than the chunk limit is cut to fit.

The header plus a single data row can be over chunk_size. The row must be
cut into parts that fit next to the repeated header, and no character of the
row may be lost.
"""

from src.ingestion.semantic_chunker import SemanticChunker


def test_oversized_table_row_is_cut_to_fit():
    content = "| A | B |\n|---|---|\n| " + "x" * 250 + " |\n"
    chunks = SemanticChunker(200, 30).chunk_documents(
        [{"content": content, "source": "t.md", "format": "markdown"}]
    )
    assert len(chunks) > 1
    assert all(len(c["content"]) <= 200 for c in chunks), [
        len(c["content"]) for c in chunks
    ]
    assert sum(c["content"].count("x") for c in chunks) == 250
