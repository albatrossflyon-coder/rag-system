"""Tests for SemanticChunker heading and page_number provenance."""

from src.ingestion.semantic_chunker import SemanticChunker


def _doc(content, page=None):
    """Minimal document dict the chunker accepts."""
    return {"content": content, "source": "test.md", "page_number": page}


# ── 1. heading present ────────────────────────────────────────────────────────
def test_chunk_carries_nearest_heading():
    doc = _doc("# Introduction\n\nSome content under a section.")
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) > 0
    assert chunks[0]["heading"] == "Introduction"


# ── 2. no heading ─────────────────────────────────────────────────────────────
def test_chunk_heading_absent_is_none_or_missing():
    doc = _doc("Orphan text with no heading.")
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) > 0
    heading = chunks[0].get("heading")
    assert heading is None or heading == ""


# ── 3. nested headings ────────────────────────────────────────────────────────
def test_chunk_uses_nearest_nested_heading():
    doc = _doc("# Chapter 1\n\nSection detail.\n\n## Section 1.1\n\nMore content")
    chunker = SemanticChunker(chunk_size=20, overlap=0)
    chunks = chunker.chunk_documents([doc])
    # Last (nearest) heading wins
    assert chunks[-1]["heading"] == "Section 1.1"


# ── 4. old data without heading field still loads ─────────────────────────────
def test_old_chunk_without_heading_loads_cleanly():
    old_chunk = {"content": "Legacy chunk text.", "source": "old_data.json"}
    # Simulate retrieval path: should not raise
    heading = old_chunk.get("heading")  # returns None, no KeyError
    assert heading is None


# ── 5. page number carried when loader provides it ───────────────────────────
def test_chunk_carries_page_number_when_known():
    doc = _doc("Page-aware content.", page=7)
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert chunks[0].get("page_number") == 7


# ── 6. page number absent when loader does not provide it ────────────────────
def test_chunk_page_number_absent_when_unknown():
    doc = _doc("No page info.")
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert chunks[0].get("page_number") is None


# ── 7. no-space ATX heading is captured ──────────────────────────────────────
def test_heading_without_space_after_hashes_is_captured():
    doc = _doc("#Heading\n\nBody under it.")
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert chunks[0]["heading"] == "Heading"


# ── 8. trailing closing hashes are stripped ──────────────────────────────────
def test_heading_with_trailing_hashes_is_stripped():
    doc = _doc("### Title ###\n\nBody under it.")
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert chunks[0]["heading"] == "Title"


# ── 9. heading attribution follows real offsets, not averages ────────────────
def test_heading_attribution_uses_real_offsets():
    # Heading sits far from the start; with average-position guessing the
    # later chunk could be attributed to the wrong section.
    section_a = "A" * 200 + "\n"
    section_b = "B" * 200 + "\n"
    section_c = "C" * 200
    doc = _doc(section_a + "\n## Mid\n" + section_b + "\n## End\n" + section_c)
    chunker = SemanticChunker(chunk_size=100, overlap=0)
    chunks = chunker.chunk_documents([doc])
    # The chunk containing the End section body must attribute to "End",
    # never to "Mid" or "A".
    assert chunks[-1]["heading"] == "End"
    # A chunk in the middle of section B belongs to "Mid".
    mid_chunks = [c for c in chunks if "B" * 5 in c["content"]]
    assert mid_chunks, "expected a chunk containing section B body"
    assert all(c["heading"] == "Mid" for c in mid_chunks)


# -- 10. markdown table rows stay whole and keep their header when split --
def test_markdown_table_rows_are_never_split_and_header_repeats():
    header = "| Name | Value |"
    separator = "| --- | --- |"
    rows = [f"| item{i} | {i} |" for i in range(12)]
    doc = _doc("# Data\n\nIntro text.\n\n" + "\n".join([header, separator, *rows]))
    chunker = SemanticChunker(chunk_size=80, overlap=10)
    chunks = chunker.chunk_documents([doc])

    valid_table_lines = {header, separator, *rows}
    seen_rows = []
    for chunk in chunks:
        lines = chunk["content"].splitlines()
        table_lines = [line for line in lines if line.strip().startswith("|")]
        if not table_lines:
            continue
        assert chunk["heading"] == "Data"
        assert all(line in valid_table_lines for line in table_lines), table_lines
        data_rows = [line for line in table_lines if line not in (header, separator)]
        if data_rows:
            assert header in table_lines
            assert separator in table_lines
            seen_rows.extend(data_rows)

    assert seen_rows == rows


# -- 11. page number already present in document metadata is carried --
def test_page_number_in_document_metadata_is_carried():
    doc = {
        "content": "Page-aware content.",
        "source": "test.md",
        "metadata": {"page_number": 12},
    }
    chunks = SemanticChunker(chunk_size=100, overlap=0).chunk_documents([doc])
    assert chunks[0]["page_number"] == 12
