"""Direct tests for SemanticChunker._paragraph_blocks()."""

from src.ingestion.semantic_chunker import SemanticChunker


def paragraph_blocks(text, start, end):
    return SemanticChunker._paragraph_blocks(text, start, end)


def test_paragraph_blocks_splits_a_normal_document_region():
    text = "# Title\n\nFirst paragraph.\nstill first.\n\nSecond paragraph."

    assert paragraph_blocks(text, 0, len(text)) == [
        ("# Title", text.index("# Title"), False),
        ("First paragraph.\nstill first.", text.index("First"), False),
        ("Second paragraph.", text.index("Second"), False),
    ]


def test_paragraph_blocks_empty_or_missing_region_returns_no_blocks():
    assert paragraph_blocks("", 0, 0) == []
    assert paragraph_blocks("some text", 4, 4) == []


def test_paragraph_blocks_whitespace_only_region_returns_no_blocks():
    text = " \n\n\t\n"
    assert paragraph_blocks(text, 0, len(text)) == []


def test_paragraph_blocks_reversed_region_returns_no_blocks():
    assert paragraph_blocks("alpha\n\nbeta", 8, 3) == []


def test_paragraph_blocks_end_past_text_still_returns_the_text():
    assert paragraph_blocks("alpha", 0, 99) == [("alpha", 0, False)]


def test_paragraph_blocks_does_not_read_past_a_partial_region():
    text = "alpha beta\n\ngamma"
    assert paragraph_blocks(text, 0, 5) == [("alpha", 0, False)]


def test_paragraph_blocks_offsets_skip_leading_whitespace():
    text = "  \n  alpha  \n\n\tbeta\t"

    assert paragraph_blocks(text, 0, len(text)) == [
        ("alpha", text.index("alpha"), False),
        ("beta", text.index("beta"), False),
    ]


def test_paragraph_blocks_splits_on_a_space_padded_blank_line():
    text = "first paragraph\n \nsecond paragraph"

    blocks = paragraph_blocks(text, 0, len(text))

    assert [content for content, _, _ in blocks] == [
        "first paragraph",
        "second paragraph",
    ]
    assert [offset for _, offset, _ in blocks] == [0, text.index("second")]


def test_paragraph_blocks_splits_windows_line_endings():
    text = "first paragraph\r\n\r\nsecond paragraph"

    assert paragraph_blocks(text, 0, len(text)) == [
        ("first paragraph", 0, False),
        ("second paragraph", text.index("second"), False),
    ]


def test_blocks_keeps_paragraph_offsets_around_a_markdown_table():
    text = (
        "# Data\n\nIntro paragraph.\n\n"
        "| Name | Value |\n| --- | --- |\n| one | 1 |\n\n"
        "After the table."
    )

    blocks = SemanticChunker()._blocks(text)

    assert [content for content, _, _ in blocks] == [
        "# Data",
        "Intro paragraph.",
        "| Name | Value |\n| --- | --- |\n| one | 1 |",
        "After the table.",
    ]
    assert [is_table for _, _, is_table in blocks] == [False, False, True, False]
    for content, offset, _ in blocks:
        assert text[offset : offset + len(content)] == content
