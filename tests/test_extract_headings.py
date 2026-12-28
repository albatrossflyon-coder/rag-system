"""Tests for SemanticChunker._extract_headings (card 2630).

The only caller is chunk_documents(), which passes a whole document's
markdown content, so the inputs here are markdown documents: headings,
prose, and a table line.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.semantic_chunker import SemanticChunker


def extract(text):
    return SemanticChunker()._extract_headings(text)


def test_normal_markdown_document_returns_level_text_and_position():
    text = (
        "# Handbook\n"
        "\n"
        "Welcome to the handbook.\n"
        "\n"
        "## Getting started ##\n"
        "\n"
        "| Step | Command |\n"
        "|------|---------|\n"
        "| 1 | make |\n"
        "\n"
        "### Details\n"
        "\n"
        "More prose.\n"
    )
    assert extract(text) == [
        {"level": 1, "text": "Handbook", "position": 0},
        {
            "level": 2,
            "text": "Getting started",
            "position": text.index("## Getting started ##"),
        },
        {"level": 3, "text": "Details", "position": text.index("### Details")},
    ]


def test_empty_input_and_text_without_headings_return_empty_list():
    assert extract("") == []
    assert extract("plain prose\n\nwith no headings at all\n") == []
    # A hash in the middle of a line is not a heading.
    assert extract("prose mentioning # inline\n") == []


def test_broken_heading_line_does_not_swallow_the_next_line():
    # A bare '#' line has no heading text. It must not turn the following
    # paragraph into a level-1 heading.
    text = "#\n\nThe real paragraph.\n\n## Actual heading\n"
    assert extract(text) == [
        {
            "level": 2,
            "text": "Actual heading",
            "position": text.index("## Actual heading"),
        }
    ]


def test_empty_heading_text_is_skipped():
    # '#' lines with no real text (closing hashes only, spaces only, or no
    # content at all) must hit the skip branch and leave no heading behind.
    text = "# ###\n\n#   \n\n###\n\nBody.\n\n# Kept\n"
    assert extract(text) == [
        {"level": 1, "text": "Kept", "position": text.index("# Kept")}
    ]


def test_windows_line_endings_do_not_leak_into_heading_text():
    text = "# Title\r\n\r\nBody.\r\n"
    assert extract(text) == [{"level": 1, "text": "Title", "position": 0}]


def test_headings_deeper_than_three_hashes_are_not_captured():
    text = "#### Too deep\n\n### Kept\n"
    assert extract(text) == [
        {"level": 3, "text": "Kept", "position": text.index("### Kept")}
    ]


def test_heading_without_space_after_hashes_is_captured():
    assert extract("#Heading\nbody\n") == [
        {"level": 1, "text": "Heading", "position": 0}
    ]
