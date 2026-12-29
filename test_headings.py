"""Test that headings inside fenced code blocks are not extracted."""

from src.ingestion import SemanticChunker


def test_headings_not_extracted_from_code_blocks():
    """Test that headings inside fenced code blocks are not extracted.

    This tests for the bug where _extract_headings would incorrectly
    extract # lines inside ``` code blocks as markdown headings.
    """
    chunker = SemanticChunker(chunk_size=500, overlap=50)

    # Use triple-quoted string for content with newlines
    content_str = """# Real Heading

Some content here.

```python
# This is code, not a heading
print("hello")
```

More content after the code block.

"""

    all_headings = chunker._extract_headings(content_str)

    # The code block heading should NOT appear
    has_code_heading = any(
        h["text"] == "This is code, not a heading" for h in all_headings
    )
    assert not has_code_heading, (
        f"Bug: heading inside code block was extracted: {all_headings}"
    )

    # Real headings outside code blocks should still work
    all_headings2 = chunker._extract_headings("# Markdown Header\n\nContent")
    assert len(all_headings2) == 1
    assert all_headings2[0]["text"] == "Markdown Header"


if __name__ == "__main__":
    test_headings_not_extracted_from_code_blocks()
    print("test_headings_not_extracted_from_code_blocks PASSED")
