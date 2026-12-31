"""Test that headings inside tilde fenced code blocks are not extracted."""

from src.ingestion.semantic_chunker import SemanticChunker


def test_tilde_fence_ignores_comments():
    """# comment inside ~~~ fence must not be extracted as a heading."""
    chunker = SemanticChunker(chunk_size=200, overlap=10)
    headings = chunker._extract_headings(
        "~~~python\n# not a heading\nx = 1\n~~~\n\nReal paragraph."
    )
    assert headings == []


def test_mixed_real_headings_and_tilde_fence():
    """Real headings outside tilde fences still match; inside ones do not."""
    chunker = SemanticChunker(chunk_size=200, overlap=10)
    headings = chunker._extract_headings(
        "# Real\n\n~~~bash\n# comment\n~~~\n\n## After"
    )
    texts = [h["text"] for h in headings]
    assert texts == ["Real", "After"], f"Expected ['Real', 'After'], got {texts}"


def test_backtick_fence_still_ignores_comments():
    """Backtick fenced code blocks still ignore # comment lines."""
    chunker = SemanticChunker(chunk_size=200, overlap=10)
    headings = chunker._extract_headings(
        "# Real\n\n```python\n# not a heading\n```\n\nContent"
    )
    texts = [h["text"] for h in headings]
    assert texts == ["Real"], f"Expected ['Real'], got {texts}"


def test_real_heading_without_space():
    """Headings without space after hashes still match outside fences."""
    chunker = SemanticChunker(chunk_size=200, overlap=10)
    headings = chunker._extract_headings("#Heading")
    assert len(headings) == 1
    assert headings[0]["text"] == "Heading"


if __name__ == "__main__":
    test_tilde_fence_ignores_comments()
    test_mixed_real_headings_and_tilde_fence()
    test_backtick_fence_still_ignores_comments()
    test_real_heading_without_space()
    print("test_headings_tilde_fence.py PASSED")
