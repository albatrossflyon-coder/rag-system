"""Card 2095: _split_text must not cut plain text in the middle of a word."""

from src.ingestion.semantic_chunker import SemanticChunker


def _ends_inside_word(text, chunks):
    """True when any chunk ends in the middle of a word of the original text."""
    for chunk, start in chunks:
        end = start + len(chunk)
        if not chunk or end >= len(text):
            continue
        if chunk[-1].isalnum() and text[end].isalnum():
            return True
    return False


def test_sentence_text_does_not_end_chunks_inside_words():
    text = "sentence one here. sentence two here. sentence three here. "
    chunks = SemanticChunker(chunk_size=50, overlap=5)._split_text(text)
    assert chunks, "no chunks produced"
    assert not _ends_inside_word(text, chunks), [chunk for chunk, _ in chunks]


def test_long_text_without_spaces_still_ends_within_limit():
    text = "a" * 300
    chunk_size, overlap = 200, 10
    chunks = SemanticChunker(chunk_size=chunk_size, overlap=overlap)._split_text(text)
    assert chunks, "no chunks produced"
    assert all(len(chunk) <= chunk_size for chunk, _ in chunks)
    covered = set()
    for chunk, start in chunks:
        covered.update(range(start, start + len(chunk)))
    assert covered == set(range(len(text))), "text was lost"


def test_an_early_full_stop_does_not_leave_a_scrap():
    text = "Hi. " + "word " * 60
    chunks = SemanticChunker(chunk_size=100, overlap=10)._split_text(text)
    assert len(chunks[0][0]) > 50, chunks[0]
    assert not _ends_inside_word(text, chunks)
