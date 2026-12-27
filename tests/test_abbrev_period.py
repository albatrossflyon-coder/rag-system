"""Test that _split_text does not split at abbreviation periods like Dr."""
from src.ingestion.semantic_chunker import SemanticChunker


def test_abbreviation_period_not_split():
    """Dr. should not become its own chunk when chunk_size is small."""
    text = "Dr. Smith said hello. Mr. Jones came later."
    chunks = SemanticChunker(chunk_size=20, overlap=2)._split_text(text)
    assert chunks, "no chunks produced"
    # The first chunk must not be just "Dr." (which would indicate splitting at the abbreviation)
    first_chunk = chunks[0][0]
    assert first_chunk != "Dr.", (
        f"First chunk is just 'Dr.', showing it split at the abbreviation period. "
        f"Got: {first_chunk!r}"
    )
