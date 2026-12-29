"""Test that bootstrap_corpus corpus_mark increments across calls without explicit state."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import bootstrap_corpus, new_pipeline_state
from src.ingestion import CorpusLoader, SemanticChunker
from src.retrieval import HybridRetriever
from config.settings import settings


def test_bootstrap_corpus_mark_increments_without_explicit_state():
    """When state is not passed, corpus_mark should still increment across calls.

    The bug: when state=None (default), each call created a brand-new pipeline state
    internally, so corpus_mark was always 1. After the fix, a module-level counter
    ensures corpus_mark increments (1, 2, 3...) even without explicit state.
    """
    loader = CorpusLoader(corpus_path=settings.corpus_path)
    chunker = SemanticChunker(chunk_size=512, overlap=50)
    retriever = HybridRetriever(top_k=3, use_pinecone=False)

    # First call without passing state
    state1 = bootstrap_corpus(loader, chunker, retriever, settings.corpus_path)
    mark1 = state1["corpus_mark"]

    # Second call without passing state (same retriever, no state arg)
    state2 = bootstrap_corpus(loader, chunker, retriever, settings.corpus_path)
    mark2 = state2["corpus_mark"]

    # The fix: marks should be different (1 and 2), enabling answer cache invalidation
    assert mark1 != mark2, (
        f"BUG: corpus_mark should increment across calls without explicit state, "
        f"but both calls returned mark={mark1}. "
        f"This prevents answer cache keys from invalidating on repeated corpus ingests."
    )


def test_bootstrap_corpus_mark_increments_with_explicit_state():
    """When state is explicitly passed, corpus_mark should still increment (original behavior)."""
    loader = CorpusLoader(corpus_path=settings.corpus_path)
    chunker = SemanticChunker(chunk_size=512, overlap=50)
    retriever = HybridRetriever(top_k=3, use_pinecone=False)

    state = new_pipeline_state()

    # First call with explicit state
    state1 = bootstrap_corpus(loader, chunker, retriever, settings.corpus_path, state)
    mark1 = state1["corpus_mark"]

    # Second call with same explicit state
    state2 = bootstrap_corpus(loader, chunker, retriever, settings.corpus_path, state)
    mark2 = state2["corpus_mark"]

    # The original increment logic should preserve this behavior
    assert mark2 == mark1 + 1, (
        f"Explicit state increment failed: expected mark {mark1}+1={mark1+1}, got {mark2}"
    )