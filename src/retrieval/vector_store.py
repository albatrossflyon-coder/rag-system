"""Local semantic vector store: fastembed embeddings persisted in an embedded Chroma collection.

Fully local — no API key, no network calls after the embedding model's one-time
download, nothing leaves the machine. Chroma runs in-process (like SQLite), no
server to stand up. Persisted to disk so a process restart on an unchanged
corpus doesn't have to re-embed everything from scratch.
"""

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from fastembed import TextEmbedding

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_DEFAULT_PERSIST_DIR = Path(__file__).resolve().parents[2] / "data" / ".chroma_cache"

_shared_model: Optional[TextEmbedding] = None


def get_shared_embedding_model() -> TextEmbedding:
    """Return a process-wide fastembed model instance so callers don't each load their own ONNX session."""
    global _shared_model
    if _shared_model is None:
        _shared_model = TextEmbedding(model_name=_MODEL_NAME)
    return _shared_model


# fastembed's default batch size pads every sequence in a batch to the batch's own max
# length before running attention on the whole batch at once. ONNX Runtime's CPU attention
# kernel isn't memory-efficient (no flash-attention), so that scales as batch_size * seq_len^2
# -- a real 306-chunk corpus needed a single ~3GB buffer with the default batch size and got
# OOM-killed on Linux (never surfaced on Windows locally, which had enough headroom to mask
# it). A small explicit batch size keeps peak memory bounded regardless of corpus size.
_EMBED_BATCH_SIZE = 8


def embed_texts(model: TextEmbedding, texts: List[str]) -> List[List[float]]:
    """The one place every embed() call in this codebase should go through -- see _EMBED_BATCH_SIZE."""
    return [vector.tolist() for vector in model.embed(texts, batch_size=_EMBED_BATCH_SIZE)]


def cosine_similarity(left: List[float], right: List[float]) -> float:
    """Shared by the retriever, reranker, and citation checker -- all three compare embedding vectors."""
    if left and right and len(left) != len(right):
        raise ValueError("cosine_similarity requires vectors of the same length")
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


class VectorStore:
    """Embed and index documents locally; query returns doc indices ranked by semantic similarity."""

    def __init__(self, collection_name: str = "rag_corpus", persist_dir: Optional[Path] = None):
        self._model = get_shared_embedding_model()
        self._client = chromadb.PersistentClient(path=str(persist_dir or _DEFAULT_PERSIST_DIR))
        self._collection = self._client.get_or_create_collection(collection_name)
        self._embeddings: List[List[float]] = []

    @staticmethod
    def _content_hash(texts: List[str]) -> str:
        return hashlib.sha256("\n\x00\n".join(texts).encode("utf-8")).hexdigest()

    @staticmethod
    def _stored_metadata(corpus_hash: str, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Keep Chroma metadata scalar and omit unknown/None provenance values."""
        stored: Dict[str, Any] = {"corpus_hash": corpus_hash}
        for key, value in (metadata or {}).items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                stored[key] = value
        return stored

    def index(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        """Embed and index documents, optionally carrying per-document metadata.

        Positional index is used as the id. Metadata is stored alongside the
        content hash so provenance such as heading and page_number survives the
        vector-index boundary. A cached collection is reused by content hash,
        and its metadata is upgraded in place when new provenance is supplied;
        old records with only corpus_hash still load unchanged.

        Skips re-embedding when the corpus content is unchanged from the last
        persisted run (same document count + same content hash) -- a process
        restart on an unchanged corpus loads from disk instead of paying full
        CPU embedding cost again. ponytail: hash-based cache invalidation, not
        per-document diffing -- any content change re-embeds the whole corpus,
        which is fine at this corpus size but would need real incremental
        indexing before this scales to a much larger one.
        """
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas must have the same length as texts")
        if not texts:
            self._embeddings = []
            return

        content_hash = self._content_hash(texts)
        existing = self._collection.get(include=["metadatas"], limit=1)
        cached_hash = existing["metadatas"][0].get("corpus_hash") if existing["metadatas"] else None

        if cached_hash == content_hash and self._collection.count() == len(texts):
            cached = self._collection.get(include=["embeddings"], ids=[str(i) for i in range(len(texts))])
            self._embeddings = [list(vector) for vector in cached["embeddings"]]
            if metadatas is not None:
                self._collection.update(
                    ids=[str(i) for i in range(len(texts))],
                    metadatas=[self._stored_metadata(content_hash, metadata) for metadata in metadatas],
                )
            return

        if self._collection.count() > 0:
            self._collection.delete(ids=[str(i) for i in range(self._collection.count())])

        self._embeddings = embed_texts(self._model, texts)
        self._collection.add(
            ids=[str(i) for i in range(len(texts))],
            embeddings=self._embeddings,
            documents=texts,
            metadatas=[
                self._stored_metadata(content_hash, metadatas[i] if metadatas is not None else None)
                for i in range(len(texts))
            ],
        )

    def rank_all(self, query: str) -> List[int]:
        """Return every indexed document's index, ordered by semantic similarity to the query."""
        if not self._embeddings:
            return []
        query_embedding = list(self._model.embed([query]))[0].tolist()
        result = self._collection.query(query_embeddings=[query_embedding], n_results=len(self._embeddings))
        return [int(doc_id) for doc_id in result["ids"][0]]

    def get_embedding(self, index: int) -> List[float]:
        if index < 0 or index >= len(self._embeddings):
            raise IndexError(f"Document index {index} out of range (0-{len(self._embeddings)-1})")
        return self._embeddings[index]
