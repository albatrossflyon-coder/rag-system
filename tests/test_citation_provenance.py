"""End-to-end tests that chunk heading/page provenance reaches answer citations."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeVector:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


def _embed(text):
    """Small deterministic embedding that separates the two test sections."""
    lowered = text.lower()
    return [
        float(lowered.count("deployment") + lowered.count("rollback")),
        float(lowered.count("introduction") + lowered.count("widgets")),
        0.1,
    ]


class _FakeTextEmbedding:
    def __init__(self, *args, **kwargs):
        pass

    def embed(self, texts, batch_size=None):
        return [_FakeVector(_embed(text)) for text in texts]


class _FakeCollection:
    def __init__(self):
        self._records = {}

    def count(self):
        return len(self._records)

    def get(self, include=None, ids=None, limit=None):
        selected_ids = list(self._records) if ids is None else [str(item) for item in ids]
        if limit is not None:
            selected_ids = selected_ids[:limit]
        records = [self._records[item] for item in selected_ids if item in self._records]
        return {
            "ids": selected_ids,
            "documents": [record["document"] for record in records],
            "embeddings": [record["embedding"] for record in records],
            "metadatas": [record["metadata"] for record in records],
        }

    def add(self, ids, embeddings, documents, metadatas):
        for item_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            self._records[str(item_id)] = {
                "embedding": list(embedding),
                "document": document,
                "metadata": dict(metadata),
            }

    def update(self, ids, metadatas):
        for item_id, metadata in zip(ids, metadatas):
            self._records[str(item_id)]["metadata"] = dict(metadata)

    def delete(self, ids):
        for item_id in ids:
            self._records.pop(str(item_id), None)

    def query(self, query_embeddings, n_results):
        return {"ids": [list(self._records)[:n_results]]}


class _FakePersistentClient:
    collections = {}

    def __init__(self, path):
        self.path = path

    def get_or_create_collection(self, name):
        return self.collections.setdefault(name, _FakeCollection())


# The production embedding stack is optional in this environment. Stub only the
# missing modules so importing the real modules under test still works.
try:
    import chromadb  # noqa: F401
except ImportError:
    chromadb_stub = types.ModuleType("chromadb")
    chromadb_stub.PersistentClient = _FakePersistentClient
    sys.modules["chromadb"] = chromadb_stub

try:
    import fastembed  # noqa: F401
except ImportError:
    fastembed_stub = types.ModuleType("fastembed")
    fastembed_stub.TextEmbedding = _FakeTextEmbedding
    sys.modules["fastembed"] = fastembed_stub

from src.ingestion import SemanticChunker
from src.retrieval import hybrid_retriever
from src.retrieval import vector_store as vector_store_module
from src.verification import citation_checker


class _InMemoryVectorStore:
    def __init__(self, *args, **kwargs):
        self.texts = []
        self.metadatas = []

    def index(self, texts, metadatas=None):
        self.texts = list(texts)
        self.metadatas = list(metadatas or [])

    def rank_all(self, query):
        return list(range(len(self.texts)))

    def get_embedding(self, index):
        return _embed(self.texts[index])


def _two_heading_document():
    return {
        "content": (
            "# Introduction\n\n"
            "Introduction covers widgets and their basic setup in the product.\n\n"
            "# Deployment\n\n"
            "Deployment uses a blue green rollback when a release must be reverted safely.\n"
        ),
        "source": "guide.md",
        "format": "markdown",
        "page_number": 7,
    }


class CitationProvenanceTests(unittest.TestCase):
    def test_heading_and_page_flow_from_chunks_to_citation(self):
        chunks = SemanticChunker(chunk_size=80, overlap=0).chunk_documents([_two_heading_document()])
        self.assertIn("Introduction", {chunk.get("heading") for chunk in chunks})
        self.assertIn("Deployment", {chunk.get("heading") for chunk in chunks})

        with patch.object(hybrid_retriever, "VectorStore", _InMemoryVectorStore):
            retriever = hybrid_retriever.HybridRetriever(top_k=3)
            retriever.index_documents(chunks)

        # Both indexes carry the chunk provenance: the keyword index is the
        # retriever's document list, and the vector index receives metadata.
        self.assertEqual(
            {document.get("heading") for document in retriever.documents},
            {"Introduction", "Deployment"},
        )
        self.assertEqual(
            {metadata.get("heading") for metadata in retriever.vector_store.metadatas},
            {"Introduction", "Deployment"},
        )
        self.assertTrue(all(metadata.get("page_number") == 7 for metadata in retriever.vector_store.metadatas))

        retrieved = retriever.retrieve_hybrid("blue green deployment rollback")
        answer = "Deployment uses a blue green rollback. [Source: guide.md]"
        with patch.object(citation_checker, "get_shared_embedding_model", return_value=_FakeTextEmbedding()), \
                patch.object(citation_checker, "embed_texts", side_effect=lambda model, texts: [_embed(text) for text in texts]):
            result = citation_checker.verify_citations(answer, retrieved)

        citation = result["citations"][0]
        self.assertEqual(citation["heading"], "Deployment")
        self.assertEqual(citation["page_number"], 7)

    def test_legacy_citation_without_provenance_still_loads(self):
        context = [{"source": "legacy.md", "content": "Old saved content about deployment."}]
        answer = "Old saved claim about deployment. [Source: legacy.md]"
        with patch.object(citation_checker, "get_shared_embedding_model", return_value=_FakeTextEmbedding()), \
                patch.object(citation_checker, "embed_texts", side_effect=lambda model, texts: [_embed(text) for text in texts]):
            result = citation_checker.verify_citations(answer, context)

        citation = result["citations"][0]
        self.assertIn("heading", citation)
        self.assertIsNone(citation["heading"])
        self.assertIn("page_number", citation)
        self.assertIsNone(citation["page_number"])

    def test_vector_store_persists_provenance_metadata(self):
        _FakePersistentClient.collections.clear()
        with patch.object(vector_store_module, "get_shared_embedding_model", return_value=_FakeTextEmbedding()), \
                patch.object(vector_store_module.chromadb, "PersistentClient", _FakePersistentClient):
            store = vector_store_module.VectorStore(collection_name="test_citation_metadata")
            store.index(
                ["alpha", "beta"],
                metadatas=[{"heading": "Alpha", "page_number": 1}, {"heading": "Beta"}],
            )
            stored = store._collection.get(include=["metadatas"])["metadatas"]
            self.assertEqual(stored[0]["heading"], "Alpha")
            self.assertEqual(stored[0]["page_number"], 1)
            self.assertEqual(stored[1]["heading"], "Beta")

            # An old saved collection has only corpus_hash. Loading it must not
            # fail, and a later index with provenance should upgrade it in place.
            store._collection._records["0"]["metadata"] = {"corpus_hash": store._content_hash(["alpha", "beta"])}
            store._collection._records["1"]["metadata"] = {"corpus_hash": store._content_hash(["alpha", "beta"])}
            store.index(["alpha", "beta"], metadatas=[{"heading": "Alpha", "page_number": 1}, {"heading": "Beta"}])
            upgraded = store._collection.get(include=["metadatas"])["metadatas"]
            self.assertEqual(upgraded[0]["heading"], "Alpha")
            self.assertEqual(upgraded[1]["heading"], "Beta")


if __name__ == "__main__":
    unittest.main()
