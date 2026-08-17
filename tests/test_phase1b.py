import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import CorpusLoader, SemanticChunker
from src.retrieval import HybridRetriever
from src.reranking import CrossEncoderReranker


class Phase1BPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = CorpusLoader(corpus_path=REPO_ROOT / "data" / "corpus")
        cls.docs = loader.load_all()
        cls.chunker = SemanticChunker(chunk_size=512, overlap=50)
        cls.chunks = cls.chunker.chunk_documents(cls.docs)
        cls.retriever = HybridRetriever(top_k=3, use_pinecone=False)
        cls.retriever.index_documents(cls.chunks)

    def test_loads_markdown_corpus(self):
        sources = {doc["source"] for doc in self.docs}
        self.assertIn("mcp-protocol.md", sources)
        self.assertIn("employment-strategy-and-targets.md", sources)
        self.assertIn("chris-background-and-skills.md", sources)
        self.assertGreater(len(self.docs), 2)

    def test_chunks_preserve_source_metadata(self):
        self.assertGreater(len(self.chunks), 2)
        self.assertTrue(all("source" in chunk for chunk in self.chunks))
        self.assertTrue(all("chunk_index" in chunk for chunk in self.chunks))

    def test_hybrid_retrieval_finds_mcp_overview(self):
        results = self.retriever.retrieve_hybrid("What is MCP?")
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["source"], "mcp-protocol.md")

    def test_local_reranker_keeps_best_content_first(self):
        retriever_results = self.retriever.retrieve_hybrid("content scheduling API")
        reranker = CrossEncoderReranker(use_cohere=False)
        reranked = reranker.rerank("content scheduling API", retriever_results, top_k=2)
        self.assertGreater(len(reranked), 0)
        self.assertEqual(reranked[0]["source"], "superintendent-mcp.md")

    def test_low_authority_source_is_discounted(self):
        self.assertLess(self.retriever._authority_multiplier("job-listings-index.md"), 1.0)
        self.assertEqual(self.retriever._authority_multiplier("mcp-protocol.md"), 1.0)

    def test_retrieve_hybrid_top_k_override_widens_window(self):
        default_results = self.retriever.retrieve_hybrid("job search")
        wider_results = self.retriever.retrieve_hybrid("job search", top_k=self.retriever.top_k * 2)
        self.assertGreaterEqual(len(wider_results), len(default_results))

    def test_hierarchical_restriction_prefers_top_document_over_isolated_chunk(self):
        # Isolated unit test of the mechanism itself (indices/scores/sources fully controlled),
        # not the real corpus -- BM25/embedding scores aren't deterministic enough to hand-craft
        # this scenario reliably against real text.
        retriever = HybridRetriever(top_k=5, collection_name="test_hierarchical_restriction_only")
        retriever.documents = [
            {"source": "doc-a.md"},  # 0: doc-a's best chunk
            {"source": "doc-a.md"},  # 1: doc-a's weaker second chunk
            {"source": "doc-b.md"},  # 2
            {"source": "doc-c.md"},  # 3
            {"source": "doc-d.md"},  # 4
            {"source": "doc-e.md"},  # 5: isolated chunk, ranks above doc-a's second chunk alone
        ]
        scores = {0: 0.9, 1: 0.4, 2: 0.8, 3: 0.7, 4: 0.6, 5: 0.5}
        flat_ranking = sorted(scores, key=lambda index: scores[index], reverse=True)

        restricted = retriever._restrict_to_top_documents(flat_ranking, scores, effective_top_k=5)

        # Flat top-5 by score alone would be {0,2,3,4,5} -- doc-e's isolated chunk (0.5) beats
        # doc-a's second chunk (0.4) on raw score. Hierarchical restriction should exclude doc-e
        # (its one chunk isn't enough to place it among the top documents) and let doc-a's own
        # second-best chunk take that slot instead.
        self.assertIn(1, restricted)
        self.assertNotIn(5, restricted)

    def test_personalization_boosts_matching_content(self):
        retriever = HybridRetriever(top_k=5, collection_name="test_personalization_1", active_focus_topics=["job search"])
        boosted = retriever._personalization_multiplier("job-hunter.md", "Notes on job search strategy.")
        neutral = retriever._personalization_multiplier("recipes.md", "How to bake bread.")
        self.assertGreater(boosted, 1.0)
        self.assertEqual(neutral, 1.0)

    def test_personalization_is_case_insensitive(self):
        retriever = HybridRetriever(top_k=5, collection_name="test_personalization_2", active_focus_topics=["RAG-System"])
        self.assertGreater(retriever._personalization_multiplier("readme.md", "notes about rag-system internals"), 1.0)

    def test_no_active_topics_means_no_boost(self):
        retriever = HybridRetriever(top_k=5, collection_name="test_personalization_3")
        self.assertEqual(retriever._personalization_multiplier("job-hunter.md", "job search strategy"), 1.0)


if __name__ == "__main__":
    unittest.main()
