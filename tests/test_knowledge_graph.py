import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.retrieval import KnowledgeGraph


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = KnowledgeGraph()
        self.graph.index([
            {"source": "doc-a.md", "content": "Chris built rag-system, a retrieval-augmented generation project."},
            {"source": "doc-b.md", "content": "The rag-system project uses ChromaDB for vector storage."},
            {"source": "doc-c.md", "content": "vuln-hunter is a security scanner, unrelated to retrieval work."},
            {"source": "doc-d.md", "content": "Notes about weekend plans, nothing technical here."},
        ])

    def test_query_mentioning_entity_returns_all_connected_documents(self):
        connected = self.graph.sources_connected_to_query("What has Chris built with rag-system?")
        self.assertEqual(connected, {"doc-a.md", "doc-b.md"})

    def test_query_mentioning_different_entity_returns_different_documents(self):
        connected = self.graph.sources_connected_to_query("Tell me about vuln-hunter")
        self.assertEqual(connected, {"doc-c.md"})

    def test_query_mentioning_no_known_entity_returns_empty(self):
        connected = self.graph.sources_connected_to_query("What's the weather like today?")
        self.assertEqual(connected, set())

    def test_reindexing_replaces_the_graph(self):
        self.graph.index([{"source": "doc-e.md", "content": "job-hunter automates resume sending."}])
        self.assertEqual(self.graph.sources_connected_to_query("rag-system"), set())
        self.assertEqual(self.graph.sources_connected_to_query("job-hunter"), {"doc-e.md"})


if __name__ == "__main__":
    unittest.main()
