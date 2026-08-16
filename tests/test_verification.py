import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.verification import assess_confidence, verify_citations


class CitationCheckerTests(unittest.TestCase):
    def test_supported_claim_passes(self):
        answer = "MCP is a protocol for connecting AI models to tools. [Source: mcp-protocol.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["supported"], 1)
        self.assertEqual(result["flagged"], [])

    def test_hallucinated_source_is_flagged(self):
        answer = "The sky is green on Tuesdays. [Source: nonexistent-file.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["supported"], 0)
        self.assertFalse(result["citations"][0]["exists"])

    def test_unsupported_claim_is_flagged(self):
        answer = "Bananas are the best programming language ever invented. [Source: mcp-protocol.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertFalse(result["citations"][0]["supported"])


class ConfidenceTests(unittest.TestCase):
    def test_empty_context_is_insufficient(self):
        confidence = assess_confidence("anything", [], {"flagged": []})
        self.assertEqual(confidence, "insufficient_evidence")

    def test_refusal_phrase_is_insufficient(self):
        confidence = assess_confidence(
            "I don't have information on this in the provided context.",
            [{"source": "x.md", "rerank_score": 0.9}],
            {"flagged": []},
        )
        self.assertEqual(confidence, "insufficient_evidence")

    def test_flagged_citation_caps_at_medium(self):
        confidence = assess_confidence(
            "some answer",
            [{"source": "a.md", "rerank_score": 0.9}, {"source": "b.md", "rerank_score": 0.9}],
            {"flagged": [{"claim": "x"}]},
        )
        self.assertEqual(confidence, "medium_confidence")


if __name__ == "__main__":
    unittest.main()
