"""Card 1711: a verified short-route answer must be allowed to be high confidence.

The router skips reranking for one_fact and whole_corpus questions, so those
documents carry a fusion score but no rerank score. Confidence must then be
judged from the citation check and the number of distinct sources instead of
treating the missing rerank score as 0.0.

confidence.py is loaded from its file directly: importing the src.verification
package runs its __init__, which pulls in the vector-store dependencies. This
test only needs the pure confidence function.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.router import route_query


def _load_confidence_module():
    path = REPO_ROOT / "src" / "verification" / "confidence.py"
    spec = importlib.util.spec_from_file_location("_short_route_confidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


confidence = _load_confidence_module()


class ShortRouteConfidenceTests(unittest.TestCase):
    def test_one_fact_question_skips_rerank(self):
        routing = route_query("What is MCP?", router_enabled=True)
        self.assertEqual(routing["question_kind"], "one_fact")
        self.assertEqual(routing["steps_to_skip"], ["rerank"])

    def test_supported_short_route_answer_is_high_confidence(self):
        # Two distinct hybrid-retrieved docs: fusion score only, no rerank score.
        documents = [
            {"source": "mcp-protocol.md", "fusion_score": 0.91},
            {"source": "mcp-usage.md", "fusion_score": 0.84},
        ]
        citation_check = {
            "checked": 2,
            "supported": 2,
            "flagged": [],
            "citations": [
                {"claim": "MCP is a protocol", "supported": True},
                {"claim": "for connecting models to tools", "supported": True},
            ],
        }
        result = confidence.assess_confidence(
            "MCP is a protocol for connecting models to tools. [Source: mcp-protocol.md]",
            documents,
            citation_check,
        )
        self.assertEqual(result, "high_confidence")

    def test_short_route_answer_without_supported_citation_is_never_sure(self):
        documents = [
            {"source": "mcp-protocol.md", "fusion_score": 0.91},
            {"source": "mcp-usage.md", "fusion_score": 0.84},
        ]
        citation_check = {
            "checked": 1,
            "supported": 0,
            "flagged": [],
            "citations": [{"supported": False}],
        }
        result = confidence.assess_confidence("An unbacked claim.", documents, citation_check)
        self.assertNotEqual(result, "high_confidence")

    def test_a_marker_without_a_claim_is_not_proof(self):
        documents = [{"source": "a.md", "fusion_score": 0.9}, {"source": "b.md", "fusion_score": 0.8}]
        citation_check = {
            "checked": 1,
            "supported": 1,
            "flagged": [],
            "citations": [{"claim": "", "supported": True}],
        }
        result = confidence.assess_confidence("[Source: a.md]", documents, citation_check)
        self.assertEqual(result, "medium_confidence")

    def test_rerank_score_rule_is_unchanged_when_scores_exist(self):
        documents = [
            {"source": "a.md", "rerank_score": 0.2},
            {"source": "b.md", "rerank_score": 0.1},
        ]
        citation_check = {
            "checked": 2,
            "supported": 2,
            "flagged": [],
            "citations": [
                {"claim": "MCP is a protocol", "supported": True},
                {"claim": "for connecting models to tools", "supported": True},
            ],
        }
        result = confidence.assess_confidence("Some answer.", documents, citation_check)
        self.assertEqual(result, "medium_confidence")


if __name__ == "__main__":
    unittest.main(verbosity=2)
