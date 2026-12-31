import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_confidence_module():
    path = REPO_ROOT / "src" / "verification" / "confidence.py"
    spec = importlib.util.spec_from_file_location("_confidence_needs_a_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


confidence = _load_confidence_module()


class ConfidenceNeedsASourceTests(unittest.TestCase):
    def _rerank_context(self):
        return [
            {"source": "a.md", "rerank_score": 0.9},
            {"source": "b.md", "rerank_score": 0.8},
        ]

    def test_no_citation_is_medium(self):
        citation_check = {"checked": 0, "supported": 0, "flagged": [], "citations": []}
        result = confidence.assess_confidence(
            "Bananas cost 5 dollars.", self._rerank_context(), citation_check
        )
        self.assertEqual(result, "medium_confidence")

    def test_one_supported_citation_with_claim_is_high(self):
        citation_check = {
            "checked": 1,
            "supported": 1,
            "flagged": [],
            "citations": [{"claim": "Bananas cost 5 dollars.", "supported": True}],
        }
        result = confidence.assess_confidence(
            "Bananas cost 5 dollars. [Source: a.md]", self._rerank_context(), citation_check
        )
        self.assertEqual(result, "high_confidence")

    def test_citation_with_empty_claim_is_medium(self):
        citation_check = {
            "checked": 1,
            "supported": 1,
            "flagged": [],
            "citations": [{"claim": "", "supported": True}],
        }
        result = confidence.assess_confidence(
            "Bananas cost 5 dollars.", self._rerank_context(), citation_check
        )
        self.assertEqual(result, "medium_confidence")

    def test_one_file_only_stays_medium(self):
        citation_check = {
            "checked": 1,
            "supported": 1,
            "flagged": [],
            "citations": [{"claim": "Bananas cost 5 dollars.", "supported": True}],
        }
        ctx = [{"source": "a.md", "rerank_score": 0.9}]
        result = confidence.assess_confidence("Bananas cost 5 dollars.", ctx, citation_check)
        self.assertEqual(result, "medium_confidence")

    def test_conflicts_same_as_before(self):
        citation_check = {
            "checked": 0, "supported": 0, "flagged": [], "citations": []
        }
        result = confidence.assess_confidence(
            "Bananas cost 5 dollars.", self._rerank_context(), citation_check,
            conflicts=["x"],
        )
        self.assertEqual(result, "conflicting_evidence")

    def test_stale_same_as_before(self):
        citation_check = {
            "checked": 2, "supported": 2, "flagged": [],
            "citations": [
                {"claim": "a", "supported": True, "stale": True},
                {"claim": "b", "supported": True, "stale": True},
            ],
        }
        result = confidence.assess_confidence(
            "Bananas cost 5 dollars.", self._rerank_context(), citation_check
        )
        self.assertEqual(result, "stale_evidence")

    def test_empty_context_same_as_before(self):
        citation_check = {"checked": 0, "supported": 0, "flagged": [], "citations": []}
        result = confidence.assess_confidence("Bananas cost 5 dollars.", [], citation_check)
        self.assertEqual(result, "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
