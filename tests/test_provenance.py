"""Unit tests for citation_checker._provenance.

The helper reads optional heading/page_number provenance from a retrieved
chunk. Newer chunks carry it at the top level; older saved chunks carry it in
nested metadata, so both shapes and the broken shapes between them are covered.
"""

import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The production embedding stack is optional in this environment. Stub only the
# missing modules so importing the real citation_checker still works.
try:
    import chromadb  # noqa: F401
except ImportError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

try:
    import fastembed  # noqa: F401
except ImportError:
    fastembed_stub = types.ModuleType("fastembed")
    fastembed_stub.TextEmbedding = object
    sys.modules["fastembed"] = fastembed_stub

from src.verification.citation_checker import _provenance


class ProvenanceTests(unittest.TestCase):
    def test_reads_top_level_heading_and_page_number(self):
        # Shape of a chunk from SemanticChunker and HybridRetriever.
        chunk = {
            "content": "Deployment uses a blue green rollback.",
            "source": "guide.md",
            "chunk_index": 2,
            "metadata": {"modified_at": 1700000000.0},
            "heading": "Deployment",
            "page_number": 7,
        }
        self.assertEqual(_provenance(chunk, "heading"), "Deployment")
        self.assertEqual(_provenance(chunk, "page_number"), 7)

    def test_top_level_value_wins_over_legacy_metadata(self):
        chunk = {
            "source": "guide.md",
            "heading": "Deployment",
            "metadata": {"heading": "Introduction", "page_number": 1},
        }
        self.assertEqual(_provenance(chunk, "heading"), "Deployment")
        self.assertEqual(_provenance(chunk, "page_number"), 1)

    def test_none_top_level_falls_back_to_legacy_metadata(self):
        chunk = {
            "source": "legacy.md",
            "heading": None,
            "page_number": None,
            "metadata": {"heading": "Old heading", "page_number": 3},
        }
        self.assertEqual(_provenance(chunk, "heading"), "Old heading")
        self.assertEqual(_provenance(chunk, "page_number"), 3)

    def test_empty_or_missing_document_returns_none(self):
        for document in (None, {}):
            with self.subTest(document=document):
                self.assertIsNone(_provenance(document, "heading"))

    def test_missing_key_returns_none(self):
        self.assertIsNone(_provenance({"source": "guide.md", "metadata": {}}, "heading"))

    def test_broken_metadata_is_treated_as_missing(self):
        for metadata in (None, "not-a-dict", ["heading"], 7):
            with self.subTest(metadata=metadata):
                self.assertIsNone(_provenance({"source": "guide.md", "metadata": metadata}, "heading"))

    def test_non_mapping_document_is_treated_as_missing(self):
        # A malformed context record must not crash the citation report.
        for document in ("corrupt-chunk", ["heading"], 7):
            with self.subTest(document=document):
                self.assertIsNone(_provenance(document, "heading"))

    def test_present_falsy_values_are_returned_not_skipped(self):
        chunk = {"heading": "", "page_number": 0, "metadata": {"heading": "Nested", "page_number": 9}}
        self.assertEqual(_provenance(chunk, "heading"), "")
        self.assertEqual(_provenance(chunk, "page_number"), 0)


if __name__ == "__main__":
    unittest.main()
