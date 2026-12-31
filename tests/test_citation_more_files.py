"""Card 5842: one citation marker may name more than one source file."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_import_stubs():
    """Stub optional embedding dependencies only if this process is missing them.

    Called lazily from tests, never at module import time, so collecting this file
    cannot replace the richer fakes another test module installs for itself.
    """
    if "chromadb" not in sys.modules and importlib.util.find_spec("chromadb") is None:
        chromadb = types.ModuleType("chromadb")
        chromadb.PersistentClient = lambda *args, **kwargs: None
        sys.modules["chromadb"] = chromadb

    if "fastembed" not in sys.modules and importlib.util.find_spec("fastembed") is None:
        class TextEmbedding:
            def __init__(self, *args, **kwargs):
                pass

        fastembed = types.ModuleType("fastembed")
        fastembed.TextEmbedding = TextEmbedding
        sys.modules["fastembed"] = fastembed


def _checker():
    _ensure_import_stubs()
    from src.verification import citation_checker
    return citation_checker


def _verify(answer, sources=("a.md", "b.md")):
    checker = _checker()
    context = [
        {"source": name, "content": f"content of {name}"}
        for name in sources
    ]
    with patch.object(checker, "get_shared_embedding_model", return_value=object()), \
            patch.object(
                checker,
                "embed_texts",
                side_effect=lambda model, texts: [[1.0, 0.0] for _ in texts],
            ):
        return checker.verify_citations(answer, context)


class CitationMoreFilesTests(unittest.TestCase):
    def test_comma_separated_files_are_each_checked(self):
        result = _verify("Paris is the capital [Source: a.md, b.md].")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(result["flagged"], [])

    def test_semicolon_with_repeated_source_word_is_split(self):
        result = _verify("Paris is the capital [Source: a.md; Source: b.md].")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(result["flagged"], [])

    def test_comma_and_semicolon_without_repeated_source_word(self):
        for marker in ("[Source: a.md, b.md]", "[Source: a.md; b.md]"):
            with self.subTest(marker=marker):
                result = _verify(f"Paris is the capital {marker}.")
                self.assertEqual(result["checked"], 2)
                self.assertEqual(result["flagged"], [])

    def test_repeated_source_word_with_comma(self):
        result = _verify("Paris is the capital [Source: a.md, Source: b.md].")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(result["flagged"], [])

    def test_backticks_around_name_are_removed(self):
        result = _verify("Paris is the capital [Source: `a.md`].")
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["flagged"], [])
        self.assertEqual(result["citations"][0]["source"], "a.md")

    def test_spaces_and_quotes_around_name_are_removed(self):
        for marker in ('[Source: "a.md" ]', "[Source: ' a.md ']"):
            with self.subTest(marker=marker):
                result = _verify(f"Paris is the capital {marker}.")
                self.assertEqual(result["checked"], 1)
                self.assertEqual(result["flagged"], [])
                self.assertEqual(result["citations"][0]["source"], "a.md")

    def test_lowercase_source_word_is_seen(self):
        result = _verify("It is so [source: a.md]")
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["supported"], 1)
        self.assertEqual(result["flagged"], [])

    def test_mixed_real_and_missing_files_flags_only_missing(self):
        result = _verify("Paris is the capital [Source: a.md, nothere.md].")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(len(result["flagged"]), 1)
        self.assertEqual(result["flagged"][0]["source"], "nothere.md")
        self.assertFalse(result["flagged"][0]["exists"])
        self.assertTrue(result["citations"][0]["supported"])

    def test_real_file_name_with_comma_stays_whole(self):
        result = _verify(
            "It is old [Source: notes, old.md]",
            sources=("notes, old.md",),
        )
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["flagged"], [])
        self.assertEqual(result["citations"][0]["source"], "notes, old.md")

    def test_separate_markers_behave_as_before(self):
        result = _verify("Fact [Source: a.md] [Source: b.md]")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(result["flagged"], [])
        self.assertEqual(result["citations"][0]["claim"], "Fact")
        self.assertEqual(result["citations"][1]["claim"], "")

    def test_expanded_files_share_the_same_claim_text(self):
        result = _verify("Paris is the capital [Source: a.md, b.md]")
        self.assertEqual(result["checked"], 2)
        self.assertEqual(
            [citation["claim"] for citation in result["citations"]],
            ["Paris is the capital", "Paris is the capital"],
        )

    def test_split_claims_old_single_argument_call_still_works(self):
        checker = _checker()
        self.assertEqual(
            checker._split_claims("Paris is the capital [Source: a.md, b.md]"),
            [("Paris is the capital", "a.md"), ("Paris is the capital", "b.md")],
        )

    def test_split_claims_known_names_keep_whole_comma_name(self):
        checker = _checker()
        self.assertEqual(
            checker._split_claims(
                "It is old [Source: notes, old.md]",
                ["notes, old.md"],
            ),
            [("It is old", "notes, old.md")],
        )


if __name__ == "__main__":
    unittest.main()
