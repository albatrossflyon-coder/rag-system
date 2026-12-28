"""Tests for _check_path_safe() in scripts/build_demo_index.py.

The two callers in main() pass DEMO_CORPUS / source, where source is a
markdown path relative to the corpus or a JSON filename with its "#index"
fragment already removed.
"""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_demo_index.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("build_demo_index_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_demo_index = _load_script()
DEMO_CORPUS = build_demo_index.DEMO_CORPUS


class CheckPathSafeTests(unittest.TestCase):
    def _assert_exits(self, filepath):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                build_demo_index._check_path_safe(filepath)
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("FAIL:", stderr.getvalue())

    def test_real_markdown_source_is_allowed(self):
        self.assertIsNone(
            build_demo_index._check_path_safe(DEMO_CORPUS / "finance-annual-report-sample.md")
        )

    def test_real_json_source_without_fragment_is_allowed(self):
        self.assertIsNone(
            build_demo_index._check_path_safe(DEMO_CORPUS / "public-jobs-demo.json")
        )

    def test_missing_file_inside_corpus_is_still_contained(self):
        # The check is about containment, not whether the file exists.
        self.assertIsNone(build_demo_index._check_path_safe(DEMO_CORPUS / "not-there.md"))

    def test_empty_relative_source_is_corpus_root(self):
        self.assertIsNone(build_demo_index._check_path_safe(DEMO_CORPUS / ""))

    def test_parent_traversal_exits(self):
        self._assert_exits(DEMO_CORPUS / ".." / "outside.md")

    def test_sibling_directory_exits(self):
        self._assert_exits(DEMO_CORPUS.parent / "not-the-corpus" / "outside.md")

    def test_broken_path_exits(self):
        self._assert_exits(Path("bad\0name"))

    def test_missing_input_exits_cleanly(self):
        self._assert_exits(None)

    def test_empty_input_exits_cleanly(self):
        self._assert_exits("")


if __name__ == "__main__":
    unittest.main()
