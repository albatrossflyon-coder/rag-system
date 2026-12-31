import json
import tempfile
import unittest
from pathlib import Path

from src.ingestion.corpus_loader import CorpusLoader


def _write(corpus, name, data):
    path = corpus / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


class LoadJsonTests(unittest.TestCase):
    def _make_loader(self, files):
        tmp = Path(tempfile.mkdtemp())
        for name, data in files.items():
            _write(tmp, name, data)
        return tmp, CorpusLoader(str(tmp))

    def test_normal_list_loads_each_record(self):
        corpus, loader = self._make_loader({
            "jobs.json": [
                {"text": "Job A", "metadata": {"company": "Acme"}},
                {"text": "Job B", "metadata": {"company": "Globex"}},
            ]
        })
        docs = loader.load_json()
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["content"], "Job A")
        self.assertEqual(docs[0]["source"], "jobs.json#0")
        self.assertEqual(docs[0]["metadata"]["company"], "Acme")
        self.assertEqual(docs[1]["source"], "jobs.json#1")
        self.assertEqual(docs[1]["content"], "Job B")

    def test_empty_array_returns_no_docs(self):
        corpus, loader = self._make_loader({"empty.json": []})
        self.assertEqual(loader.load_json(), [])

    def test_non_list_json_returns_no_docs(self):
        corpus, loader = self._make_loader({"obj.json": {"text": "hello"}})
        self.assertEqual(loader.load_json(), [])

    def test_missing_text_is_left_out(self):
        corpus, loader = self._make_loader({"jobs.json": [{"metadata": {}}]})
        docs = loader.load_json()
        self.assertEqual(len(docs), 0)

    def test_empty_text_is_left_out(self):
        corpus, loader = self._make_loader({"jobs.json": [{"text": "", "metadata": {}}]})
        docs = loader.load_json()
        self.assertEqual(len(docs), 0)

    def test_item_without_metadata_gets_modified_at(self):
        corpus, loader = self._make_loader({"jobs.json": [{"text": "hi"}]})
        docs = loader.load_json()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["content"], "hi")
        self.assertIn("modified_at", docs[0]["metadata"])

    def test_broken_json_skips_file_instead_of_crashing(self):
        corpus, loader = self._make_loader({
            "broken.json": "{not valid json",
            "good.json": [{"text": "ok", "metadata": {}}],
        })
        docs = loader.load_json()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["content"], "ok")


if __name__ == "__main__":
    unittest.main()
