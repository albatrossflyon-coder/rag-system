"""Tests for load_leads() in src/agent/graph.py.

load_leads is the graph node behind the "rank" path: it reads the scored
job-hunter-leads.json corpus file directly instead of doing similarity search.
These tests reach it through build_agent(), the same way the real callers
(api/main.py, mcp_server.py) do, with a stand-in call_claude and a temporary
leads file shaped like the real corpus: a JSON list of
{"text": ..., "metadata": {...}} objects.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent.graph import build_agent

LEADS = [
    {"text": "Job: ML Engineer\nCompany: Acme\nScore: 92/100", "metadata": {"company": "Acme", "score": 92}},
    {"text": "Job: Data Engineer\nCompany: Globex\nScore: 81/100", "metadata": {"company": "Globex", "score": 81}},
]
INITIAL_STATE = {"query": "rank my leads", "intent": "", "retrieved": [], "answer": "", "sources": []}


class _UnusedRetriever:
    def retrieve_hybrid(self, query):
        raise AssertionError("a rank query must not go through retrieval")


class _UnusedReranker:
    def rerank(self, query, documents, top_k):
        raise AssertionError("a rank query must not go through reranking")


def _fake_claude(system, message, max_tokens=0):
    return "rank" if system.startswith("Classify") else "ranked answer"


def _run(leads_path):
    agent = build_agent(_UnusedRetriever(), _UnusedReranker(), leads_path=leads_path)
    with patch("src.agent.graph.call_claude", side_effect=_fake_claude):
        return agent.invoke(dict(INITIAL_STATE))


class LoadLeadsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.leads_path = Path(self._tmp.name) / "job-hunter-leads.json"

    def _write(self, payload):
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.leads_path.write_text(text, encoding="utf-8")

    def test_normal_case_loads_every_lead(self):
        self._write(LEADS)
        result = _run(self.leads_path)
        self.assertEqual(result["intent"], "rank")
        self.assertEqual(
            result["retrieved"],
            [{"content": lead["text"], "source": "job-hunter-leads.json"} for lead in LEADS],
        )
        self.assertEqual(result["sources"], ["job-hunter-leads.json"])

    def test_empty_list_loads_nothing(self):
        self._write([])
        self.assertEqual(_run(self.leads_path)["retrieved"], [])

    def test_missing_file_loads_nothing(self):
        self.assertEqual(_run(self.leads_path)["retrieved"], [])

    def test_no_leads_path_loads_nothing(self):
        self.assertEqual(_run(None)["retrieved"], [])

    def test_empty_file_loads_nothing(self):
        self._write("")
        self.assertEqual(_run(self.leads_path)["retrieved"], [])

    def test_broken_json_loads_nothing(self):
        self._write("{not json")
        self.assertEqual(_run(self.leads_path)["retrieved"], [])

    def test_json_that_is_not_a_list_loads_nothing(self):
        self._write({"text": "Job: ML Engineer"})
        self.assertEqual(_run(self.leads_path)["retrieved"], [])

    def test_item_without_text_is_skipped(self):
        self._write([LEADS[0], {"metadata": {"company": "No text"}}])
        self.assertEqual(_run(self.leads_path)["retrieved"], [{"content": LEADS[0]["text"], "source": "job-hunter-leads.json"}])


if __name__ == "__main__":
    unittest.main()
