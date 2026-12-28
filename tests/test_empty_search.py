"""Card 2104: an empty search is an honest 'I don't know', not a 400 bad request."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from api import main
from src import ask_log
from src.answer_cache import AnswerCache


class EmptySearch:
    """Stand-in retriever: the corpus search finds nothing."""

    top_k = 5
    feedback_store = None

    def retrieve_hybrid(self, query, top_k=None):
        return []


class Reranker:
    def rerank(self, query, results, top_k):
        return results[:top_k]


class Generator:
    """Same contract as ClaudeGenerator: it refuses to answer from no context."""

    def __init__(self):
        self.calls = []

    def generate(self, query, chunks):
        self.calls.append(list(chunks))
        if not chunks:
            raise ValueError("No retrieved context is available to answer from.")
        return {"answer": "unreachable", "sources": []}


def test_empty_search_is_i_dont_know_not_a_bad_request(monkeypatch, tmp_path):
    generator = Generator()
    stack = SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 1},
        retriever=EmptySearch(),
        reranker=Reranker(),
        generator=generator,
    )
    monkeypatch.setattr(main, "demo", stack)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(ask_log, "LOG_FILE", tmp_path / "ask_log.jsonl")

    response = TestClient(main.app).post("/demo/ask", json={"query": "What is xyz?"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["confidence"] == "insufficient_evidence"
    assert body["sources"] == []
    assert body["answer"] == "I don't have information on this in the provided context."
    # The generator was never asked to answer from nothing.
    assert generator.calls == []
    # The honest refusal is not kept in the answer cache.
    assert len(main.ANSWER_CACHE) == 0


def test_empty_wider_search_keeps_the_honest_refusal(monkeypatch, tmp_path):
    """The sufficiency retry still runs, but an empty wider search is not a 400 either."""

    class RefusingGenerator(Generator):
        def generate(self, query, chunks):
            self.calls.append(list(chunks))
            if not chunks:
                raise ValueError("No retrieved context is available to answer from.")
            return {"answer": "I don't have information on this in the provided context.", "sources": []}

    generator = RefusingGenerator()
    first_pass = [{"content": "unrelated", "metadata": {"source": "a.md"}}]
    searches = []

    class Retriever:
        top_k = 5
        feedback_store = None

        def retrieve_hybrid(self, query, top_k=None):
            searches.append(top_k)
            return first_pass if top_k is None else []

    stack = SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 1},
        retriever=Retriever(),
        reranker=Reranker(),
        generator=generator,
    )
    monkeypatch.setattr(main, "demo", stack)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(ask_log, "LOG_FILE", tmp_path / "ask_log.jsonl")

    response = TestClient(main.app).post("/demo/ask", json={"query": "What is xyz?"})

    assert response.status_code == 200, response.text
    assert searches == [None, 15], searches  # the wider search really ran (top_k * 3)
    assert response.json()["confidence"] == "insufficient_evidence"
    # Only the first pass reached the generator; the empty wider search never did.
    assert [len(chunks) for chunks in generator.calls] == [1], generator.calls
