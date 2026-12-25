"""Card 1641: asking the same question twice must not pay for the model twice."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from src import ask_log
from src.answer_cache import AnswerCache, as_cached, cached_call, is_unknown_reply, normalize_question
from src.pipeline import bootstrap_corpus, new_pipeline_state


@dataclass
class FakeAnswer:
    answer: str
    sources: list = field(default_factory=list)
    confidence: str = "high_confidence"
    cached: bool = False


class CountingModel:
    """A fake model that counts how many times it was really asked."""

    def __init__(self, answer: str = "A real answer."):
        self.calls = 0
        self.answer = answer

    def __call__(self, question: str) -> FakeAnswer:
        self.calls += 1
        return FakeAnswer(answer=self.answer, sources=["source.md"])


def keep_known(answer: FakeAnswer) -> bool:
    return not is_unknown_reply(answer.answer)


def ask(cache: AnswerCache, model: CountingModel, corpus: str = "corpus-a",
        question: str = "What is MCP?", mark: int = 0):
    answer, cached = cached_call(
        cache, corpus, question, mark, lambda: model(question), keep_known
    )
    return (as_cached(answer) if cached else answer), cached


@pytest.fixture
def cache():
    return AnswerCache()


class FakeLoader:
    def __init__(self, documents):
        self.documents = documents

    def load_all(self):
        return list(self.documents)


class FakeChunker:
    def chunk_documents(self, documents):
        return list(documents)


class FakeRetriever:
    def __init__(self):
        self.indexed = 0

    def index_documents(self, chunks):
        self.indexed += 1


def ingest(state):
    loader = FakeLoader([{"source": "note.md", "content": "alpha"}])
    bootstrap_corpus(loader, FakeChunker(), FakeRetriever(), Path("unused"), state)
    return state["corpus_mark"]


def test_same_question_twice_calls_the_model_once(cache):
    model = CountingModel()

    first, first_cached = ask(cache, model)
    second, second_cached = ask(cache, model)

    assert model.calls == 1
    assert (first_cached, second_cached) == (False, True)
    assert second.cached is True
    assert second.sources == first.sources


def test_spaces_and_capitals_are_evened_out(cache):
    assert normalize_question("  What   IS MCP? ") == "what is mcp?"
    cache.put("corpus-a", "  What   IS MCP? ", 0, "an answer")
    assert cache.get("corpus-a", "what is mcp?", 0) == "an answer"


def test_after_an_ingest_the_question_is_asked_again(cache):
    state = new_pipeline_state()
    first_mark = ingest(state)
    model = CountingModel()

    ask(cache, model, mark=first_mark)
    ask(cache, model, mark=first_mark)
    assert model.calls == 1

    second_mark = ingest(state)
    assert second_mark != first_mark

    ask(cache, model, mark=second_mark)
    assert model.calls == 2


def test_another_corpus_never_shares_an_entry(cache):
    model = CountingModel()

    ask(cache, model, corpus="personal-corpus")
    ask(cache, model, corpus="demo-corpus")

    assert model.calls == 2


def test_an_error_is_asked_again(cache):
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("model failed")
        return FakeAnswer(answer="second try")

    with pytest.raises(RuntimeError):
        cached_call(cache, "corpus-a", "question", 0, flaky, keep_known)

    answer, cached = cached_call(cache, "corpus-a", "question", 0, flaky, keep_known)
    assert calls["count"] == 2
    assert cached is False
    assert answer.answer == "second try"


def test_an_i_do_not_know_answer_is_not_kept(cache):
    model = CountingModel(answer="I do not know.")

    ask(cache, model)
    ask(cache, model)

    assert model.calls == 2
    assert is_unknown_reply("I don't have information on this in the provided context.")


def test_entry_201_pushes_out_the_oldest(cache):
    for number in range(200):
        cache.put("corpus-a", f"question {number}", 0, number)

    cache.put("corpus-a", "question 200", 0, 200)

    assert len(cache) == 200
    assert cache.get("corpus-a", "question 0", 0) is None
    assert cache.get("corpus-a", "question 1", 0) == 1
    assert cache.get("corpus-a", "question 200", 0) == 200


def test_an_entry_is_kept_for_one_hour():
    now = [1000.0]
    cache = AnswerCache(ttl_seconds=3600, clock=lambda: now[0])
    cache.put("corpus-a", "question", 0, "an answer")

    now[0] += 3599
    assert cache.get("corpus-a", "question", 0) == "an answer"

    now[0] += 2
    assert cache.get("corpus-a", "question", 0) is None


def test_the_ask_log_still_writes_a_line_for_a_cached_answer(tmp_path, monkeypatch):
    log_file = tmp_path / "ask_log.jsonl"
    monkeypatch.setattr(ask_log, "LOG_FILE", log_file)
    cache = AnswerCache()
    model = CountingModel()

    def run():
        answer, _ = ask(cache, model)
        return answer

    ask_log.logged("demo", "What is MCP?", run)
    ask_log.logged("demo", "What is MCP?", run)

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert model.calls == 1
    assert lines[1]["sources"] == ["source.md"]


def test_the_answer_path_is_wired_to_the_cache():
    api = (Path(__file__).parents[1] / "api" / "main.py").read_text(encoding="utf-8")
    assert "from src.answer_cache import" in api
    assert "cached_call(" in api
    assert "cached: bool = False" in api


def test_the_real_answer_path_keeps_each_search_apart(monkeypatch):
    from types import SimpleNamespace
    from api import main
    calls = []
    level = {"now": "high_confidence"}

    def model(stack, query, chunks):
        calls.append(len(chunks))
        return {"answer": "Forty two.", "sources": ["a.md"]}, main.CitationCheck(checked=0, supported=0, citations=[]), level["now"], []
    monkeypatch.setattr(main, "_generate_and_check", model)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(main, "build_clarifying_question", lambda chunks: "Which one?")
    found = [{"content": str(i), "metadata": {}} for i in range(9)]
    stack = SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "c", "corpus_mark": 1},
        retriever=SimpleNamespace(retrieve_hybrid=lambda q, top_k=5: found, top_k=5, feedback_store=None),
        reranker=SimpleNamespace(rerank=lambda q, r, top_k: r[:top_k]))

    assert main._answer(stack, "How many?", 3).cached is False
    assert main._answer(stack, "how  many?", 3).cached is True
    assert main._answer(stack, "How many?", 7).cached is False  # more passages asked for: a new search
    assert calls == [3, 7]
    level["now"] = "insufficient_evidence"
    assert main._answer(stack, "Something else?", 3).cached is False
    assert main._answer(stack, "Something else?", 3).cached is False  # a weak answer is tried again
