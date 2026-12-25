"""Card 2168: name and test produce() in api/main.py.

`produce()` is the nested producer inside `_answer()` (api/main.py:163). It
decides four things: rerank or the router's short route, the sufficiency retry
with a widened retrieval window, recording feedback when that retry resolves,
and whether the answer is an answer or a clarifying question.

It is not importable on its own, so every test here drives the real `produce()`
through the real `_answer()` with stand-in stack components (a retriever that
records its calls and validates its query like the real one, a reranker, a
scripted `_generate_and_check`) and a temporary cache. No corpus, network, key
or service is touched.
"""

from types import SimpleNamespace

import pytest

def _load_api_main():
    try:
        from api import main as _main
        return _main
    except ImportError:
        import importlib.util, sys, types
        from pathlib import Path
        from unittest import mock

        class _FakeHTTPException(Exception):
            def __init__(self, status_code=500, detail=None):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FakeApp:
            def __init__(self, *args, **kwargs):
                pass
            def __getattr__(self, name):
                return lambda *args, **kwargs: (lambda fn: fn)

        def _mod(name, **attrs):
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            return m

        fake_stack = SimpleNamespace(
            pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 0, "rag_router_enabled": False},
            retriever=None, reranker=None, generator=None,
        )
        stubs = {
            "fastapi": _mod("fastapi", __path__=[], FastAPI=_FakeApp, HTTPException=_FakeHTTPException),
            "fastapi.middleware": _mod("fastapi.middleware", __path__=[]),
            "fastapi.middleware.cors": _mod("fastapi.middleware.cors", CORSMiddleware=object),
            "chromadb": _mod("chromadb", PersistentClient=object),
            "fastembed": _mod("fastembed", TextEmbedding=object),
            "src.pipeline": _mod("src.pipeline", build_rag_stack=lambda **kwargs: fake_stack, bootstrap_corpus=lambda *args, **kwargs: None),
            "src.agent.graph": _mod("src.agent.graph", build_agent=lambda *args, **kwargs: None),
        }
        repo_root = Path(__file__).resolve().parents[1]
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("api_main_produce_test", repo_root / "api" / "main.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        return mod

main = _load_api_main()
from src.answer_cache import AnswerCache

ASK_TOP_K = 10  # the server's retrieval_top_k, the window /ask really retrieves


class RetrieverStandIn:
    """Records each retrieve call and behaves like the real retriever."""

    def __init__(self, documents, top_k=ASK_TOP_K, feedback_store=None):
        self.documents = documents
        self.top_k = top_k
        self.feedback_store = feedback_store
        self.calls = []

    def retrieve_hybrid(self, query, top_k=None):
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
        self.calls.append(top_k)
        return [dict(document) for document in self.documents[:top_k or self.top_k]]


class RerankerStandIn:
    def __init__(self, score=0.8):
        self.score = score
        self.calls = []

    def rerank(self, query, documents, top_k=5):
        self.calls.append((len(documents), top_k))
        return [dict(document, rerank_score=self.score) for document in documents[:top_k]]


class FeedbackStandIn:
    def __init__(self):
        self.recorded = []

    def record_resolution(self, query, sources):
        self.recorded.append((query, list(sources)))


def make_stack(*, documents=ASK_TOP_K, top_k=ASK_TOP_K, feedback_store=None,
               router_enabled=False):
    """A stand-in stack shaped like the real one, with a temporary corpus identity."""
    pages = [{"content": f"Passage about topic {i}.", "source": f"doc{i}.md"}
             for i in range(documents)]
    return SimpleNamespace(
        retriever=RetrieverStandIn(pages, top_k=top_k, feedback_store=feedback_store),
        reranker=RerankerStandIn(),
        generator=object(),  # _generate_and_check is always replaced in these tests
        pipeline_state={
            "ready": True,
            "corpus": "stand_in_corpus",
            "corpus_mark": 7,
            "rag_router_enabled": router_enabled,
        },
    )


def answer_with(monkeypatch, stack, query, top_k=None,
                levels=None, clarify_question="Which source did you mean?"):
    """Run the real produce() inside _answer(), with a scripted generation step."""
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(main, "build_clarifying_question", lambda context: clarify_question)
    scripted = list(levels or ["high_confidence"])
    generated = []

    def generate_and_check(active_stack, active_query, reranked):
        confidence = scripted.pop(0) if len(scripted) > 1 else scripted[0]
        generated.append((confidence, len(reranked)))
        check = main.CitationCheck(checked=1, supported=1, citations=[])
        response = {"answer": f"Answer from {len(reranked)} passages. [Source: a.md]",
                    "sources": ["a.md"]}
        return response, check, confidence, []

    monkeypatch.setattr(main, "_generate_and_check", generate_and_check)
    return main._answer(stack, query, top_k), generated


def test_produce_normal_case_reranks_and_caches(monkeypatch):
    stack = make_stack()
    result, generated = answer_with(monkeypatch, stack, "Compare A and B")

    assert result.answer.startswith("Answer from 5 passages.")
    assert result.confidence == "high_confidence"
    assert result.action == "answer"
    assert result.retrieval_retried is False
    assert result.clarifying_question is None
    assert result.question_kind == "compare_two_things"
    assert result.steps_run == ["retrieve", "rerank", "generate"]
    assert result.cached is False
    assert stack.retriever.calls == [None]  # no override: the retriever's own window
    assert stack.reranker.calls == [(ASK_TOP_K, 5)]  # reranked down to rerank_top_k
    assert generated == [("high_confidence", 5)]

    # A second identical ask is served from the cache: no new retrieval or generation.
    again = main._answer(stack, "Compare A and B", None)
    assert again.cached is True
    assert stack.retriever.calls == [None]
    assert len(generated) == 1


def test_produce_short_route_skips_rerank(monkeypatch):
    stack = make_stack(router_enabled=True)
    result, generated = answer_with(monkeypatch, stack, "What is MCP?")

    assert result.question_kind == "one_fact"
    assert result.steps_run == ["retrieve", "generate"]
    assert stack.reranker.calls == []
    assert generated == [("high_confidence", 5)]


@pytest.mark.parametrize("query", ["", "   "])
def test_produce_empty_input_is_refused_and_nothing_is_cached(monkeypatch, query):
    stack = make_stack()
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(main, "_generate_and_check",
                        lambda *args: pytest.fail("generation must not run for an empty query"))

    with pytest.raises(ValueError, match="Query cannot be empty"):
        main._answer(stack, query, None)

    assert stack.retriever.calls == []
    assert len(main.ANSWER_CACHE) == 0


def test_produce_empty_retrieval_is_a_broken_input_not_an_empty_answer(monkeypatch):
    # Card 2104: nothing retrieved returns an honest refusal without calling the generator or caching.
    stack = make_stack(documents=0)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())

    def generate_and_check(active_stack, active_query, reranked):
        if not reranked:
            raise AssertionError("generator must not be called when retrieval is empty")
        return ({"answer": "Now grounded. [Source: a.md]", "sources": ["a.md"]},
                main.CitationCheck(checked=1, supported=1, citations=[]),
                "high_confidence", [])

    monkeypatch.setattr(main, "_generate_and_check", generate_and_check)
    refusal = main._answer(stack, "What is MCP?", None)
    assert refusal.confidence == "insufficient_evidence"
    assert refusal.sources == []
    assert refusal.answer == "I don't have information on this in the provided context."
    assert len(main.ANSWER_CACHE) == 0

    stack.retriever.documents = [{"content": "MCP is a protocol.", "source": "a.md"}]
    assert main._answer(stack, "What is MCP?", None).answer == "Now grounded. [Source: a.md]"


def test_produce_broken_generator_does_not_poison_the_cache(monkeypatch):
    stack = make_stack()
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    attempts = []

    def flaky(active_stack, active_query, reranked):
        attempts.append(len(reranked))
        if len(attempts) == 1:
            raise RuntimeError("generator broke")
        return ({"answer": "Recovered. [Source: a.md]", "sources": ["a.md"]},
                main.CitationCheck(checked=0, supported=0, citations=[]),
                "high_confidence", [])

    monkeypatch.setattr(main, "_generate_and_check", flaky)
    with pytest.raises(RuntimeError, match="generator broke"):
        main._answer(stack, "What is MCP?", None)
    assert len(main.ANSWER_CACHE) == 0

    assert main._answer(stack, "What is MCP?", None).answer == "Recovered. [Source: a.md]"
    assert attempts == [5, 5]  # the second ask really generated again


def test_produce_retry_widens_then_records_feedback(monkeypatch):
    feedback = FeedbackStandIn()
    stack = make_stack(feedback_store=feedback)
    result, generated = answer_with(
        monkeypatch, stack, "What is the obscure detail?",
        levels=["insufficient_evidence", "high_confidence"],
    )

    assert result.retrieval_retried is True
    assert result.confidence == "high_confidence"
    assert result.action == "answer"
    assert result.clarifying_question is None
    assert stack.retriever.calls == [None, ASK_TOP_K * 3]
    assert stack.reranker.calls == [(ASK_TOP_K, 5), (ASK_TOP_K, 10)]
    assert generated == [("insufficient_evidence", 5), ("high_confidence", 10)]
    assert feedback.recorded == [("What is the obscure detail?", ["a.md"])]


def test_produce_retry_without_feedback_store_still_answers(monkeypatch):
    stack = make_stack(feedback_store=None)
    result, _ = answer_with(
        monkeypatch, stack, "What is the obscure detail?",
        levels=["insufficient_evidence", "medium_confidence"],
    )
    assert result.retrieval_retried is True
    assert result.action == "answer"
    assert result.confidence == "medium_confidence"


def test_produce_retry_still_insufficient_asks_instead_of_answering(monkeypatch):
    feedback = FeedbackStandIn()
    stack = make_stack(feedback_store=feedback)
    result, generated = answer_with(
        monkeypatch, stack, "What is the capital of France?",
        levels=["insufficient_evidence", "insufficient_evidence"],
        clarify_question="Which source did you mean?",
    )

    assert result.retrieval_retried is True
    assert result.confidence == "insufficient_evidence"
    assert result.action == "clarify"
    assert result.clarifying_question == "Which source did you mean?"
    assert generated == [("insufficient_evidence", 5), ("insufficient_evidence", 10)]
    assert feedback.recorded == []  # a failed retry learns nothing
    assert len(main.ANSWER_CACHE) == 0  # an honest "I don't know" is not cached


def test_produce_short_route_retry_still_widens_the_window(monkeypatch):
    # The short route slices instead of reranking, but its retry still widens both.
    stack = make_stack(router_enabled=True)
    result, _ = answer_with(
        monkeypatch, stack, "List everything in the corpus",
        levels=["insufficient_evidence", "medium_confidence"],
    )

    assert result.steps_run == ["retrieve", "generate"]
    assert result.retrieval_retried is True
    assert result.action == "answer"
    assert stack.retriever.calls == [None, ASK_TOP_K * 3]
    assert stack.reranker.calls == [(ASK_TOP_K, 10)]  # only the retry reranks
