"""Tests for the /eval/run endpoint in api/main.py."""

import asyncio
import importlib
import sys
import types
from pathlib import Path

import pytest
try:
    from fastapi import HTTPException
except ImportError:
    class HTTPException(Exception):
        def __init__(self, status_code=500, detail=None):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_benchmark


class _Stack:
    def __init__(self, pipeline_state):
        self.pipeline_state = pipeline_state


def _load_api_main(monkeypatch):
    """Import api/main.py with its heavyweight runtime dependencies stood in."""
    pipeline = types.ModuleType("src.pipeline")
    pipeline.build_rag_stack = lambda **kwargs: _Stack({"ready": False})
    pipeline.bootstrap_corpus = lambda *args, **kwargs: None

    ask_log = types.ModuleType("src.ask_log")
    ask_log.logged = lambda *args, **kwargs: None

    answer_cache = types.ModuleType("src.answer_cache")
    answer_cache.ANSWER_CACHE = object()
    answer_cache.as_cached = lambda answer: answer
    answer_cache.cached_call = lambda *args, **kwargs: (None, False)
    answer_cache.is_unknown_reply = lambda answer: False

    router = types.ModuleType("src.router")
    router.route_query = lambda query: {"question_kind": "general", "steps_to_run": []}

    verification = types.ModuleType("src.verification")
    for name in (
        "verify_citations",
        "assess_confidence",
        "parse_conflicts",
        "decide_action",
        "build_clarifying_question",
    ):
        setattr(verification, name, lambda *args, **kwargs: None)

    monkeypatch.setitem(sys.modules, "src.pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "src.ask_log", ask_log)
    monkeypatch.setitem(sys.modules, "src.answer_cache", answer_cache)
    monkeypatch.setitem(sys.modules, "src.router", router)
    monkeypatch.setitem(sys.modules, "src.verification", verification)

    # The public branch skips constructing the personal stack and agent. The
    # tests below set this back to False once the module is imported.
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    try:
        import fastapi  # noqa: F401
    except ImportError:
        class _FakeApp:
            def __init__(self, *args, **kwargs):
                pass
            def __getattr__(self, name):
                return lambda *args, **kwargs: (lambda fn: fn)
        fa = types.ModuleType("fastapi")
        fa.__path__ = []
        fa.FastAPI = _FakeApp
        fa.HTTPException = HTTPException
        mw = types.ModuleType("fastapi.middleware")
        mw.__path__ = []
        cors = types.ModuleType("fastapi.middleware.cors")
        cors.CORSMiddleware = object
        monkeypatch.setitem(sys.modules, "fastapi", fa)
        monkeypatch.setitem(sys.modules, "fastapi.middleware", mw)
        monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", cors)
    sys.modules.pop("api.main", None)
    main = importlib.import_module("api.main")
    monkeypatch.setattr(main.settings, "public_deployment", False)
    return main


@pytest.fixture
def api_main(monkeypatch):
    return _load_api_main(monkeypatch)


def test_public_deployment_returns_404(api_main, monkeypatch):
    monkeypatch.setattr(api_main.settings, "public_deployment", True)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(api_main.eval_run())

    assert caught.value.status_code == 404


def test_not_ready_corpus_returns_503(api_main, monkeypatch):
    monkeypatch.setattr(api_main, "personal", _Stack({"ready": False}))

    with pytest.raises(HTTPException) as caught:
        asyncio.run(api_main.eval_run())

    assert caught.value.status_code == 503


def test_ready_corpus_runs_the_benchmark_on_the_personal_stack(api_main, monkeypatch):
    stack = _Stack({"ready": True, "documents": 3, "chunks": 12})
    expected = {"total_queries": 2, "retrieval_hit_rate": 0.5, "results": []}
    calls = []

    def fake_run_benchmark(given_stack):
        calls.append(given_stack)
        return expected

    monkeypatch.setattr(api_main, "personal", stack)
    monkeypatch.setattr(eval_benchmark, "run_benchmark", fake_run_benchmark)

    assert asyncio.run(api_main.eval_run()) == expected
    assert calls == [stack]


@pytest.mark.parametrize("pipeline_state", [{}, {"documents": 0}, None])
def test_missing_or_broken_pipeline_state_is_treated_as_not_ready(api_main, monkeypatch, pipeline_state):
    monkeypatch.setattr(api_main, "personal", _Stack(pipeline_state))

    with pytest.raises(HTTPException) as caught:
        asyncio.run(api_main.eval_run())

    assert caught.value.status_code == 503


def test_missing_personal_stack_is_treated_as_not_ready(api_main, monkeypatch):
    monkeypatch.setattr(api_main, "personal", None)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(api_main.eval_run())

    assert caught.value.status_code == 503
