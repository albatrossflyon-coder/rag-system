"""Tests for the /health endpoint state decisions (card 2460).

/health has no request body. Its input is the personal and demo pipeline
states, so the cases below use the keys and value types from
src.pipeline.new_pipeline_state(). FastAPI and the RAG stack are stand-ins:
no service starts, no model loads, and no real corpus is read.
"""

import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeApp:
    """The part of FastAPI that api/main.py uses at import time."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: (lambda function: function)


def _module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _state(ready=False, documents=0, chunks=0):
    return {
        "ready": ready,
        "documents": documents,
        "chunks": chunks,
        "sources": [],
        "corpus_mark": 0,
        "rag_router_enabled": False,
    }


def _load_api_main():
    settings = SimpleNamespace(
        public_deployment=True,
        frontend_url="http://localhost:3000",
        corpus_path=REPO_ROOT / "data" / "corpus",
        demo_corpus_path=REPO_ROOT / "data" / "corpus-demo",
        retrieval_top_k=10,
        rerank_top_k=5,
        chunk_max_tokens=1024,
        chunk_overlap=100,
        cohere_api_key=None,
        rag_router_enabled=False,
        deployment_env="local",
        active_focus_topics="job search,rag-system",
    )
    noop = lambda *args, **kwargs: None
    verification = _module(
        "src.verification",
        **{
            name: noop
            for name in (
                "verify_citations",
                "assess_confidence",
                "parse_conflicts",
                "decide_action",
                "build_clarifying_question",
            )
        },
    )
    stubs = {
        "fastapi": _module(
            "fastapi",
            __path__=[],
            FastAPI=_FakeApp,
            HTTPException=type("HTTPException", (Exception,), {}),
        ),
        "fastapi.concurrency": _module("fastapi.concurrency", run_in_threadpool=noop),
        "fastapi.middleware": _module("fastapi.middleware", __path__=[]),
        "fastapi.middleware.cors": _module("fastapi.middleware.cors", CORSMiddleware=object),
        "pydantic": _module("pydantic", BaseModel=type("BaseModel", (), {}), Field=noop),
        "src.pipeline": _module(
            "src.pipeline",
            build_rag_stack=lambda *args, **kwargs: SimpleNamespace(pipeline_state=_state()),
            bootstrap_corpus=noop,
        ),
        "src.ask_log": _module("src.ask_log", logged=noop),
        "src.answer_cache": _module(
            "src.answer_cache",
            ANSWER_CACHE=object(),
            as_cached=lambda answer: answer,
            cached_call=noop,
            is_unknown_reply=lambda answer: False,
        ),
        "src.router": _module("src.router", route_query=lambda *args, **kwargs: {}),
        "src.verification": verification,
        "config.settings": _module("config.settings", settings=settings),
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            "api_main_health_under_test", REPO_ROOT / "api" / "main.py"
        )
        api_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api_main)
    return api_main, settings


api_main, settings = _load_api_main()


class HealthEndpointTests(unittest.TestCase):
    def setUp(self):
        self.saved_public = settings.public_deployment
        self.saved_personal = api_main.personal
        self.saved_demo = api_main.demo

    def tearDown(self):
        settings.public_deployment = self.saved_public
        api_main.personal = self.saved_personal
        api_main.demo = self.saved_demo

    def _response(self, public, personal_state, demo_state):
        settings.public_deployment = public
        api_main.personal = None if personal_state is None else SimpleNamespace(pipeline_state=personal_state)
        api_main.demo = SimpleNamespace(pipeline_state=demo_state)
        return asyncio.run(api_main.health())

    def test_each_branch_that_changes_the_answer(self):
        cases = [
            (
                "public, demo ready",
                True,
                None,
                _state(True, 4, 9),
                {"status": "ok", "demo": {"documents": 4, "chunks": 9}},
            ),
            (
                "public, demo not ready",
                True,
                None,
                _state(False, 0, 0),
                {"status": "initializing", "demo": {"documents": 0, "chunks": 0}},
            ),
            (
                "private, both ready",
                False,
                _state(True, 2, 6),
                _state(True, 4, 9),
                {
                    "status": "ok",
                    "demo": {"documents": 4, "chunks": 9},
                    "personal": {"documents": 2, "chunks": 6},
                },
            ),
            (
                "private, personal not ready",
                False,
                _state(False, 0, 0),
                _state(True, 4, 9),
                {
                    "status": "initializing",
                    "demo": {"documents": 4, "chunks": 9},
                    "personal": {"documents": 0, "chunks": 0},
                },
            ),
            (
                "private, demo not ready",
                False,
                _state(True, 2, 6),
                _state(False, 0, 0),
                {
                    "status": "initializing",
                    "demo": {"documents": 0, "chunks": 0},
                    "personal": {"documents": 2, "chunks": 6},
                },
            ),
        ]
        for label, public, personal_state, demo_state, expected in cases:
            with self.subTest(label):
                self.assertEqual(self._response(public, personal_state, demo_state), expected)

    def test_empty_or_missing_state_is_reported_as_initializing(self):
        self.assertEqual(
            self._response(False, {}, {"documents": 3, "chunks": 7}),
            {
                "status": "initializing",
                "demo": {"documents": 3, "chunks": 7},
                "personal": {"documents": 0, "chunks": 0},
            },
        )

    def test_broken_state_does_not_crash_or_report_bad_counts(self):
        self.assertEqual(
            self._response(
                False,
                {"ready": True, "documents": "2", "chunks": 5},
                None,
            ),
            {
                "status": "initializing",
                "demo": {"documents": 0, "chunks": 0},
                "personal": {"documents": 0, "chunks": 5},
            },
        )


if __name__ == "__main__":
    unittest.main()
