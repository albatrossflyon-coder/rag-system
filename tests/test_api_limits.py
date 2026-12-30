"""Card 5796: one slow question blocks nobody, errors keep their insides, odd input is refused."""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from src.answer_cache import AnswerCache
from tests.test_demo_ask import _answer, api_main  # noqa: F401  (api_main is a fixture)


def _call(main, *requests):
    """Send (method, path, body) requests side by side, give back [(status, json, seconds)]."""
    async def one(client, method, path, body):
        start = time.monotonic()
        reply = await client.request(method, path, json=body)
        return reply.status_code, reply.json(), time.monotonic() - start

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as client:
            return await asyncio.gather(*(one(client, *r) for r in requests))

    return asyncio.run(run())


def _ask(main, path="/demo/ask", **body):
    return _call(main, ("POST", path, {"query": "What is MCP?", **body}))[0]


def test_health_answers_while_a_slow_question_runs(api_main, monkeypatch):
    def slow(*args):
        time.sleep(1.5)
        return _answer(api_main)
    monkeypatch.setattr(api_main, "_ask", slow)
    asked, health = _call(api_main, ("POST", "/demo/ask", {"query": "What is MCP?"}), ("GET", "/health", None))
    assert (asked[0], health[0]) == (200, 200)
    assert health[2] < 1


@pytest.mark.parametrize("path", ["/ask", "/chat", "/demo/ask"])
def test_not_loaded_is_a_503(api_main, monkeypatch, path):
    monkeypatch.setitem(api_main.demo.pipeline_state, "ready", False)
    monkeypatch.setitem(api_main.personal.pipeline_state, "ready", False)
    status, reply, _ = _ask(api_main, path)
    assert (status, reply["detail"]) == (503, "Corpus not yet indexed.")


@pytest.mark.parametrize("path", ["/ask", "/chat", "/demo/ask"])
def test_an_unexpected_error_does_not_show_its_text(api_main, monkeypatch, path):
    def broken(*args):
        raise KeyError("/home/someone/private.json")
    monkeypatch.setitem(api_main.personal.pipeline_state, "ready", True)
    monkeypatch.setattr(api_main, "_ask", broken)
    monkeypatch.setattr(api_main, "agent", type("Agent", (), {"invoke": staticmethod(broken)}))
    status, reply, _ = _ask(api_main, path)
    assert (status, reply) == (500, {"detail": "Something went wrong. Please try again."})


@pytest.mark.parametrize("body, status", [
    ({"top_k": -5}, 422), ({"top_k": 0}, 422), ({"top_k": 21}, 422),
    ({"top_k": 1}, 200), ({"top_k": 20}, 200), ({"top_k": None}, 200), ({}, 200),
    ({"query": "x" * 2001}, 422), ({"query": "x" * 2000}, 200), ({"query": "  "}, 400),
])
def test_limits_of_a_question(api_main, monkeypatch, body, status):
    monkeypatch.setattr(api_main, "_ask", lambda *args: _answer(api_main))
    assert _ask(api_main, **body)[0] == status


def test_no_more_than_four_answers_at_once(api_main, monkeypatch):
    running, most, lock = [0], [0], threading.Lock()

    def answer(*args):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return _answer(api_main)
    monkeypatch.setattr(api_main, "_answer", answer)
    replies = _call(api_main, *[("POST", "/demo/ask", {"query": f"Question {i}"}) for i in range(12)])
    assert [r[0] for r in replies] == [200] * 12
    assert 1 < most[0] <= 4


def test_cache_takes_many_threads():
    cache = AnswerCache(max_entries=5, ttl_seconds=0.0001)

    def work(n):
        for i in range(2000):
            cache.put("c", f"q{(i + n) % 9}", 0, i)
            cache.get("c", f"q{i % 9}", 0)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert len(cache) <= 5
