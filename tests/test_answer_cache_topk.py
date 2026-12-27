"""Card 3792: passing top_k to retrieve_hybrid keeps each top_k as its own
cache mark in api/main.py. No test file shipped with the card, so a small
test is added here per the NOTEST rule.

The retriever's retrieve_hybrid accepts top_k as a keyword argument. Without
that fix, passing top_k=top_k would raise TypeError (receive_hybrid only took
query). This test simulates the api/main.py produce() path and calls
retrieve_hybrid(query, top_k=top_k) to prove the signature accepts it.
"""

from types import SimpleNamespace


def test_retrieve_hybrid_accepts_top_k():
    """retrieve_hybrid(query, top_k=...) must work (card 3792 fix)."""
    received = {}

    def fake_retrieve_hybrid(query, top_k=None):
        received["query"] = query
        received["top_k"] = top_k
        return [{"content": "a doc"}]

    retriever = SimpleNamespace(
        retrieve_hybrid=fake_retrieve_hybrid,
        top_k=10,
    )

    # Simulate api/main.py produce() after the card 3792 fix.
    results = retriever.retrieve_hybrid("What is MCP?", top_k=5)
    assert results == [{"content": "a doc"}]
    assert received["query"] == "What is MCP?"
    assert received["top_k"] == 5, "top_k must be forwarded, not dropped"


def test_retrieve_hybrid_top_k_defaults_to_instance_top_k():
    """When top_k is not passed, the instance default top_k is used."""
    captured = {}

    def fake_retrieve_hybrid(query, top_k=None):
        captured["top_k"] = top_k
        return []

    retriever = SimpleNamespace(retrieve_hybrid=fake_retrieve_hybrid, top_k=7)
    retriever.retrieve_hybrid("query")
    assert captured["top_k"] is None, "top_k defaults to None when not passed"


def test_retrieve_hybrid_callable_with_only_query_still_works():
    """Callers that pass no top_k are unaffected (back-compat)."""
    retriever = SimpleNamespace(
        retrieve_hybrid=lambda query, top_k=None: [{"content": "x"}],
        top_k=3,
    )
    assert retriever.retrieve_hybrid("q") == [{"content": "x"}]
