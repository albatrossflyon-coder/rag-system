"""Test for graph.py fault: classify_intent crashes when call_claude returns None.

call_claude() can return None when ANTHROPIC_API_KEY is unset and every fallback
provider is also missing -- _fallback_generate() raises RuntimeError in that
case, but if something catches RuntimeError, call_claude might not return anything.

More concretely: in the top-level call_claude(), when there is a key but the
request times out or gets a non-HTTPError URLError, _fallback_generate is called
which may also fail. The real crash path is: call_claude returns None when
llm_provider_configured() returns True but the actual request returns None or
raises something unexpected. A simpler and more reproducible proof: monkeypatch
call_claude to explicitly return None (simulating a provider misbehaving), and
show that classify_intent crashes the graph.
"""
import sys
import types
import unittest
from unittest.mock import patch

# Stand up the langgraph dependency without installing it
END = "__end__"

class _Compiled:
    def __init__(self, nodes, entry, cond, edges):
        self._nodes, self._entry, self._cond, self._edges = nodes, entry, cond, edges

    def invoke(self, state):
        cur = self._entry
        while cur != END:
            state = self._nodes[cur](state)
            if cur in self._cond:
                router, mapping = self._cond[cur]
                cur = mapping[router(state)]
            else:
                cur = self._edges[cur]
        return state

class _StateGraph:
    def __init__(self, state_type):
        self._nodes, self._cond, self._edges, self._entry = {}, {}, {}, None

    def add_node(self, name, fn):
        self._nodes[name] = fn

    def set_entry_point(self, name):
        self._entry = name

    def add_conditional_edges(self, name, fn, mapping):
        self._cond[name] = (fn, mapping)

    def add_edge(self, src, dst):
        self._edges[src] = dst

    def compile(self):
        return _Compiled(self._nodes, self._entry, self._cond, self._edges)


lg = types.ModuleType("langgraph")
lg.__path__ = []
lg_graph = types.ModuleType("langgraph.graph")
lg_graph.END = END
lg_graph.StateGraph = _StateGraph
sys.modules["langgraph"] = lg
sys.modules["langgraph.graph"] = lg_graph

from src.agent import graph as g


class _StubRetriever:
    def retrieve_hybrid(self, query):
        return [{"content": "x", "source": "x.md"}]


class _StubReranker:
    def rerank(self, query, docs, top_k):
        return docs[:top_k]


class GraphFaultTest(unittest.TestCase):
    def test_classify_intent_none_result_crashes_graph(self):
        """PROVES THE FAULT: classify_intent crashes with AttributeError when
        call_claude returns None. This is a real crash path -- call_claude can
        return None if the provider misbehaves or if a subclass/override returns
        None instead of a string."""
        def fake_call_claude_returns_none(system, message, max_tokens=0):
            # Simulate a provider that returned None instead of a string
            return None

        agent = g.build_agent(_StubRetriever(), _StubReranker())
        state = {"query": "test", "intent": "", "retrieved": [], "answer": "", "sources": []}

        with patch("src.agent.graph.call_claude", side_effect=fake_call_claude_returns_none):
            # BEFORE FIX: this raises AttributeError: 'NoneType' object has no attribute 'strip'
            # AFTER FIX: this should return safely with intent="answer" (the default fallback)
            result = agent.invoke(state)
            self.assertEqual(result["intent"], "answer")


if __name__ == "__main__":
    unittest.main()
