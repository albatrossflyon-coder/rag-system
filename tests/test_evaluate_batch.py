"""Tests for RagasEvaluator.evaluate_batch and its decision branches.

Ragas/datasets are not installed here, so the metric stack is replaced with
stand-ins; no network, no keys and no external packages are used.
"""
import contextlib
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation import ragas_evaluator
from evaluation.ragas_evaluator import RagasEvaluator


class _Series:
    def __init__(self, values):
        self._values = list(values)

    def mean(self):
        return sum(self._values) / len(self._values)


class _Frame:
    def __init__(self, columns):
        self._columns = columns

    def __getitem__(self, name):
        return _Series(self._columns[name])


class _EvalResult:
    def __init__(self, columns):
        self._columns = columns

    def to_pandas(self):
        return _Frame(self._columns)


class _Dataset:
    def __init__(self, data):
        self.data = data

    @classmethod
    def from_dict(cls, data):
        return cls(data)


def _install_standins(columns, dataset_cls=None, on_evaluate=None):
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(ragas_evaluator, "_RAGAS_AVAILABLE", True))
    stack.enter_context(mock.patch.object(ragas_evaluator, "Dataset", dataset_cls or _Dataset, create=True))
    metrics = [object(), object(), object()]
    for name, metric in zip(("faithfulness", "answer_relevancy", "context_precision"), metrics):
        stack.enter_context(mock.patch.object(ragas_evaluator, name, metric, create=True))

    def fake_evaluate(dataset, metrics=None):
        if on_evaluate is not None:
            on_evaluate(dataset, metrics)
        return _EvalResult(columns)

    stack.enter_context(mock.patch.object(ragas_evaluator, "evaluate", fake_evaluate, create=True))
    return stack


def _sample_results():
    """Shape of the dicts evaluate_batch expects: question, answer, contexts."""
    return [
        {
            "question": "What does MCP stand for?",
            "answer": "Model Context Protocol.",
            "contexts": ["data/corpus/mcp-protocol.md: MCP stands for Model Context Protocol."],
        },
        {
            "question": "Which transport is used now?",
            "answer": "stdio.",
            "contexts": ["data/corpus/superintendent-mcp.md: currently uses stdio transport."],
        },
    ]


def test_evaluate_batch_unavailable_raises():
    evaluator = RagasEvaluator()
    with mock.patch.object(ragas_evaluator, "_RAGAS_AVAILABLE", False):
        try:
            evaluator.evaluate_batch(_sample_results())
        except RuntimeError as exc:
            assert "ragas" in str(exc)
        else:
            raise AssertionError("expected RuntimeError when ragas is unavailable")


def test_evaluate_batch_normal_case():
    seen = {}

    def record(dataset, metrics):
        seen["data"] = dataset.data
        seen["metrics"] = [type(m).__name__ for m in metrics]

    columns = {
        "faithfulness": [0.85],
        "answer_relevancy": [0.9],
        "context_precision": [0.8],
    }
    with _install_standins(columns, on_evaluate=record):
        out = RagasEvaluator().evaluate_batch(_sample_results())

    # Verify the data structure sent to Dataset.from_dict
    assert "question" in seen["data"]
    assert "answer" in seen["data"]
    assert "contexts" in seen["data"]
    # Verify we got a dict with expected keys
    assert "faithfulness" in out
    assert "answer_relevancy" in out
    assert "context_precision" in out
    assert "passed" in out
    # Since mean of [0.85] = 0.85 etc.
    assert abs(out["faithfulness"] - 0.85) < 1e-9
    assert abs(out["answer_relevancy"] - 0.9) < 1e-9
    assert abs(out["context_precision"] - 0.8) < 1e-9
    # The 'and' branch: faithfulness >= threshold (0.75) and relevancy >= threshold (0.80)
    assert out["passed"] is True


def test_evaluate_batch_fails_when_relevancy_below_threshold():
    columns = {
        "faithfulness": [0.95],
        "answer_relevancy": [0.5],
        "context_precision": [0.9],
    }
    with _install_standins(columns):
        out = RagasEvaluator().evaluate_batch(_sample_results()[:1])
    assert abs(out["faithfulness"] - 0.95) < 1e-9
    assert abs(out["answer_relevancy"] - 0.5) < 1e-9
    # 'and' branch: relevancy (0.5) < threshold (0.80) so passed is False
    assert out["passed"] is False


def test_evaluate_batch_fails_when_faithfulness_below_threshold():
    columns = {
        "faithfulness": [0.5],
        "answer_relevancy": [0.95],
        "context_precision": [0.9],
    }
    with _install_standins(columns):
        out = RagasEvaluator().evaluate_batch(_sample_results()[:1])
    assert abs(out["faithfulness"] - 0.5) < 1e-9
    assert abs(out["answer_relevancy"] - 0.95) < 1e-9
    # 'and' branch: faithfulness (0.5) < threshold (0.75) so passed is False
    assert out["passed"] is False


def test_evaluate_batch_empty_input():
    calls = []
    columns = {
        "faithfulness": [0.0],
        "answer_relevancy": [0.0],
        "context_precision": [0.0],
    }
    with _install_standins(columns, on_evaluate=lambda ds, m: calls.append(ds)):
        out = RagasEvaluator().evaluate_batch([])
    # The guard should prevent ragas from being called at all
    assert len(calls) == 0, "empty batch must not be sent to ragas"
    assert abs(out["faithfulness"] - 0.0) < 1e-9
    assert abs(out["answer_relevancy"] - 0.0) < 1e-9
    assert abs(out["context_precision"] - 0.0) < 1e-9
    assert out["passed"] is False


def test_evaluate_batch_missing_input():
    columns = {
        "faithfulness": [0.0],
        "answer_relevancy": [0.0],
        "context_precision": [0.0],
    }
    with _install_standins(columns):
        out = RagasEvaluator().evaluate_batch(None)
    assert abs(out["faithfulness"] - 0.0) < 1e-9
    assert abs(out["answer_relevancy"] - 0.0) < 1e-9
    assert abs(out["context_precision"] - 0.0) < 1e-9
    assert out["passed"] is False


def test_evaluate_batch_broken_input_missing_required_field():
    broken = [{"question": "What does MCP stand for?", "answer": "Model Context Protocol."}]
    columns = {
        "faithfulness": [0.9],
        "answer_relevancy": [0.9],
        "context_precision": [0.9],
    }
    with _install_standins(columns):
        try:
            RagasEvaluator().evaluate_batch(broken)
        except KeyError as exc:
            assert "contexts" in str(exc)
        else:
            raise AssertionError("expected KeyError for a result missing contexts")


def test_evaluate_batch_none_element_raises_clear_error():
    """A None element in the results list must raise a TypeError with a clear message.

    Old code crashes inside the list comprehension: TypeError: 'NoneType' object is not subscriptable.
    Fixed code pre-validates the batch and names the offending entry.
    """
    columns = {
        "faithfulness": [0.85],
        "answer_relevancy": [0.9],
        "context_precision": [0.8],
    }
    with _install_standins(columns):
        try:
            RagasEvaluator().evaluate_batch(
                [{"question": "q", "answer": "a", "contexts": ["c"]}, None]
            )
        except TypeError as exc:
            assert "result entry 1 must be a dict" in str(exc), \
                f"expected descriptive message naming the bad entry, got: {exc}"
        else:
            raise AssertionError("expected TypeError for None entry in batch")
