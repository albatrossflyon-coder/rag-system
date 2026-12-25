"""Tests for best_table_row() in eval_benchmark.py.

Read the function and one caller first.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_benchmark


def _make_finance_text():
    """Return the real finance sample shaped like the caller sends."""
    return eval_benchmark.load_finance_sample(REPO_ROOT / "data/corpus-demo")


def test_best_table_row_normal_case():
    """Normal case: query matches a row label in the finance sample.

    run_finance_benchmark sends finance_texts shaped like this.
    """
    text = _make_finance_text()
    assert eval_benchmark.best_table_row("What was Revenue in FY2025?", [text]) == "Revenue"
    assert eval_benchmark.best_table_row("What is Net income for FY2023 plus FY2024?", [text]) == "Net income"
    assert eval_benchmark.best_table_row("What is Operating income for FY2024 plus FY2025?", [text]) == "Operating income"


def test_best_table_row_multiple_chunks():
    """Multiple table chunks: scores all labels together, not per-chunk.

    run_finance_benchmark sends one entry per retrieved chunk.
    """
    text = _make_finance_text()
    result = eval_benchmark.best_table_row("operating income", [text, text])
    assert result == "Operating income"


def test_best_table_row_empty_texts():
    """Empty input: no labels found, branch 1 (if not labels: return "")."""
    assert eval_benchmark.best_table_row("What was Revenue in FY2025?", []) == ""


def test_best_table_row_no_table_prose():
    """Broken input: text has no markdown table, branch 1."""
    assert eval_benchmark.best_table_row("What was Revenue in FY2025?", ["just some prose"]) == ""


def test_best_table_row_none_in_texts():
    """Broken input: chunk has None content, should not crash."""
    text = _make_finance_text()
    # A document dict with no "content" key yields None via .get("content", "")
    result = eval_benchmark.best_table_row("What was Revenue in FY2025?", [text, None])
    assert result == "Revenue"


def test_best_table_row_branch_max_coverage():
    """Max scoring: verify max picks the right row, covering every score dimension."""
    text = _make_finance_text()
    # Exact match on label name - should win
    assert eval_benchmark.best_table_row("Revenue", [text]) == "Revenue"
    # No label term overlap - tiebreak by label length then label name
    assert eval_benchmark.best_table_row("zzz unknown", [text]) in (
        "Operating expenses", "Operating income")
