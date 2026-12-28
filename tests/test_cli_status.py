"""Card 2507: tests for cli.cmd_status().

The status command reads settings plus the pipeline_state returned by
query_local.build_pipeline(). These tests stand in both imports so no corpus,
vector store, service or real machine is touched.
"""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli


def _run_status(monkeypatch, capsys, tmp_path, pipeline_state, as_json=False):
    settings = SimpleNamespace(
        corpus_path=tmp_path / "corpus",
        deployment_env="local",
        public_deployment=False,
        api_port=8000,
        anthropic_api_key="",
        cohere_api_key="",
    )
    settings_module = ModuleType("config.settings")
    settings_module.settings = settings
    query_module = ModuleType("query_local")
    query_module.build_pipeline = lambda: (None, None, pipeline_state)
    monkeypatch.setitem(sys.modules, "config.settings", settings_module)
    monkeypatch.setitem(sys.modules, "query_local", query_module)

    argv = ["status", "--json"] if as_json else ["status"]
    args = cli.build_parser().parse_args(argv)
    assert cli.cmd_status(args) == 0
    return capsys.readouterr().out


def _field(output, name):
    return next(line for line in output.splitlines() if line.startswith(f"{name:22} :"))


def test_normal_status_prints_settings_and_pipeline_counts(monkeypatch, capsys, tmp_path):
    state = {"ready": True, "documents": 2, "chunks": 5, "sources": ["a.md", "b.md"]}

    output = _run_status(monkeypatch, capsys, tmp_path, state)

    assert _field(output, "corpus_path") == f"corpus_path            : {tmp_path / 'corpus'}"
    assert _field(output, "ready") == "ready                  : True"
    assert _field(output, "documents") == "documents              : 2"
    assert _field(output, "chunks") == "chunks                 : 5"
    assert _field(output, "sources") == "sources                : 2 chunks across 2 files (a.md, b.md)"


def test_json_status_reports_the_same_counts(monkeypatch, capsys, tmp_path):
    state = {"ready": True, "documents": 2, "chunks": 5, "sources": ["a.md", "b.md"]}

    payload = json.loads(_run_status(monkeypatch, capsys, tmp_path, state, as_json=True))

    assert payload["corpus_path"] == str(tmp_path / "corpus")
    assert payload["ready"] is True
    assert payload["documents"] == 2
    assert payload["chunks"] == 5
    assert payload["sources"] == ["a.md", "b.md"]


def test_empty_sources_still_prints_a_zero_count(monkeypatch, capsys, tmp_path):
    state = {"ready": False, "documents": 0, "chunks": 0, "sources": []}

    output = _run_status(monkeypatch, capsys, tmp_path, state)

    assert _field(output, "sources") == "sources                : 0 chunks across 0 files ()"


def test_empty_pipeline_state_reports_zeroes_instead_of_crashing(monkeypatch, capsys, tmp_path):
    output = _run_status(monkeypatch, capsys, tmp_path, {})

    assert _field(output, "ready") == "ready                  : False"
    assert _field(output, "documents") == "documents              : 0"
    assert _field(output, "chunks") == "chunks                 : 0"
    assert _field(output, "sources") == "sources                : 0 chunks across 0 files ()"


def test_missing_sources_key_does_not_hide_the_other_counts(monkeypatch, capsys, tmp_path):
    state = {"ready": True, "documents": 1, "chunks": 2}

    output = _run_status(monkeypatch, capsys, tmp_path, state)

    assert _field(output, "ready") == "ready                  : True"
    assert _field(output, "sources") == "sources                : 0 chunks across 0 files ()"


@pytest.mark.parametrize(
    ("broken_sources", "expected"),
    [
        (None, "sources                : 0 chunks across 0 files ()"),
        ("a.md", "sources                : 1 chunks across 1 files (a.md)"),
        (["a.md", None, 3], "sources                : 1 chunks across 1 files (a.md)"),
    ],
)
def test_broken_sources_are_handled_as_status_input(
    monkeypatch, capsys, tmp_path, broken_sources, expected
):
    state = {"ready": True, "documents": 1, "chunks": 2, "sources": broken_sources}

    output = _run_status(monkeypatch, capsys, tmp_path, state)

    assert _field(output, "sources") == expected
