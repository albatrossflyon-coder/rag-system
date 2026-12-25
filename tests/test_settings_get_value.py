"""Tests for get_value(), the env/.env/default reader in the fallback Settings.

get_value() is nested inside Settings.__init__, and that fallback only exists
when pydantic_settings is unavailable. The fixture below reloads config.settings
with that import blocked, so these tests exercise get_value() on every machine,
including machines where pydantic_settings is installed.
"""
import importlib
import sys

import pytest

import config.settings as settings_module

# Every name the fallback Settings reads, so the host environment cannot leak in.
ENV_NAMES = [
    "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL",
    "PINECONE_API_KEY", "COHERE_API_KEY", "PINECONE_INDEX", "PINECONE_ENVIRONMENT",
    "DEPLOYMENT_ENV", "FRONTEND_URL", "API_PORT", "PUBLIC_DEPLOYMENT",
    "CORPUS_PATH", "DEMO_CORPUS_PATH", "EVAL_THRESHOLD_FAITHFULNESS",
    "EVAL_THRESHOLD_RELEVANCE", "RAGAS_BATCH_SIZE", "RETRIEVAL_TOP_K",
    "RERANK_TOP_K", "ACTIVE_FOCUS_TOPICS", "CHUNK_MAX_TOKENS", "CHUNK_OVERLAP",
    "RAG_ROUTER_ENABLED", "LOG_QUESTION_TEXT",
]


@pytest.fixture
def fallback(tmp_path, monkeypatch):
    """Load the no-pydantic Settings and point its .env lookup at tmp_path."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    # A None entry makes ``from pydantic_settings import ...`` raise ImportError
    # even when the package is installed, so the fallback branch is always used.
    monkeypatch.setitem(sys.modules, "pydantic_settings", None)
    module = importlib.reload(settings_module)
    assert module.BaseSettings is None
    monkeypatch.setattr(module, "BASE_DIR", tmp_path)
    try:
        yield module
    finally:
        monkeypatch.undo()
        importlib.reload(settings_module)


def load(module):
    return module.Settings()


def test_a_missing_value_uses_the_default(fallback):
    settings = load(fallback)
    assert settings.api_port == 8000
    assert settings.pinecone_index == "rag-production"
    assert settings.anthropic_model == "claude-sonnet-4-6"


def test_an_environment_value_is_used_and_cast(fallback, monkeypatch):
    monkeypatch.setenv("API_PORT", "9000")
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("PINECONE_INDEX", "rag-staging")
    monkeypatch.setenv("EVAL_THRESHOLD_FAITHFULNESS", "0.5")
    settings = load(fallback)
    assert settings.api_port == 9000 and isinstance(settings.api_port, int)
    assert settings.public_deployment is True
    assert settings.pinecone_index == "rag-staging"
    assert settings.eval_threshold_faithfulness == 0.5


def test_a_dotenv_value_is_used_when_the_environment_has_none(fallback):
    (fallback.BASE_DIR / ".env").write_text("API_PORT=7000\nRAGAS_BATCH_SIZE=3\n", encoding="utf-8")
    settings = load(fallback)
    assert settings.api_port == 7000
    assert settings.eval_batch_size == 3


def test_the_environment_wins_over_the_dotenv_file(fallback, monkeypatch):
    (fallback.BASE_DIR / ".env").write_text("API_PORT=7000\n", encoding="utf-8")
    monkeypatch.setenv("API_PORT", "9000")
    assert load(fallback).api_port == 9000


def test_an_empty_environment_value_falls_through_to_the_dotenv_file(fallback, monkeypatch):
    (fallback.BASE_DIR / ".env").write_text("API_PORT=7000\n", encoding="utf-8")
    monkeypatch.setenv("API_PORT", "")
    assert load(fallback).api_port == 7000


def test_an_empty_value_with_nothing_behind_it_uses_the_default(fallback, monkeypatch):
    # Old get_value() passed "" to int(), which raised ValueError.
    monkeypatch.setenv("API_PORT", "")
    assert load(fallback).api_port == 8000


def test_an_empty_dotenv_value_uses_the_default(fallback):
    # Old get_value() passed "" from the .env file to int(), which raised ValueError.
    (fallback.BASE_DIR / ".env").write_text("API_PORT=\n", encoding="utf-8")
    assert load(fallback).api_port == 8000


def test_zero_and_false_are_values_not_missing(fallback, monkeypatch):
    monkeypatch.setenv("API_PORT", "0")
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "false")
    settings = load(fallback)
    assert settings.api_port == 0
    assert settings.public_deployment is False


def test_a_broken_value_raises_instead_of_being_silently_ignored(fallback, monkeypatch):
    monkeypatch.setenv("API_PORT", "not-a-number")
    with pytest.raises(ValueError):
        load(fallback)
