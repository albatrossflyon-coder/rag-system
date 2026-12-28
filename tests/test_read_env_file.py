"""Tests for _read_env_file() in config/settings.py (fallback branch)."""
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

# Load config/settings.py with pydantic_settings unavailable, so it defines
# _read_env_file(), then put everything back for the other test files.
import config  # noqa: E402

_before = config.__dict__.get("settings")
with patch.dict(sys.modules, {"pydantic_settings": None}):
    sys.modules.pop("config.settings", None)
    settings_module = importlib.import_module("config.settings")
if _before is not None:
    config.settings = _before
_read_env_file = settings_module._read_env_file

REAL_DATA_LINES = [
    "# Claude API",
    "ANTHROPIC_API_KEY=[REDACTED]",
    "# Pinecone Vector DB",
    "PINECONE_API_KEY=[REDACTED]",
    "PINECONE_INDEX=rag-production",
    "PINECONE_ENVIRONMENT=us-west-2",
    "",
    "# Cohere Reranking",
    "COHERE_API_KEY=[REDACTED]",
    "RAG_ROUTER_ENABLED=false",
    "a line without equals",
]


def read_env(temp_dir: Path) -> dict[str, str]:
    """Run _read_env_file() with BASE_DIR pointed at a temp dir."""
    with patch.object(settings_module, "BASE_DIR", temp_dir):
        return _read_env_file()


def test_normal_case_reads_all_key_value_lines(tmp_path):
    (tmp_path / ".env").write_text("\n".join(REAL_DATA_LINES), encoding="utf-8")
    values = read_env(tmp_path)
    assert values["ANTHROPIC_API_KEY"] == "[REDACTED]"
    assert values["PINECONE_INDEX"] == "rag-production"
    assert values["RAG_ROUTER_ENABLED"] == "false"
    assert len(values) == 6


def test_missing_env_file_returns_empty(tmp_path):
    assert read_env(tmp_path) == {}


def test_empty_env_file_returns_empty(tmp_path):
    (tmp_path / ".env").write_text("", encoding="utf-8")
    assert read_env(tmp_path) == {}


def test_skips_comments_blank_lines_and_lines_without_equals(tmp_path):
    lines = [
        "# comment",
        "   ",
        "no equals here",
        "PINECONE_INDEX=rag-production",
        "invalid line without equals",
    ]
    (tmp_path / ".env").write_text("\n".join(lines), encoding="utf-8")
    values = read_env(tmp_path)
    assert values == {"PINECONE_INDEX": "rag-production"}


def test_value_containing_equals_is_kept_whole(tmp_path):
    # split("=", 1) keeps everything after the first '=' in the value
    (tmp_path / ".env").write_text("ANTHROPIC_BASE_URL=https://example.com/x?y=1", encoding="utf-8")
    values = read_env(tmp_path)
    assert values["ANTHROPIC_BASE_URL"] == "https://example.com/x?y=1"


def test_whitespace_around_key_and_value_is_stripped(tmp_path):
    (tmp_path / ".env").write_text("  PINECONE_INDEX  =  rag-production  ", encoding="utf-8")
    values = read_env(tmp_path)
    assert values["PINECONE_INDEX"] == "rag-production"


def test_line_without_key_is_skipped(tmp_path):
    # broken input: '=value' has no key and must not create an empty-name entry
    (tmp_path / ".env").write_text("=value\nPINECONE_INDEX=rag-production", encoding="utf-8")
    values = read_env(tmp_path)
    assert "" not in values
    assert values == {"PINECONE_INDEX": "rag-production"}
