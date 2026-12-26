import io
import json
import sys
import unittest
from unittest.mock import MagicMock, patch
from urllib import error
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.claude_generator import call_claude, build_guarded_context


def _mock_response(text: str, usage: dict):
    body = json.dumps({"content": [{"type": "text", "text": text}], "usage": usage}).encode("utf-8")
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value.read.return_value = body
    return mock_cm


class CallClaudeUsageTests(unittest.TestCase):
    @patch("src.generation.claude_generator.settings")
    @patch("src.generation.claude_generator.request.urlopen")
    def test_default_call_returns_text_only(self, mock_urlopen, mock_settings):
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.anthropic_base_url = None
        mock_urlopen.return_value = _mock_response("hello", {"input_tokens": 10, "output_tokens": 5})

        result = call_claude("system", "user")
        self.assertEqual(result, "hello")

    @patch("src.generation.claude_generator.settings")
    @patch("src.generation.claude_generator.request.urlopen")
    def test_return_usage_true_returns_text_and_usage(self, mock_urlopen, mock_settings):
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.anthropic_base_url = None
        mock_urlopen.return_value = _mock_response("hello", {"input_tokens": 10, "output_tokens": 5})

        text, usage = call_claude("system", "user", return_usage=True)
        self.assertEqual(text, "hello")
        self.assertEqual(usage, {"input_tokens": 10, "output_tokens": 5})


class CallClaudeFallbackTests(unittest.TestCase):
    """A missing/failed Anthropic key must route to a fallback provider, not crash."""

    @patch("src.generation.claude_generator._call_openai_compatible")
    @patch("src.generation.claude_generator.os.getenv")
    @patch("src.generation.claude_generator.settings")
    def test_no_anthropic_key_uses_fallback(self, mock_settings, mock_getenv, mock_oai):
        mock_settings.anthropic_api_key = None
        mock_getenv.side_effect = lambda k, d=None: "or-key" if k == "OPENROUTER_API_KEY" else None
        mock_oai.return_value = ("fallback answer", {"total_tokens": 3})

        self.assertEqual(call_claude("system", "user"), "fallback answer")
        mock_oai.assert_called_once()

    @patch("src.generation.claude_generator.os.getenv")
    @patch("src.generation.claude_generator.settings")
    def test_no_keys_at_all_raises_helpful_error(self, mock_settings, mock_getenv):
        mock_settings.anthropic_api_key = None
        mock_getenv.return_value = None

        with self.assertRaises(RuntimeError) as ctx:
            call_claude("system", "user")
        self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))

    @patch("src.generation.claude_generator._call_openai_compatible")
    @patch("src.generation.claude_generator.request.urlopen")
    @patch("src.generation.claude_generator.os.getenv")
    @patch("src.generation.claude_generator.settings")
    def test_anthropic_5xx_falls_back(self, mock_settings, mock_getenv, mock_urlopen, mock_oai):
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.anthropic_base_url = None
        mock_getenv.side_effect = lambda k, d=None: "g-key" if k == "GEMINI_API_KEY" else None
        mock_urlopen.side_effect = error.HTTPError("url", 503, "overloaded", {}, io.BytesIO(b"overloaded"))
        mock_oai.return_value = ("recovered", {})

        self.assertEqual(call_claude("system", "user"), "recovered")

    @patch("src.generation.claude_generator._call_openai_compatible")
    @patch("src.generation.claude_generator.request.urlopen")
    @patch("src.generation.claude_generator.os.getenv")
    @patch("src.generation.claude_generator.settings")
    def test_anthropic_unreachable_falls_back(self, mock_settings, mock_getenv, mock_urlopen, mock_oai):
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.anthropic_base_url = None
        mock_getenv.side_effect = lambda k, d=None: "m-key" if k == "MISTRAL_API_KEY" else None
        mock_urlopen.side_effect = error.URLError("connection refused")
        mock_oai.return_value = ("recovered", {})

        self.assertEqual(call_claude("system", "user"), "recovered")




class BuildGuardedContextTests(unittest.TestCase):
    """Tests for build_guarded_context function."""

    def test_build_guarded_context_missing_content_key(self):
        """Docs without a 'content' key must not raise KeyError."""
        docs = [{'source': 'x'}]  # no 'content' field
        result = build_guarded_context(docs)
        self.assertIsInstance(result, str)

    def test_build_guarded_context_with_content_key(self):
        """Docs with a 'content' key work correctly."""
        docs = [{'source': 'x', 'content': 'hello world'}]
        result = build_guarded_context(docs)
        self.assertIn('hello world', result)
if __name__ == "__main__":
    unittest.main()
