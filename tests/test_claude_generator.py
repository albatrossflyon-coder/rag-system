import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.claude_generator import call_claude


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


if __name__ == "__main__":
    unittest.main()
