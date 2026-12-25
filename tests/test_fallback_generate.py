import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation import claude_generator


SYSTEM_PROMPT = "You are a helpful assistant answering questions based on provided context."
USER_MESSAGE = (
    "Context:\n"
    "[Source: handbook.md]\n"
    "Refunds are processed within five business days.\n\n"
    "Question: How long do refunds take?\n\n"
    "Answer:"
)
MAX_TOKENS = 1200
USAGE = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}


def _getenv_with_keys(*configured_env_names):
    configured = set(configured_env_names)

    def getenv(name, default=None):
        return "test-key" if name in configured else default

    return getenv


class FallbackGenerateTests(unittest.TestCase):
    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_normal_case_returns_first_configured_provider_answer(self, mock_getenv, mock_oai):
        provider = claude_generator.FALLBACK_PROVIDERS[0]
        mock_getenv.side_effect = _getenv_with_keys(provider["api_key_env"])
        mock_oai.return_value = ("refunds take five business days [Source: handbook.md]", USAGE)

        result = claude_generator._fallback_generate(SYSTEM_PROMPT, USER_MESSAGE, MAX_TOKENS)

        self.assertEqual(result, ("refunds take five business days [Source: handbook.md]", USAGE))
        mock_oai.assert_called_once_with(
            provider["base_url"],
            "test-key",
            provider["model"],
            SYSTEM_PROMPT,
            USER_MESSAGE,
            MAX_TOKENS,
        )

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_skips_provider_without_key(self, mock_getenv, mock_oai):
        second = claude_generator.FALLBACK_PROVIDERS[1]
        mock_getenv.side_effect = _getenv_with_keys(second["api_key_env"])
        mock_oai.return_value = ("second provider answer", USAGE)

        result = claude_generator._fallback_generate(SYSTEM_PROMPT, USER_MESSAGE, MAX_TOKENS)

        self.assertEqual(result, ("second provider answer", USAGE))
        mock_oai.assert_called_once_with(
            second["base_url"],
            "test-key",
            second["model"],
            SYSTEM_PROMPT,
            USER_MESSAGE,
            MAX_TOKENS,
        )

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_empty_prompts_are_forwarded_unchanged(self, mock_getenv, mock_oai):
        provider = claude_generator.FALLBACK_PROVIDERS[0]
        mock_getenv.side_effect = _getenv_with_keys(provider["api_key_env"])
        mock_oai.return_value = ("answer to an empty prompt", USAGE)

        result = claude_generator._fallback_generate("", "", 1)

        self.assertEqual(result, ("answer to an empty prompt", USAGE))
        mock_oai.assert_called_once_with(
            provider["base_url"],
            "test-key",
            provider["model"],
            "",
            "",
            1,
        )

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_missing_provider_keys_raises_error_naming_every_fallback_key(self, mock_getenv, mock_oai):
        mock_getenv.return_value = None

        with self.assertRaises(RuntimeError) as caught:
            claude_generator._fallback_generate(SYSTEM_PROMPT, USER_MESSAGE, MAX_TOKENS)

        message = str(caught.exception)
        for provider in claude_generator.FALLBACK_PROVIDERS:
            self.assertIn(provider["api_key_env"], message)
        mock_oai.assert_not_called()

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_broken_provider_falls_through_to_next_provider(self, mock_getenv, mock_oai):
        first, second = claude_generator.FALLBACK_PROVIDERS[:2]
        mock_getenv.side_effect = _getenv_with_keys(first["api_key_env"], second["api_key_env"])
        mock_oai.side_effect = [RuntimeError("first provider returned malformed JSON"), ("recovered", USAGE)]

        result = claude_generator._fallback_generate(SYSTEM_PROMPT, USER_MESSAGE, MAX_TOKENS)

        self.assertEqual(result, ("recovered", USAGE))
        self.assertEqual(mock_oai.call_count, 2)

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_all_configured_providers_failing_raises_last_provider_error(self, mock_getenv, mock_oai):
        first, second = claude_generator.FALLBACK_PROVIDERS[:2]
        mock_getenv.side_effect = _getenv_with_keys(first["api_key_env"], second["api_key_env"])
        first_error = RuntimeError("first provider down")
        second_error = ValueError("second provider returned bad data")
        mock_oai.side_effect = [first_error, second_error]

        with self.assertRaises(ValueError) as caught:
            claude_generator._fallback_generate(SYSTEM_PROMPT, USER_MESSAGE, MAX_TOKENS)

        self.assertIs(caught.exception, second_error)
        self.assertEqual(mock_oai.call_count, 2)

    @patch.object(claude_generator, "_call_openai_compatible")
    @patch.object(claude_generator.os, "getenv")
    def test_no_provider_keeps_supplied_last_error(self, mock_getenv, mock_oai):
        mock_getenv.return_value = None
        last_error = RuntimeError("Anthropic API request failed: 503 overloaded")

        with self.assertRaises(RuntimeError) as caught:
            claude_generator._fallback_generate(
                SYSTEM_PROMPT,
                USER_MESSAGE,
                MAX_TOKENS,
                last_error=last_error,
            )

        self.assertIs(caught.exception, last_error)
        mock_oai.assert_not_called()


if __name__ == "__main__":
    unittest.main()
