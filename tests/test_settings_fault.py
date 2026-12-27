"""Test that get_value handles invalid cast values gracefully."""
import sys
from unittest.mock import patch
import tempfile
from pathlib import Path

# Force the fallback path: make pydantic_settings look unavailable
sys.modules["pydantic_settings"] = None

if "config.settings" in sys.modules:
    del sys.modules["config.settings"]

from config.settings import Settings  # noqa: E402


def test_invalid_int_value_in_env_file_uses_default_instead_of_crash():
    """Invalid int value in .env should use default, not crash Settings initialization."""
    with patch("config.settings.BASE_DIR", Path("/tmp")):
        (Path("/tmp") / ".env").write_text("API_PORT=abc\n", encoding="utf-8")
        try:
            settings = Settings()
            # After fix, should use default 8000, not crash
            assert settings.api_port == 8000, (
                f"Expected default 8000, got {settings.api_port}"
            )
        except ValueError as e:
            # This should NOT happen after the fix
            raise AssertionError(
                f"ValueError still occurs with invalid int value: {e}"
            ) from None


def test_invalid_float_value_in_env_file_uses_default_instead_of_crash():
    """Invalid float value in .env should use default, not crash Settings initialization."""
    with patch("config.settings.BASE_DIR", Path("/tmp")):
        (Path("/tmp") / ".env").write_text(
            "EVAL_THRESHOLD_FAITHFULNESS=not_a_number\n",
            encoding="utf-8",
        )
        try:
            settings = Settings()
            # After fix, should use default 0.75, not crash
            assert settings.eval_threshold_faithfulness == 0.75, (
                f"Expected default 0.75, got {settings.eval_threshold_faithfulness}"
            )
        except ValueError as e:
            # This should NOT happen after the fix
            raise AssertionError(
                f"ValueError still occurs with invalid float value: {e}"
            ) from None
