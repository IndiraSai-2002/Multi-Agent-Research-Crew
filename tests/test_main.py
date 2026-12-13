import os
import unittest
from unittest.mock import patch

from main import build_research_crew, resolve_llm_config


class ResolveLlmConfigTests(unittest.TestCase):
    def test_selects_anthropic_model_and_key(self) -> None:
        model, key = resolve_llm_config(
            "anthropic",
            {"ANTHROPIC_API_KEY": "test-anthropic-key"},
        )

        self.assertEqual(model, "anthropic/claude-sonnet-4-20250514")
        self.assertEqual(key, "test-anthropic-key")

    def test_selects_openai_model_and_key_case_insensitively(self) -> None:
        model, key = resolve_llm_config(
            "OpenAI",
            {"OPENAI_API_KEY": "test-openai-key"},
        )

        self.assertEqual(model, "openai/gpt-4o-mini")
        self.assertEqual(key, "test-openai-key")

    def test_missing_provider_key_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
            resolve_llm_config("anthropic", {})

    def test_unknown_provider_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "anthropic.*openai"):
            resolve_llm_config("local", {})

    def test_missing_tavily_key_has_actionable_error(self) -> None:
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-key", "TAVILY_API_KEY": ""},
        ):
            with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
                build_research_crew("test topic", "anthropic")


if __name__ == "__main__":
    unittest.main()
