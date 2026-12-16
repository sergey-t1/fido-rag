import unittest
from unittest.mock import Mock

from ollama_api import OLLAMA_URL, model_capabilities, strip_thinking, think_value


class ModelCapabilitiesTests(unittest.TestCase):
    def test_reads_capabilities_from_show_endpoint(self):
        response = Mock()
        response.json.return_value = {"capabilities": ["completion", "thinking"]}
        post = Mock(return_value=response)

        self.assertEqual(model_capabilities("qwen3.5:4b", post=post), {"completion", "thinking"})
        post.assert_called_once_with(f"{OLLAMA_URL}/api/show", json={"model": "qwen3.5:4b"}, timeout=30)

    def test_missing_capabilities_mean_none(self):
        response = Mock()
        response.json.return_value = {}

        self.assertEqual(model_capabilities("old-model", post=Mock(return_value=response)), set())


class ThinkValueTests(unittest.TestCase):
    def test_on_and_off_are_sent_only_to_thinking_models(self):
        self.assertIs(think_value("off", {"completion", "thinking"}), False)
        self.assertIs(think_value("on", {"completion", "thinking"}), True)
        self.assertIsNone(think_value("off", {"completion"}))

    def test_auto_leaves_the_field_out(self):
        self.assertIsNone(think_value("auto", {"completion", "thinking"}))

    def test_unknown_setting_is_rejected(self):
        with self.assertRaises(ValueError):
            think_value("maybe", {"thinking"})


class StripThinkingTests(unittest.TestCase):
    def test_removes_think_blocks(self):
        self.assertEqual(strip_thinking("<think>\nreasoning\n</think>\n\nAnswer [1]."), "Answer [1].")

    def test_leaves_plain_text_unchanged(self):
        self.assertEqual(strip_thinking("Answer [1]."), "Answer [1].")

    def test_handles_empty_text(self):
        self.assertEqual(strip_thinking(None), "")


if __name__ == "__main__":
    unittest.main()
