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


class PostWithRetryTests(unittest.TestCase):
    def test_a_timeout_is_retried_once(self):
        import requests
        from unittest.mock import Mock

        from ollama_api import post_with_retry

        post = Mock(side_effect=[requests.exceptions.ReadTimeout("slow"), "ok"])

        self.assertEqual(post_with_retry(post, "url", json={}), "ok")
        self.assertEqual(post.call_count, 2)

    def test_a_second_timeout_is_raised(self):
        import requests
        from unittest.mock import Mock

        from ollama_api import post_with_retry

        post = Mock(side_effect=requests.exceptions.ConnectionError("down"))

        with self.assertRaises(requests.exceptions.ConnectionError):
            post_with_retry(post, "url", json={})
        self.assertEqual(post.call_count, 2)

    def test_other_errors_are_not_retried(self):
        from unittest.mock import Mock

        from ollama_api import post_with_retry

        post = Mock(side_effect=ValueError("bad"))

        with self.assertRaises(ValueError):
            post_with_retry(post, "url", json={})
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
