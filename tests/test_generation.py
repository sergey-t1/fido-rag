import json
import unittest
from unittest.mock import Mock

import generation
from generation_context import build_messages


def make_results():
    return [
        {
            "chunk": {
                "text": "The zone represents a vast geographic area.",
                "metadata": {"source": "book.pdf", "page": 63},
            }
        }
    ]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakePost:
    """Records the request and returns a canned Ollama /api/chat response."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, url, json, timeout):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return FakeResponse(self.payload)


OLLAMA_PAYLOAD = {
    "model": "qwen2.5:3b",
    "message": {"role": "assistant", "content": "A zone is a vast geographic area [1]."},
    "done_reason": "stop",
    "prompt_eval_count": 812,
    "eval_count": 15,
    "total_duration": 2_500_000_000,
}


class GenerationRequestTests(unittest.TestCase):
    def test_request_pins_sampling_options(self):
        post = FakePost(OLLAMA_PAYLOAD)
        generation.generate_answer("What is a zone?", make_results(), post=post)

        options = post.calls[0]["json"]["options"]
        self.assertEqual(options["temperature"], 0)
        self.assertIsInstance(options["seed"], int)
        self.assertIsInstance(options["num_ctx"], int)
        self.assertGreater(options["num_predict"], 0)

    def test_request_sends_model_and_prompt_messages_without_streaming(self):
        post = FakePost(OLLAMA_PAYLOAD)
        generation.generate_answer("What is a zone?", make_results(), post=post)

        body = post.calls[0]["json"]
        self.assertEqual(post.calls[0]["url"], generation.OLLAMA_CHAT_URL)
        self.assertEqual(body["model"], generation.GENERATION_MODEL)
        self.assertEqual(body["messages"], build_messages("What is a zone?", make_results()))
        self.assertFalse(body["stream"])


    def test_think_field_is_sent_only_when_set(self):
        post = FakePost(OLLAMA_PAYLOAD)
        generation.generate_answer("Q?", make_results(), post=post)
        generation.generate_answer("Q?", make_results(), post=post, think=False)

        self.assertNotIn("think", post.calls[0]["json"])
        self.assertIs(post.calls[1]["json"]["think"], False)

    def test_model_can_be_chosen_per_call(self):
        post = FakePost(OLLAMA_PAYLOAD)
        generation.generate_answer("Q?", make_results(), post=post, model="qwen3.5:4b")

        self.assertEqual(post.calls[0]["json"]["model"], "qwen3.5:4b")


class GenerationResultTests(unittest.TestCase):
    def test_result_keeps_raw_output_and_rendered_answer(self):
        result = generation.generate_answer(
            "What is a zone?", make_results(), post=FakePost(OLLAMA_PAYLOAD)
        )

        self.assertEqual(result.raw_answer, "A zone is a vast geographic area [1].")
        self.assertIn("(Sources: book.pdf, p. 63)", result.answer)
        self.assertNotIn("[1]", result.answer)

    def test_result_reports_usage_and_configuration(self):
        result = generation.generate_answer(
            "What is a zone?", make_results(), post=FakePost(OLLAMA_PAYLOAD)
        )

        self.assertEqual(result.model, "qwen2.5:3b")
        self.assertEqual(result.options, generation.GENERATION_OPTIONS)
        self.assertEqual(result.prompt_tokens, 812)
        self.assertEqual(result.completion_tokens, 15)
        self.assertEqual(result.duration_ms, 2500.0)
        self.assertEqual(result.done_reason, "stop")
        self.assertFalse(result.context_limit_reached)

    def test_inline_thinking_is_removed_from_the_answer(self):
        payload = dict(OLLAMA_PAYLOAD, message={"content": "<think>hmm</think>\nA zone [1]."})
        result = generation.generate_answer("Q?", make_results(), post=FakePost(payload))

        self.assertEqual(result.raw_answer, "A zone [1].")

    def test_missing_usage_fields_are_tolerated(self):
        payload = {"message": {"content": "Answer [1]."}}
        result = generation.generate_answer(
            "What is a zone?", make_results(), post=FakePost(payload)
        )

        self.assertIsNone(result.prompt_tokens)
        self.assertIsNone(result.duration_ms)
        self.assertFalse(result.context_limit_reached)

    def test_prompt_filling_the_context_window_is_flagged(self):
        payload = dict(
            OLLAMA_PAYLOAD,
            prompt_eval_count=generation.GENERATION_OPTIONS["num_ctx"],
        )
        result = generation.generate_answer(
            "What is a zone?", make_results(), post=FakePost(payload)
        )

        self.assertTrue(result.context_limit_reached)


class StructuredGenerationTests(unittest.TestCase):
    def payload(self, content):
        return dict(OLLAMA_PAYLOAD, message={"role": "assistant", "content": content})

    def test_json_format_sends_the_schema_and_structured_prompt(self):
        content = json.dumps({"answerable": True, "paragraphs": [{"text": "A zone is a vast area.", "sources": [1]}], "conflicts": []})
        post = FakePost(self.payload(content))

        result = generation.generate_answer("What is a zone?", make_results(), post=post, answer_format="json")

        body = post.calls[0]["json"]
        self.assertEqual(body["format"]["properties"]["paragraphs"]["items"]["properties"]["sources"]["items"]["enum"], [1])
        self.assertIn('"sources"', body["messages"][0]["content"])
        self.assertEqual(result.raw_output, content)
        self.assertEqual(result.raw_answer, "A zone is a vast area. [1]")
        self.assertIn("(Sources: book.pdf, p. 63)", result.answer)
        self.assertIsNone(result.format_error)
        self.assertEqual(result.answer_format, "json")

    def test_text_format_sends_no_schema(self):
        post = FakePost(OLLAMA_PAYLOAD)

        result = generation.generate_answer("What is a zone?", make_results(), post=post)

        self.assertNotIn("format", post.calls[0]["json"])
        self.assertEqual(result.raw_output, result.raw_answer)

    def test_invalid_structured_output_is_recorded_not_hidden(self):
        post = FakePost(self.payload('{"answerable": tru'))

        result = generation.generate_answer("What is a zone?", make_results(), post=post, answer_format="json")

        self.assertIn("not valid JSON", result.format_error)
        self.assertEqual(result.raw_answer, '{"answerable": tru')

    def test_unknown_format_is_rejected(self):
        with self.assertRaises(ValueError):
            generation.generate_answer("q", make_results(), post=FakePost(OLLAMA_PAYLOAD), answer_format="xml")


class ServingGenerateTests(unittest.TestCase):
    """The CLI and the MCP server must call the model the way the benchmarks did."""

    @staticmethod
    def show_reply(capabilities):
        response = Mock()
        response.json.return_value = {"capabilities": capabilities}
        return Mock(return_value=response)

    def test_thinking_is_turned_off_for_models_that_think_by_default(self):
        generate = generation.serving_generate(model="qwen3.5:4b", post=self.show_reply(["completion", "thinking"]))

        self.assertEqual(generate.keywords, {"model": "qwen3.5:4b", "think": False})

    def test_think_field_is_left_out_for_models_without_thinking(self):
        generate = generation.serving_generate(model="m", post=self.show_reply(["completion"]))

        self.assertIsNone(generate.keywords["think"])

    def test_default_matches_the_benchmark_setting(self):
        self.assertEqual(generation.DEFAULT_THINK, "off")


if __name__ == "__main__":
    unittest.main()
