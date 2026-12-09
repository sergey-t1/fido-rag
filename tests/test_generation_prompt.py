"""Contract tests for the generation input.

These tests check how the prompt is assembled and that it stays consistent with
the code that post-processes model output. They deliberately do not assert prompt
wording: wording is tuned against the generation Golden Set, not unit tests.
"""

import unittest

from citation_validation import check_citations, is_abstention, render_evidence_references
from generation_context import (
    ABSTENTION_MESSAGE,
    NO_CONTEXT_PLACEHOLDER,
    SYSTEM_PROMPT,
    build_context,
    build_messages,
)


def make_results(*pages):
    return [
        {
            "chunk": {
                "text": f"Text from page {page}.",
                "metadata": {"source": "book.pdf", "page": page},
            }
        }
        for page in pages
    ]


class GenerationMessagesTests(unittest.TestCase):
    def test_messages_are_system_prompt_then_user_turn(self):
        messages = build_messages("What is a zone?", make_results(63))

        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)

    def test_user_turn_contains_question_and_every_retrieved_chunk_in_order(self):
        user_turn = build_messages("What is a zone?", make_results(63, 69))[1]["content"]

        self.assertIn("What is a zone?", user_turn)
        first = user_turn.index("[1] Source: book.pdf\nPage: 63")
        second = user_turn.index("[2] Source: book.pdf\nPage: 69")
        self.assertLess(first, second)
        self.assertIn("Text from page 63.", user_turn)
        self.assertIn("Text from page 69.", user_turn)
        self.assertNotIn(NO_CONTEXT_PLACEHOLDER, user_turn)

    def test_empty_retrieval_is_stated_explicitly(self):
        user_turn = build_messages("What is a zone?", [])[1]["content"]

        self.assertIn(NO_CONTEXT_PLACEHOLDER, user_turn)
        self.assertNotIn("[1]", user_turn)

    def test_context_assigns_stable_one_based_references_to_retrieved_chunks(self):
        context = build_context(make_results(63, 69))

        self.assertIn("[1] Source: book.pdf\nPage: 63", context)
        self.assertIn("[2] Source: book.pdf\nPage: 69", context)


class PromptOutputContractTests(unittest.TestCase):
    """The prompt and the output post-processing must agree with each other."""

    def test_prompt_instructs_the_abstention_message_the_evaluator_detects(self):
        self.assertIn(ABSTENTION_MESSAGE, SYSTEM_PROMPT)
        self.assertTrue(is_abstention(ABSTENTION_MESSAGE))
        self.assertEqual(
            check_citations(ABSTENTION_MESSAGE, make_results(63))["status"],
            "not_required",
        )

    def test_reference_labels_in_context_are_the_ones_citations_resolve(self):
        results = make_results(63, 69)
        raw_answer = "A zone is a country [2]."

        self.assertIn("[2] Source: book.pdf\nPage: 69", build_context(results))
        self.assertEqual(check_citations(raw_answer, results)["cited_pages"], [("book.pdf", 69)])
        self.assertIn("(Sources: book.pdf, p. 69)", render_evidence_references(raw_answer, results))

    def test_prompt_does_not_contain_benchmark_example_addresses(self):
        for example in ("Zone 1, Net 125", "1:125/111", "1:101/318"):
            with self.subTest(example=example):
                self.assertNotIn(example, SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
