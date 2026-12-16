import json
import unittest

from citation_validation import check_citations, is_abstention, render_evidence_references
from generation_context import ABSTENTION_MESSAGE
from structured_answer import AnswerFormatError, answer_schema, parse_structured, to_reference_text


def results(*pages):
    return [{"chunk": {"text": f"Page {p}.", "metadata": {"source": "book.pdf", "page": p}}} for p in pages]


def answer(**fields):
    data = {"answerable": True, "paragraphs": [], "conflicts": []}
    data.update(fields)
    return json.dumps(data)


class SchemaTests(unittest.TestCase):
    def test_sources_are_limited_to_existing_chunk_numbers(self):
        schema = answer_schema(3)
        paragraph = schema["properties"]["paragraphs"]["items"]

        self.assertEqual(paragraph["properties"]["sources"]["items"]["enum"], [1, 2, 3])
        self.assertEqual(paragraph["properties"]["sources"]["minItems"], 1)
        self.assertEqual(schema["required"], ["answerable", "paragraphs", "conflicts"])

    def test_a_conflict_needs_at_least_two_chunks(self):
        conflict = answer_schema(2)["properties"]["conflicts"]["items"]

        self.assertEqual(conflict["properties"]["sources"]["minItems"], 2)


class ParseTests(unittest.TestCase):
    def test_valid_answer_is_parsed_and_sources_deduplicated(self):
        parsed = parse_structured(answer(paragraphs=[{"text": "A zone is a country.", "sources": [2, 1, 2]}]), 2)

        self.assertEqual(parsed["paragraphs"], [{"text": "A zone is a country.", "sources": [1, 2]}])

    def test_inline_references_in_text_are_removed(self):
        parsed = parse_structured(answer(paragraphs=[{"text": "A zone is a country [1].", "sources": [1]}]), 1)

        self.assertEqual(parsed["paragraphs"][0]["text"], "A zone is a country.")

    def test_empty_paragraphs_are_dropped(self):
        parsed = parse_structured(answer(paragraphs=[{"text": "  ", "sources": [1]}]), 1)

        self.assertEqual(parsed["paragraphs"], [])

    def test_invalid_output_is_an_error_not_an_answer(self):
        for content, chunks in [
            ("not json", 1),
            ('{"paragraphs": []}', 1),
            (answer(paragraphs=[{"text": "x", "sources": [3]}]), 2),
            (answer(paragraphs=[{"text": "x", "sources": []}]), 2),
        ]:
            with self.subTest(content=content), self.assertRaises(AnswerFormatError):
                parse_structured(content, chunks)


class RenderTests(unittest.TestCase):
    def test_paragraphs_get_their_references_and_pass_the_citation_check(self):
        text = to_reference_text(parse_structured(answer(paragraphs=[
            {"text": "A zone is a country.", "sources": [1]},
            {"text": "A net shares an area code.", "sources": [2]},
        ]), 2))

        self.assertEqual(text, "A zone is a country. [1]\n\nA net shares an area code. [2]")
        self.assertEqual(check_citations(text, results(63, 69))["status"], "passed")

    def test_list_items_with_the_same_sources_form_one_cited_block(self):
        text = to_reference_text(parse_structured(answer(paragraphs=[
            {"text": "- ZONE defines a zone host.", "sources": [1]},
            {"text": "- HOST defines a net host.", "sources": [1]},
            {"text": "- Mail goes to the host.", "sources": [2]},
        ]), 2))

        self.assertEqual(
            text,
            "- ZONE defines a zone host.\n- HOST defines a net host. [1]\n\n- Mail goes to the host. [2]",
        )
        rendered = render_evidence_references(text, results(69, 66))
        self.assertEqual(rendered.count("(Sources:"), 2)

    def test_conflicts_are_stated_with_all_their_chunks(self):
        text = to_reference_text(parse_structured(answer(
            paragraphs=[{"text": "Passwords can have up to 15 characters.", "sources": [1]}],
            conflicts=[{"description": "One chapter allows 8 characters, another 15.", "sources": [1, 2]}],
        ), 2))

        self.assertTrue(text.endswith("The documents disagree: One chapter allows 8 characters, another 15. [1][2]"))

    def test_not_answerable_or_empty_answer_becomes_the_abstention_message(self):
        for content in [answer(answerable=False), answer(answerable=True)]:
            with self.subTest(content=content):
                text = to_reference_text(parse_structured(content, 1))
                self.assertEqual(text, ABSTENTION_MESSAGE)
                self.assertTrue(is_abstention(text))

    def test_not_answerable_wins_over_stray_paragraphs(self):
        text = to_reference_text(parse_structured(
            answer(answerable=False, paragraphs=[{"text": "Ken Kaplan ran the host.", "sources": [1]}]), 1))

        self.assertEqual(text, ABSTENTION_MESSAGE)


if __name__ == "__main__":
    unittest.main()
