import unittest

from citation_validation import (
    check_citations,
    is_abstention,
    render_evidence_references,
)


ABSTENTION = "I do not have enough information in the provided documents to answer this question."


def make_results(*pairs):
    return [
        {
            "chunk": {
                "metadata": {"source": source, "page": page},
                "text": "Retrieved source text.",
            }
        }
        for source, page in pairs
    ]


BOOK_63_69 = make_results(("book.pdf", 63), ("book.pdf", 69))


class CheckCitationsTests(unittest.TestCase):
    def test_every_cited_paragraph_passes(self):
        result = check_citations("Zone is a country [1].\n\nHOST is a net host [2].", BOOK_63_69)

        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["model_cited"])
        self.assertEqual((result["cited_paragraphs"], result["factual_paragraphs"]), (2, 2))
        self.assertEqual(result["cited_pages"], [("book.pdf", 63), ("book.pdf", 69)])

    def test_uncited_paragraph_fails(self):
        result = check_citations("Zone is a country [1].\n\nNet is an area.", BOOK_63_69)

        self.assertEqual(result["status"], "failed")
        self.assertEqual((result["cited_paragraphs"], result["factual_paragraphs"]), (1, 2))

    def test_answer_without_references_fails_and_is_not_model_cited(self):
        result = check_citations("FidoNet was invented in 1999.", BOOK_63_69)

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["model_cited"])

    def test_fallback_source_list_never_counts_as_citation(self):
        rendered = render_evidence_references("FidoNet was invented in 1999.", BOOK_63_69)

        self.assertIn("not cited by the model", rendered)
        self.assertEqual(check_citations(rendered, BOOK_63_69)["status"], "failed")

    def test_reference_forms_are_recognised(self):
        for answer in ("Claim [1, 2].", "Claim [1,2].", "Claim [1][2].", "Claim [1] [2]."):
            with self.subTest(answer=answer):
                result = check_citations(answer, BOOK_63_69)
                self.assertEqual(result["status"], "passed")
                self.assertEqual(len(result["cited_pages"]), 2)

    def test_out_of_range_reference_fails_even_with_valid_ones(self):
        result = check_citations("Claim [1]. Another claim [9].", BOOK_63_69)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["invalid_references"], [9])
        self.assertTrue(result["model_cited"])

    def test_reference_only_line_cites_the_paragraphs_above_it(self):
        answer = "Intro sentence.\n\n- Zone is a country\n- Net is an area\n\n[1] [2]"
        result = check_citations(answer, BOOK_63_69)

        self.assertEqual(result["status"], "passed")
        self.assertEqual((result["cited_paragraphs"], result["factual_paragraphs"]), (2, 2))

    def test_reference_only_line_does_not_reach_past_an_earlier_citation(self):
        answer = "First [1].\n\nSecond.\n\nThird.\n\n[2]"
        result = check_citations(answer, BOOK_63_69)

        self.assertEqual((result["cited_paragraphs"], result["factual_paragraphs"]), (3, 3))

    def test_uncited_paragraph_after_reference_only_line_still_fails(self):
        answer = "First.\n\n[1]\n\nSecond."
        result = check_citations(answer, BOOK_63_69)

        self.assertEqual(result["status"], "failed")
        self.assertEqual((result["cited_paragraphs"], result["factual_paragraphs"]), (1, 2))

    def test_full_abstention_needs_no_citation(self):
        result = check_citations(ABSTENTION, BOOK_63_69)

        self.assertEqual(result["status"], "not_required")
        self.assertFalse(result["required"])
        self.assertTrue(result["abstained"])

    def test_partial_answer_with_abstaining_paragraph_is_an_answer(self):
        result = check_citations(f"HOST is a net host [2].\n\n{ABSTENTION}", BOOK_63_69)

        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["abstained"])
        self.assertEqual(result["factual_paragraphs"], 1)

    def test_empty_answer_is_not_required(self):
        self.assertEqual(check_citations("", BOOK_63_69)["status"], "not_required")


class RenderEvidenceReferencesTests(unittest.TestCase):
    def test_reference_moves_to_paragraph_end(self):
        rendered = render_evidence_references("The zone [1] is a broad area.", BOOK_63_69)

        self.assertEqual(rendered, "The zone is a broad area.\n(Sources: book.pdf, p. 63)")

    def test_multiple_references_are_grouped_by_source(self):
        rendered = render_evidence_references("Claim [1, 2]. Again [1].", BOOK_63_69)

        self.assertEqual(rendered, "Claim. Again.\n(Sources: book.pdf, p. 63, 69)")

    def test_each_paragraph_gets_its_own_sources(self):
        rendered = render_evidence_references("First [1].\n\nSecond [2].", BOOK_63_69)

        self.assertEqual(
            rendered,
            "First.\n(Sources: book.pdf, p. 63)\n\nSecond.\n(Sources: book.pdf, p. 69)",
        )

    def test_list_items_keep_their_lines(self):
        rendered = render_evidence_references("- Zone [1]\n- Net [2]", BOOK_63_69)

        self.assertEqual(rendered, "- Zone\n- Net\n(Sources: book.pdf, p. 63, 69)")

    def test_out_of_range_reference_stays_visible(self):
        rendered = render_evidence_references("Claim [1]. Other [9].", BOOK_63_69)

        self.assertIn("[9]", rendered)
        self.assertIn("(Sources: book.pdf, p. 63)", rendered)

    def test_abstention_is_returned_unchanged(self):
        self.assertEqual(render_evidence_references(ABSTENTION, BOOK_63_69), ABSTENTION)

    def test_no_references_lists_unique_retrieved_sources_as_uncited(self):
        results = make_results(("book.pdf", 63), ("book.pdf", 63), ("manual.pdf", 12))
        rendered = render_evidence_references("An answer.", results)

        self.assertEqual(
            rendered,
            "An answer.\n\nRetrieved sources (not cited by the model): "
            "book.pdf, p. 63; manual.pdf, p. 12",
        )


class AbstentionDetectionTests(unittest.TestCase):
    def test_prompt_abstention_sentence_is_detected(self):
        self.assertTrue(is_abstention(ABSTENTION))

    def test_ordinary_answer_is_not_abstention(self):
        self.assertFalse(is_abstention("A zone is a vast geographic area."))


if __name__ == "__main__":
    unittest.main()
