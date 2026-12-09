import unittest

from citation_validation import render_evidence_references, validate_citations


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


class CitationValidationTests(unittest.TestCase):
    def test_valid_separate_line_citation(self):
        result = validate_citations(
            "A grounded answer.\nSource: book.pdf\nPage: 63",
            make_results(("book.pdf", 63)),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["citations"], [
            {"source": "book.pdf", "page": 63, "supported": True}
        ])

    def test_valid_same_line_citation(self):
        result = validate_citations(
            "Answer. Source: book.pdf / Page: 63",
            make_results(("book.pdf", 63)),
        )
        self.assertTrue(result["passed"])

    def test_missing_citation_for_document_answer(self):
        result = validate_citations(
            "The zone identifies a broad geographic area.",
            make_results(("book.pdf", 63)),
        )
        self.assertTrue(result["missing"])
        self.assertFalse(result["passed"])

    def test_wrong_source_is_unsupported(self):
        result = validate_citations(
            "Source: other.pdf\nPage: 63",
            make_results(("book.pdf", 63)),
        )
        self.assertEqual(len(result["unsupported"]), 1)
        self.assertFalse(result["passed"])

    def test_wrong_page_is_unsupported(self):
        result = validate_citations(
            "Source: book.pdf\nPage: 64",
            make_results(("book.pdf", 63)),
        )
        self.assertEqual(len(result["unsupported"]), 1)
        self.assertFalse(result["passed"])

    def test_multiple_citations_are_checked_individually(self):
        result = validate_citations(
            "Source: book.pdf\nPage: 63\n"
            "Source: manual.pdf\nPage: 12",
            make_results(("book.pdf", 63), ("manual.pdf", 12)),
        )
        self.assertEqual(len(result["citations"]), 2)
        self.assertTrue(result["passed"])

    def test_malformed_source_citation_is_detected(self):
        result = validate_citations(
            "Source: book.pdf\nPage: unknown",
            make_results(("book.pdf", 63)),
        )
        self.assertTrue(result["malformed"])
        self.assertFalse(result["passed"])

    def test_abstention_does_not_require_citation(self):
        answer = "I do not have enough information in the provided documents to answer this question."
        result = validate_citations(answer, make_results(("book.pdf", 63)))
        self.assertFalse(result["missing"])
        self.assertFalse(result["required"])
        self.assertEqual(result["status"], "not_required")
        self.assertIsNone(result["passed"])
        self.assertEqual(render_evidence_references(answer, make_results(("book.pdf", 63))), answer)

    def test_valid_chunk_reference_is_rendered_from_retrieved_metadata(self):
        results = make_results(("book.pdf", 63), ("manual.pdf", 12))
        answer = render_evidence_references("The zone is broad [1].", results)
        self.assertEqual(answer, "The zone is broad\nSource: book.pdf\nPage: 63.")
        self.assertTrue(validate_citations(answer, results)["passed"])

    def test_invalid_chunk_reference_is_preserved_and_fails_validation(self):
        results = make_results(("book.pdf", 63))
        answer = render_evidence_references("Unsupported claim [2].", results)
        self.assertEqual(answer, "Unsupported claim [2].")
        validation = validate_citations(answer, results)
        self.assertTrue(validation["missing"])
        self.assertEqual(validation["invalid_references"], [2])
        self.assertFalse(validation["passed"])

    def test_repeated_valid_references_render_to_retrieved_pages(self):
        results = make_results(("book.pdf", 63), ("book.pdf", 69))
        answer = render_evidence_references("First claim [1]. Second claim [2].", results)
        validation = validate_citations(answer, results)
        self.assertEqual(
            [(item["source"], item["page"]) for item in validation["citations"]],
            [("book.pdf", 63), ("book.pdf", 69)],
        )
        self.assertTrue(validation["passed"])

    def test_missing_model_references_fall_back_to_retrieved_sources(self):
        results = make_results(("book.pdf", 63), ("book.pdf", 63), ("manual.pdf", 12))
        answer = render_evidence_references("A factual answer without references.", results)
        self.assertIn("Retrieved sources:", answer)
        validation = validate_citations(answer, results)
        self.assertTrue(validation["passed"])
        self.assertEqual(
            [(item["source"], item["page"]) for item in validation["citations"]],
            [("book.pdf", 63), ("manual.pdf", 12)],
        )

    def test_out_of_range_reference_fails_even_if_another_citation_is_valid(self):
        results = make_results(("book.pdf", 63))
        answer = render_evidence_references("Claim [1]. Another claim [9].", results)
        validation = validate_citations(answer, results)
        self.assertTrue(validation["citations"][0]["supported"])
        self.assertEqual(validation["invalid_references"], [9])
        self.assertFalse(validation["passed"])


if __name__ == "__main__":
    unittest.main()
