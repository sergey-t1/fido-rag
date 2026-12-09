import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import evaluate_generation
from generation import GENERATION_OPTIONS, Generation
from citation_validation import check_citations


def make_case(answerable=True):
    return {
        "id": "case_001",
        "question": "What does the zone identify?",
        "expected_facts": ["A broad geographic area."],
        "expected_source": "book.pdf",
        "expected_pages": [63],
        "answerable": answerable,
    }


def make_generation(raw_answer, answer=None):
    return Generation(
        answer=answer if answer is not None else raw_answer,
        raw_answer=raw_answer,
        model="qwen2.5:3b",
        options=dict(GENERATION_OPTIONS),
    )


def make_result():
    return {
        "score": 0.9,
        "chunk": {
            "text": "The zone represents a vast geographic area.",
            "metadata": {"source": "book.pdf", "page": 63},
        },
    }


class GenerationEvaluationTests(unittest.TestCase):
    def test_answerable_case_runs_retrieval_and_generation(self):
        search = Mock(return_value=[make_result()])
        generate = Mock(return_value=make_generation("A broad geographic area [1]."))

        evaluations = evaluate_generation.evaluate_cases(
            [make_case()], object(), [], search, generate, top_k=3
        )

        search.assert_called_once()
        generate.assert_called_once_with(make_case()["question"], [make_result()])
        self.assertEqual(evaluations[0]["citation_validation"]["status"], "passed")
        self.assertFalse(evaluations[0]["abstained"])
        self.assertTrue(evaluations[0]["abstention_match"])

    def test_unanswerable_case_still_runs_generation_for_abstention_check(self):
        search = Mock(return_value=[make_result()])
        abstention = "I do not have enough information in the provided documents to answer this question."
        generate = Mock(return_value=make_generation(abstention))

        evaluations = evaluate_generation.evaluate_cases(
            [make_case(answerable=False)], object(), [], search, generate, top_k=3
        )

        generate.assert_called_once()
        self.assertFalse(evaluations[0]["citation_validation"]["required"])
        self.assertEqual(evaluations[0]["citation_validation"]["status"], "not_required")
        self.assertEqual(evaluations[0]["answer"], abstention)
        self.assertTrue(evaluations[0]["abstained"])
        self.assertTrue(evaluations[0]["abstention_match"])

    def test_unanswerable_case_flags_failure_to_abstain(self):
        evaluation = evaluate_generation.evaluate_cases(
            [make_case(answerable=False)],
            object(),
            [],
            Mock(return_value=[make_result()]),
            Mock(return_value=make_generation("The zone identifies a geographic area.")),
            top_k=3,
        )[0]

        self.assertFalse(evaluation["abstained"])
        self.assertFalse(evaluation["abstention_match"])

    def test_report_includes_retrieved_context_and_manual_review_boundary(self):
        raw_answer = "A broad geographic area [1]."
        answer = "A broad geographic area.\n(Sources: book.pdf, p. 63)"
        evaluation = {
            "test_case": make_case(),
            "retrieved": [make_result()],
            "answer": answer,
            "generation": make_generation(raw_answer, answer),
            "abstained": False,
            "abstention_match": True,
            "citation_validation": check_citations(raw_answer, [make_result()]),
        }
        output = io.StringIO()
        with redirect_stdout(output):
            evaluate_generation.print_report([evaluation], top_k=3)

        report = output.getvalue()
        self.assertIn("Factual correctness and completeness require manual review.", report)
        self.assertIn("Citations (checked on the raw model output):", report)
        self.assertIn("Expected facts for manual review:", report)
        self.assertIn("book.pdf / page 63", report)
        self.assertIn("The zone represents a vast geographic area.", report)
        self.assertIn("Status: Passed", report)
        self.assertIn("Model cited chunks: Yes", report)
        self.assertIn("Expected page cited: Yes", report)
        self.assertIn("Expected abstention behavior matched: Yes", report)

    def test_report_marks_citations_not_required_for_abstention(self):
        answer = "I do not have enough information in the provided documents to answer this question."
        evaluation = {
            "test_case": make_case(answerable=False),
            "retrieved": [make_result()],
            "answer": answer,
            "generation": make_generation(answer),
            "abstained": True,
            "abstention_match": True,
            "citation_validation": check_citations(answer, [make_result()]),
        }
        output = io.StringIO()
        with redirect_stdout(output):
            evaluate_generation.print_report([evaluation], top_k=3)

        self.assertIn("Status: Not required (model abstained)", output.getvalue())

    def test_report_shows_configuration_usage_and_raw_output(self):
        raw_answer = "A broad geographic area [1]."
        answer = "A broad geographic area.\n(Sources: book.pdf, p. 63)"
        generation = Generation(
            answer=answer,
            raw_answer=raw_answer,
            model="qwen2.5:3b",
            options={"temperature": 0, "seed": 42, "num_ctx": 8192},
            prompt_tokens=8192,
            completion_tokens=12,
            duration_ms=1234.4,
            done_reason="stop",
        )
        evaluation = {
            "test_case": make_case(),
            "retrieved": [make_result()],
            "answer": answer,
            "generation": generation,
            "abstained": False,
            "abstention_match": True,
            "citation_validation": check_citations(raw_answer, [make_result()]),
        }
        output = io.StringIO()
        with redirect_stdout(output):
            evaluate_generation.print_report([evaluation], top_k=3)

        report = output.getvalue()
        self.assertIn("Model: qwen2.5:3b (num_ctx=8192, seed=42, temperature=0)", report)
        self.assertIn("Raw model output (before citation rendering):\nA broad geographic area [1].", report)
        self.assertIn("Tokens: prompt=8192, completion=12, done_reason=stop", report)
        self.assertIn("Latency: 1234 ms", report)
        self.assertIn("context may have been truncated", report)

    def test_summary_counts_model_citations_not_fallback_sources(self):
        results = [make_result()]
        cited = make_generation("A broad geographic area [1].")
        uncited = make_generation("A broad geographic area.")
        abstention = make_generation(
            "I do not have enough information in the provided documents to answer this question."
        )
        evaluations = evaluate_generation.evaluate_cases(
            [make_case(), make_case(), make_case(answerable=False)],
            object(),
            [],
            Mock(return_value=results),
            Mock(side_effect=[cited, uncited, abstention]),
            top_k=3,
        )

        self.assertEqual(
            evaluate_generation.summarize(evaluations),
            {
                "cases": 3,
                "abstention_matched": 3,
                "answered": 2,
                "citations_passed": 1,
                "model_cited": 1,
            },
        )

    def test_golden_set_loader_validates_and_loads_cases(self):
        payload = {"test_cases": [make_case(), make_case(answerable=False)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "golden.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = evaluate_generation.load_generation_golden_set(path)

        self.assertEqual(len(loaded), 2)
        self.assertFalse(loaded[1]["answerable"])


if __name__ == "__main__":
    unittest.main()
