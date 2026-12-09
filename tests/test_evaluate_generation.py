import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import evaluate_generation
from generation import GENERATION_OPTIONS, Generation
from citation_validation import validate_citations


def make_case(answerable=True):
    return {
        "id": "case_001",
        "question": "What does the zone identify?",
        "expected_facts": ["A broad geographic area."],
        "expected_source": "book.pdf",
        "expected_pages": [63],
        "answerable": answerable,
    }


def make_generation(answer):
    return Generation(
        answer=answer,
        raw_answer=answer,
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
        generate = Mock(return_value=make_generation("A broad geographic area.\nSource: book.pdf\nPage: 63"))

        evaluations = evaluate_generation.evaluate_cases(
            [make_case()], object(), [], search, generate, top_k=3
        )

        search.assert_called_once()
        generate.assert_called_once_with(make_case()["question"], [make_result()])
        self.assertTrue(evaluations[0]["citation_validation"]["passed"])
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
        self.assertFalse(evaluations[0]["citation_validation"]["missing"])
        self.assertFalse(evaluations[0]["citation_validation"]["required"])
        self.assertEqual(evaluations[0]["citation_validation"]["status"], "not_required")
        self.assertIsNone(evaluations[0]["citation_validation"]["passed"])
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
        answer = "A broad geographic area.\nSource: book.pdf\nPage: 63"
        evaluation = {
            "test_case": make_case(),
            "retrieved": [make_result()],
            "answer": answer,
            "generation": make_generation(answer),
            "abstained": False,
            "abstention_match": True,
            "citation_validation": validate_citations(answer, [make_result()]),
        }
        output = io.StringIO()
        with redirect_stdout(output):
            evaluate_generation.print_report([evaluation], top_k=3)

        report = output.getvalue()
        self.assertIn("Factual correctness and completeness require manual review.", report)
        self.assertIn("Citation validation:", report)
        self.assertIn("Expected facts for manual review:", report)
        self.assertIn("book.pdf / page 63", report)
        self.assertIn("The zone represents a vast geographic area.", report)
        self.assertIn("Status: Passed", report)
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
            "citation_validation": validate_citations(answer, [make_result()]),
        }
        output = io.StringIO()
        with redirect_stdout(output):
            evaluate_generation.print_report([evaluation], top_k=3)

        self.assertIn("Status: Not required (model abstained)", output.getvalue())

    def test_report_shows_configuration_usage_and_raw_output(self):
        answer = "A broad geographic area.\nSource: book.pdf\nPage: 63"
        generation = Generation(
            answer=answer,
            raw_answer="A broad geographic area [1].",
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
            "citation_validation": validate_citations(answer, [make_result()]),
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
