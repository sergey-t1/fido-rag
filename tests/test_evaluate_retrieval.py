from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock

import evaluate_retrieval


def make_case(test_id="test", pages=(63,), source="book.pdf"):
    return {
        "id": test_id,
        "question": f"Question for {test_id}",
        "expected_source": source,
        "expected_pages": list(pages),
        "evaluation_status": "ready_for_retrieval_evaluation",
    }


def make_result(source="book.pdf", page=63, score=0.9, text=None, chunk_id=None, token_count=10):
    text = text if text is not None else f"Page {page}"
    return {
        "score": score,
        "chunk": {
            "id": chunk_id or f"{source}-p{page}",
            "text": text,
            "metadata": {
                "source": source,
                "page": page,
                "token_count": token_count,
            },
        },
    }


class ScoreCaseTests(unittest.TestCase):
    def test_exact_source_and_page_match(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(source="book.pdf", page=63)]
        )
        self.assertTrue(result["hit"])
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["reciprocal_rank"], 1.0)

    def test_wrong_source_is_not_relevant(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(source="another.pdf", page=63)]
        )
        self.assertFalse(result["hit"])
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)

    def test_wrong_page_is_not_relevant(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(source="book.pdf", page=64)]
        )
        self.assertFalse(result["hit"])
        self.assertEqual(result["reciprocal_rank"], 0.0)

    def test_relevant_result_at_rank_one(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(page=63), make_result(page=70)]
        )
        self.assertEqual(result["reciprocal_rank"], 1.0)

    def test_relevant_result_at_lower_rank(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(page=70), make_result(page=63)]
        )
        self.assertTrue(result["hit"])
        self.assertEqual(result["reciprocal_rank"], 0.5)

    def test_no_relevant_result(self):
        result = evaluate_retrieval.score_case(
            make_case(), [make_result(source="other.pdf", page=63)]
        )
        self.assertFalse(result["hit"])
        self.assertEqual(result["reciprocal_rank"], 0.0)

    def test_duplicate_chunks_count_individually_for_precision_only(self):
        result = evaluate_retrieval.score_case(
            make_case(pages=(63, 64)),
            [
                make_result(page=63),
                make_result(page=63),
                make_result(page=64),
                make_result(page=90),
            ],
        )
        self.assertEqual(result["relevant_chunk_count"], 3)
        self.assertEqual(result["precision"], 0.75)
        self.assertEqual(result["relevant_pages_found"], {63, 64})
        self.assertEqual(result["recall"], 1.0)


class EvaluationHarnessTests(unittest.TestCase):
    def test_report_shows_metrics_per_mode_and_k_and_misses_without_chunk_text(self):
        hit = evaluate_retrieval.score_case(
            make_case("q1"), [make_result(page=63, text="Secret chunk body.")]
        )
        miss = evaluate_retrieval.score_case(make_case("q2"), [make_result(page=70)])
        by_mode = {"vector": {3: [hit, miss]}, "keyword": {3: [hit, hit]}}
        output = io.StringIO()

        with redirect_stdout(output):
            evaluate_retrieval.print_report(by_mode, focus_k=3)

        report = output.getvalue()
        self.assertIn("2 cases with expected pages", report)
        self.assertRegex(report, r"vector\s+3\s+50%")
        self.assertRegex(report, r"keyword\s+3\s+100%")
        self.assertIn("vector: q2", report)
        self.assertIn("keyword: none", report)
        self.assertNotIn("Secret chunk body.", report)

    def test_record_holds_metrics_and_ranked_pages_but_no_chunk_text(self):
        evaluation = evaluate_retrieval.score_case(
            make_case("q1"), [make_result(page=63, text="Secret chunk body.", chunk_id="c1")]
        )
        record = evaluate_retrieval.build_record({"hybrid": {1: [evaluation]}}, {"ks": [1]})

        hybrid = record["modes"]["hybrid"]
        self.assertEqual(hybrid["metrics"]["1"]["hit_rate"], 1.0)
        self.assertEqual(hybrid["cases"][0]["retrieved"][0]["chunk_id"], "c1")
        self.assertNotIn("Secret chunk body.", json.dumps(record))

    def test_unique_source_page_combinations_are_counted(self):
        diagnostics = evaluate_retrieval.retrieval_diagnostics([
            make_result(source="a.pdf", page=63),
            make_result(source="a.pdf", page=63, text="Another chunk"),
            make_result(source="a.pdf", page=64),
            make_result(source="b.pdf", page=63),
        ])

        self.assertEqual(diagnostics["retrieved_chunk_count"], 4)
        self.assertEqual(diagnostics["unique_source_page_count"], 3)

    def test_exact_duplicate_text_uses_whitespace_and_case_normalization(self):
        diagnostics = evaluate_retrieval.retrieval_diagnostics([
            make_result(text="  Same\n  CHUNK text  "),
            make_result(text="same chunk   TEXT"),
        ])

        self.assertTrue(diagnostics["has_exact_duplicate_text"])

    def test_different_chunks_on_same_page_are_not_duplicates(self):
        diagnostics = evaluate_retrieval.retrieval_diagnostics([
            make_result(page=63, text="First distinct passage"),
            make_result(page=63, text="Second distinct passage"),
        ])

        self.assertEqual(diagnostics["unique_source_page_count"], 1)
        self.assertFalse(diagnostics["has_exact_duplicate_text"])

    def test_diagnostics_do_not_change_existing_metrics(self):
        evaluation = evaluate_retrieval.score_case(
            make_case(pages=(63,)),
            [
                make_result(page=63, text=" Identical  passage "),
                make_result(page=63, text="identical passage"),
                make_result(page=70, text="Irrelevant passage"),
            ],
        )
        metrics = evaluate_retrieval.aggregate_metrics([evaluation])

        self.assertTrue(evaluation["retrieval_diagnostics"]["has_exact_duplicate_text"])
        self.assertEqual(metrics["hit_rate"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)

    def test_unannotated_case_is_skipped(self):
        unannotated = make_case(test_id="unannotated", pages=())
        annotated = make_case(test_id="annotated", pages=(63,))
        search = Mock(return_value=[make_result(page=63)])

        by_k = evaluate_retrieval.evaluate_cases([unannotated, annotated], search, ks=(3,))

        self.assertFalse(by_k[3][0]["annotated"])
        self.assertEqual(by_k[3][0]["retrieved"], [])
        self.assertTrue(by_k[3][1]["annotated"])
        search.assert_called_once_with(annotated["question"], top_k=3)

    def test_each_case_is_searched_once_at_the_largest_k_and_scored_per_k(self):
        search = Mock(return_value=[make_result(page=70), make_result(page=71), make_result(page=63)])

        by_k = evaluate_retrieval.evaluate_cases([make_case(pages=(63,))], search, ks=(5, 1, 3))

        search.assert_called_once_with("Question for test", top_k=5)
        self.assertEqual(sorted(by_k), [1, 3, 5])
        self.assertFalse(by_k[1][0]["hit"])
        self.assertTrue(by_k[3][0]["hit"])
        self.assertAlmostEqual(by_k[3][0]["reciprocal_rank"], 1 / 3)

    def test_repository_golden_set_has_annotated_cases(self):
        cases = evaluate_retrieval.load_golden_set()
        annotated = [case for case in cases if case["expected_pages"]]

        self.assertGreaterEqual(len(annotated), 30)

    def test_aggregate_metrics_are_averaged_per_question(self):
        first = evaluate_retrieval.score_case(
            make_case(test_id="first", pages=(63,)),
            [make_result(page=63), make_result(page=70)],
        )
        second = evaluate_retrieval.score_case(
            make_case(test_id="second", pages=(69,)),
            [make_result(page=70), make_result(page=69), make_result(page=71)],
        )

        metrics = evaluate_retrieval.aggregate_metrics([first, second])

        self.assertEqual(metrics["evaluated_questions"], 2)
        self.assertEqual(metrics["unannotated_questions"], 0)
        self.assertEqual(metrics["hit_rate"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 5 / 12)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["mrr"], 0.75)


if __name__ == "__main__":
    unittest.main()
