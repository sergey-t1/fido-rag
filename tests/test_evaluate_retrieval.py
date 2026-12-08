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


def make_result(source="book.pdf", page=63, score=0.9):
    return {
        "score": score,
        "chunk": {
            "id": f"{source}-p{page}",
            "text": f"Page {page}",
            "metadata": {"source": source, "page": page},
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
    def test_unannotated_case_is_skipped(self):
        unannotated = make_case(test_id="unannotated", pages=())
        annotated = make_case(test_id="annotated", pages=(63,))
        search = Mock(return_value=[make_result(page=63)])
        index = object()
        chunks = []

        evaluations = evaluate_retrieval.evaluate_cases(
            [unannotated, annotated],
            index=index,
            chunks=chunks,
            search_fn=search,
            top_k=3,
        )

        self.assertFalse(evaluations[0]["annotated"])
        self.assertEqual(evaluations[0]["retrieved"], [])
        self.assertTrue(evaluations[1]["annotated"])
        search.assert_called_once_with(
            annotated["question"], index, chunks, top_k=3
        )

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
